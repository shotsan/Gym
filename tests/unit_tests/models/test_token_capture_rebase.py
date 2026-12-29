# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Context-rewrite (compaction) admission for external-staging token capture.

OpenCode compaction rewrites the context twice per boundary: the summary request
repeats the head with every tool output truncated to 2 000 chars (rule A, context
rewrite), and the post-compaction request renders the summary as the newest
model-authored item of a much shorter context (rule B, output rebase; the second
summary request hides the previous summary and rebases onto the last
post-compaction call). With ``token_id_capture.rebase_on_output_match`` both
resolve ``REBASED`` and are admitted as ``text`` roots carrying
``boundary_parent_call_id`` instead of poisoning the rollout. These tests pin both
rules against the stock 1.17.11 request shapes (ported from the verifier's
``repro_stock_shapes.py``), the ledger round trip of the boundary column, the
per-rollout cap (distinct boundaries), and the blunt ``unresolved_as_root``
alternative.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from typing import Any

import pytest
from pydantic import ValidationError

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.models._checkpoint import export_model_records, import_model_records
from nemo_gym.models.token_capture.config import TokenCaptureConfig, TokenCaptureSettings
from nemo_gym.models.token_capture.fingerprint import (
    FINGERPRINT_VERSION,
    assistant_fingerprint,
    conversation_digest,
    conversation_digest_without_tool_results,
    tool_call_rewrite_key,
)
from nemo_gym.models.token_capture.lineage import (
    REBASE_AMBIGUOUS_REASON,
    REBASE_CONTEXT_NOT_LONGER_REASON,
    TOOL_CALL_REWRITE_REASON,
    FileLineageStore,
    InMemoryLineageStore,
    RolloutLineage,
    _custody_columns,
    collapse_repeated_texts,
    rebase_lookup_keys,
    select_rebase_boundary,
    select_tool_call_rewrite_boundary,
    stamp_continuation,
)
from nemo_gym.models.token_capture.protocols import LineageMatch, LineageResolution, RolloutRetiredError
from nemo_gym.models.token_capture.records import CallIdentity, ParentResolutionStatus, TokenEntry, stamp_lineage
from nemo_gym.models.token_capture.sink import (
    UNRESOLVED_PARENT_REASON,
    CaptureContext,
    committed_context_rewrite_boundaries,
    count_context_rewrites,
    describe_unlinked_request,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.staging.digest import (
    EMPTY_EXTRAS_DIGEST,
    EXTRAS_DIGEST_VERSION,
    STAGING_DIGEST_VERSION,
    STAGING_SCHEMA_VERSION,
    compute_chain_hash,
    compute_extras_digest,
    compute_staging_digest,
    hash_token_ids,
)
from nemo_gym.models.token_capture.staging.rebuild import (
    CHAIN_KIND_COMPACTION_SEGMENT,
    CHAIN_KIND_COMPACTION_SUMMARY,
    CHAIN_KIND_SUBAGENT,
    CHAIN_KIND_TERMINAL,
    SKIP_ABANDONED_ROOT,
    SkippedChain,
    verify_and_linearize,
    verify_and_linearize_all,
)
from nemo_gym.models.token_capture.staging.records import (
    CallRecord,
    CaptureAdmission,
    CaptureLedgerCommit,
    RolloutManifest,
    RolloutReceipt,
    StagedCallBaseSnapshot,
)
from nemo_gym.models.token_capture.staging.terminal import TerminalSelection, select_terminal_call
from nemo_gym.models.token_capture.terminal import resolve_terminal


SYSTEM = {"role": "system", "content": "You are OpenCode. Today's date is 2026-09-30."}
USER_1 = {"role": "user", "content": "fix the failing test"}
ASSISTANT_1 = {"role": "assistant", "content": "I will look at the test file first."}
USER_WHAT = {"role": "user", "content": "What did we do so far?"}
SUMMARY = {"role": "assistant", "content": "## Goal\nFix the failing test.\n## Progress\nRead the test file."}
USER_CONTINUE = {
    "role": "user",
    "content": "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed.",
}
USER_3 = {"role": "user", "content": "the test output"}
ASSISTANT_3 = {"role": "assistant", "content": "Applying the fix now."}
SUMMARY_2 = {"role": "assistant", "content": "## Goal\nFix the failing test.\n## Progress\nApplied the fix."}
EDITED_SUMMARY = {"role": "assistant", "content": "## Goal\nSomething the model never said."}
ASSISTANT_TAIL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}],
}
TOOL_TAIL = {"role": "tool", "tool_call_id": "call_1", "content": "README.md"}

# Pre-compaction chain: c1 (root) -> c2 (the compaction summary call S).
TOKENS_1 = list(range(900))
DELTA_2 = list(range(50))
TOKENS_2 = TOKENS_1 + DELTA_2
CHAIN_HASH_1 = compute_chain_hash(None, TOKENS_1)
CHAIN_HASH_2 = compute_chain_hash(CHAIN_HASH_1, DELTA_2)
# Post-compaction root c3 and its summary call c4 (second compaction).
TOKENS_3 = list(range(100, 400))
CHAIN_HASH_3 = compute_chain_hash(None, TOKENS_3)
DELTA_4 = list(range(40))
CHAIN_HASH_4 = compute_chain_hash(CHAIN_HASH_3, DELTA_4)
STAGING_DIGEST = "a" * 64

SUMMARY_REQUEST = [USER_1, ASSISTANT_1, USER_WHAT]
POST_COMPACTION = [SYSTEM, USER_WHAT, SUMMARY, USER_CONTINUE]
POST_COMPACTION_WITH_TAIL = [SYSTEM, USER_WHAT, SUMMARY, USER_3, ASSISTANT_TAIL, TOOL_TAIL, USER_CONTINUE]
SECOND_SUMMARY_REQUEST = POST_COMPACTION + [ASSISTANT_3, USER_WHAT]
SECOND_POST_COMPACTION = [SYSTEM, USER_WHAT, SUMMARY_2, USER_CONTINUE]


def _call_record(
    model_call_id: str,
    *,
    request_items: list[dict],
    response_items: list[dict],
    parent_call_id: str | None = None,
    prev_len: int = 0,
    delta_len: int,
    chain_hash: str,
    cumulative_hash: str,
    boundary_parent_call_id: str | None = None,
    fingerprint_version: int = FINGERPRINT_VERSION,
    admitted_at: float = 1_755_600_000.25,
) -> CallRecord:
    """A custody row exactly as ``external_capture._finalize_admitted_response`` stamps it on ordinary capture."""
    return CallRecord(
        model_call_id=model_call_id,
        parent_call_id=parent_call_id,
        staging_key=f"r1/{model_call_id}",
        weight_version=17,
        prev_len=prev_len,
        delta_len=delta_len,
        cum_len=prev_len + delta_len,
        digest=STAGING_DIGEST,
        extras_digest=EMPTY_EXTRAS_DIGEST,
        mode="text" if parent_call_id is None else "token_in",
        response_id=f"chatcmpl-{model_call_id}",
        admitted_at=admitted_at,
        chain_hash=chain_hash,
        cumulative_hash=cumulative_hash,
        output_fingerprint=assistant_fingerprint(response_items) or None,
        continuation_fingerprint=assistant_fingerprint(request_items + response_items) or None,
        fingerprint_version=fingerprint_version,
        boundary_parent_call_id=boundary_parent_call_id,
    )


def _commit(record: CallRecord, request_items, response_items, *, staging_chain, rollout_id="r1"):
    return CaptureLedgerCommit(
        capture_key=rollout_id,
        record=record,
        staging_chain=staging_chain,
        request_items=request_items,
        response_items=response_items,
    )


def _c1() -> CallRecord:
    return _call_record(
        "c1",
        request_items=[USER_1],
        response_items=[ASSISTANT_1],
        delta_len=len(TOKENS_1),
        chain_hash=CHAIN_HASH_1,
        cumulative_hash=hash_token_ids(TOKENS_1),
    )


def _c2(model_call_id: str = "c2", cumulative_hash: str | None = None, fingerprint_version: int = FINGERPRINT_VERSION):
    return _call_record(
        model_call_id,
        request_items=SUMMARY_REQUEST,
        response_items=[SUMMARY],
        parent_call_id="c1",
        prev_len=len(TOKENS_1),
        delta_len=len(DELTA_2),
        chain_hash=CHAIN_HASH_2,
        cumulative_hash=cumulative_hash or hash_token_ids(TOKENS_2),
        fingerprint_version=fingerprint_version,
    )


def _c3() -> CallRecord:
    return _call_record(
        "c3",
        request_items=POST_COMPACTION,
        response_items=[ASSISTANT_3],
        delta_len=len(TOKENS_3),
        chain_hash=CHAIN_HASH_3,
        cumulative_hash=hash_token_ids(TOKENS_3),
        boundary_parent_call_id="c2",
    )


def _c4() -> CallRecord:
    return _call_record(
        "c4",
        request_items=SECOND_SUMMARY_REQUEST,
        response_items=[SUMMARY_2],
        parent_call_id="c3",
        prev_len=len(TOKENS_3),
        delta_len=len(DELTA_4),
        chain_hash=CHAIN_HASH_4,
        cumulative_hash=hash_token_ids(TOKENS_3 + DELTA_4),
    )


async def _seed_compaction(store) -> None:
    """Commit the pre-compaction chain c1 -> c2 (c2 is the summary call)."""
    await store.record(_commit(_c1(), [USER_1], [ASSISTANT_1], staging_chain=("r1/c1",)))
    await store.record(_commit(_c2(), SUMMARY_REQUEST, [SUMMARY], staging_chain=("r1/c1", "r1/c2")))


async def _seed_second_compaction(store) -> None:
    """Commit the post-compaction root c3 (boundary c2) and its summary call c4."""
    await store.record(_commit(_c3(), POST_COMPACTION, [ASSISTANT_3], staging_chain=("r1/c3",)))
    await store.record(_commit(_c4(), SECOND_SUMMARY_REQUEST, [SUMMARY_2], staging_chain=("r1/c3", "r1/c4")))


async def _admit(
    store,
    request_items,
    *,
    model_call_id: str = "c3",
    rebase_on_output_match: bool = False,
    unresolved_as_root: bool = False,
    max_context_rewrites_per_rollout: int | None = None,
    rollout_id: str = "r1",
) -> CaptureContext:
    context = CaptureContext(
        capture_key=rollout_id,
        model_call_id=model_call_id,
        token_sink=None,
        lineage_store=store,
        external_staging=True,
        rebase_on_output_match=rebase_on_output_match,
        unresolved_as_root=unresolved_as_root,
        max_context_rewrites_per_rollout=max_context_rewrites_per_rollout,
    )
    token = set_token_sink(context)
    try:
        await resolve_parent(request_items)
    finally:
        reset_token_sink(token)
    return context


async def _failures(store, rollout_id: str = "r1") -> list[str]:
    manifest = RolloutManifest.model_validate(await store.manifest(rollout_id))
    return [failure.reason for failure in manifest.failures]


@pytest.fixture(params=["file", "memory"])
def store(request, tmp_path):
    if request.param == "file":
        return FileLineageStore(tmp_path)
    return InMemoryLineageStore()


# --- settings and record shapes -------------------------------------------


def test_settings_defaults_are_off():
    settings = TokenCaptureSettings()
    assert settings.rebase_on_output_match is False
    assert settings.unresolved_as_root is False
    assert settings.max_context_rewrites_per_rollout is None


def test_settings_cap_requires_rebase_and_is_positive():
    with pytest.raises(ValidationError, match="rebase_on_output_match"):
        TokenCaptureSettings(external_staging=True, max_context_rewrites_per_rollout=1)
    with pytest.raises(ValidationError):
        TokenCaptureSettings(external_staging=True, rebase_on_output_match=True, max_context_rewrites_per_rollout=0)
    settings = TokenCaptureSettings(
        external_staging=True, rebase_on_output_match=True, max_context_rewrites_per_rollout=2
    )
    assert settings.max_context_rewrites_per_rollout == 2


@pytest.mark.parametrize("knob", ["rebase_on_output_match", "unresolved_as_root"])
def test_settings_rewrite_knobs_require_external_staging(knob):
    """Only the external-staging admission path has a REBASED / root branch."""
    with pytest.raises(ValidationError, match=f"{knob} requires token_id_capture.external_staging"):
        TokenCaptureSettings(**{knob: True})
    assert getattr(TokenCaptureSettings(external_staging=True, **{knob: True}), knob) is True


@pytest.mark.parametrize("knob", ["rebase_on_output_match", "unresolved_as_root"])
def test_settings_rewrite_knobs_are_refused_with_source_history_context(knob):
    """Framework-owned (source_history) candidate admission never consults the fingerprint resolver."""
    with pytest.raises(ValidationError, match=f"{knob} applies to ordinary fingerprint capture only"):
        TokenCaptureSettings(external_staging=True, parent_resolution="source_history", **{knob: True})
    # The cap requires rebase, so it cannot reach framework-owned context either.
    with pytest.raises(ValidationError):
        TokenCaptureSettings(
            external_staging=True,
            parent_resolution="source_history",
            rebase_on_output_match=True,
            max_context_rewrites_per_rollout=2,
        )
    # With the knobs off, framework-owned settings are unchanged.
    assert (
        TokenCaptureSettings(external_staging=True, parent_resolution="source_history").parent_resolution
        == "source_history"
    )


def test_full_capture_config_accepts_rewrite_knobs_with_fingerprint_external_staging(tmp_path):
    """The whole token_id_capture block validates with the knobs on the ordinary external-staging path."""
    config = TokenCaptureConfig.model_validate(
        {
            "token_id_capture": {
                "enabled": True,
                "external_staging": True,
                "rebuild_response": False,
                "dir": str(tmp_path),
                "rebase_on_output_match": True,
                "max_context_rewrites_per_rollout": 4,
            }
        }
    )
    block = config.token_id_capture
    assert (block.parent_resolution, block.rebase_on_output_match, block.max_context_rewrites_per_rollout) == (
        "fingerprint",
        True,
        4,
    )
    with pytest.raises(ValidationError, match="cannot be combined with token_id_capture.parent_resolution"):
        TokenCaptureConfig.model_validate(
            {
                "token_id_capture": {
                    "enabled": True,
                    "external_staging": True,
                    "rebuild_response": False,
                    "parent_resolution": "source_history",
                    "rebase_on_output_match": True,
                }
            }
        )
    with pytest.raises(ValidationError, match="extra"):
        TokenCaptureConfig.model_validate({"token_id_capture": {"rebase_on_output_matches": True}})


def test_resolution_rebased_requires_boundary_and_no_match():
    rebased = LineageResolution(ParentResolutionStatus.REBASED, boundary_parent_call_id="c2")
    assert rebased.match is None and rebased.boundary_parent_call_id == "c2"
    with pytest.raises(ValueError, match="boundary_parent_call_id"):
        LineageResolution(ParentResolutionStatus.REBASED)
    with pytest.raises(ValueError, match="cannot carry a boundary_parent_call_id"):
        LineageResolution(
            ParentResolutionStatus.RESOLVED,
            match=LineageMatch(model_call_id="c2", cumulative_token_ids=(), digest="d"),
            boundary_parent_call_id="c2",
        )
    with pytest.raises(ValueError, match="cannot carry a match"):
        LineageResolution(
            ParentResolutionStatus.REBASED,
            match=LineageMatch(model_call_id="c2", cumulative_token_ids=(), digest="d"),
            boundary_parent_call_id="c2",
        )


def test_rebased_token_entry_is_parentless():
    entry = TokenEntry(
        capture_key="r1",
        model_call_id="c3",
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[0.0],
    )
    stamped = stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.REBASED)
    assert stamped.parent_resolution == ParentResolutionStatus.REBASED and stamped.parent_call_id is None
    with pytest.raises(ValueError, match="cannot carry parent_call_id"):
        stamp_lineage(entry, "c2", parent_resolution=ParentResolutionStatus.REBASED)


def test_rebase_lookup_keys_lists_every_model_authored_item():
    assert rebase_lookup_keys(POST_COMPACTION) == [(2, assistant_fingerprint([SUMMARY]))]
    assert rebase_lookup_keys(POST_COMPACTION_WITH_TAIL) == [
        (2, assistant_fingerprint([SUMMARY])),
        (4, assistant_fingerprint([ASSISTANT_TAIL])),
    ]
    assert rebase_lookup_keys([SYSTEM, USER_1]) == []
    # Responses-dialect function_call items are model-authored too.
    function_call = {"type": "function_call", "call_id": "call_9", "name": "bash", "arguments": "{}"}
    assert rebase_lookup_keys([USER_1, function_call]) == [(1, assistant_fingerprint([function_call]))]


def test_select_rebase_boundary_prefers_newest_unambiguous_row():
    assert select_rebase_boundary([]) == (None, "no_match")
    # Only ambiguous items -> ambiguous.
    assert select_rebase_boundary([(2, [("s1a", 7, 3), ("s1b", 7, 4)])]) == (None, REBASE_AMBIGUOUS_REASON)
    # The newest committed row wins even when an older row has the longer context.
    assert select_rebase_boundary([(2, [("s1", 7, 3)]), (5, [("c4", 8, 2)])]) == ("s1", "")
    # An ambiguous item whose rows are all OLDER than the chosen row does not block it
    # (a byte-identical retry pair the session moved past).
    older = [(2, [("d1", 7, 3), ("r1", 7, 4)]), (5, [("r2", 9, 5)])]
    assert select_rebase_boundary(older) == ("r2", "")
    # An ambiguous item with a row NEWER than the newest unambiguous row fails closed: the newest
    # output the request carries may be the ambiguous one (identical summaries beside a tail).
    newer = [(2, [("s1a", 7, 3), ("s1b", 7, 4)]), (3, [("c3", 6, 2)])]
    assert select_rebase_boundary(newer) == (None, REBASE_AMBIGUOUS_REASON)
    mixed = [(2, [("s1", 7, 3), ("s2", 5, 6)]), (3, [("r3", 9, 5)])]  # one older and one newer row
    assert select_rebase_boundary(mixed) == (None, REBASE_AMBIGUOUS_REASON)
    # The chosen row must have run on a longer context than the item's position.
    assert select_rebase_boundary([(2, [("c1", 2, 0)])]) == (None, REBASE_CONTEXT_NOT_LONGER_REASON)
    same_depth = [(2, [("c1", 2, 0)]), (4, [("c2", 4, 1)])]
    assert select_rebase_boundary(same_depth) == (None, REBASE_CONTEXT_NOT_LONGER_REASON)
    # Ambiguity is checked before depth.
    shallow_and_ambiguous = [(2, [("c1", 2, 0)]), (3, [("x", 9, 1), ("y", 9, 2)])]
    assert select_rebase_boundary(shallow_and_ambiguous) == (None, REBASE_AMBIGUOUS_REASON)


def test_collapse_repeated_texts_reduces_only_a_text_written_on_different_contexts():
    rows = [("s1", 9, 3), ("s2", 7, 6)]
    contexts = {"s1": "context-1", "s2": "context-2"}
    request = [SYSTEM, USER_WHAT, SUMMARY, USER_CONTINUE]
    # A plain text two calls wrote on different contexts stands for the newest of them.
    assert collapse_repeated_texts(request, [(2, rows)], contexts) == [(2, [("s2", 7, 6)])]
    # Single-row items are untouched.
    assert collapse_repeated_texts(request, [(2, rows[:1])], contexts) == [(2, rows[:1])]
    # Two answers to one request (a retry), or a row without a recorded context, stay ambiguous.
    assert collapse_repeated_texts(request, [(2, rows)], {"s1": "context-1", "s2": "context-1"}) == [(2, rows)]
    assert collapse_repeated_texts(request, [(2, rows)], {"s1": "context-1"}) == [(2, rows)]
    # So do turns without text (every empty or blank turn shares one fingerprint) and tool-call turns.
    for turn in (
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": [{"type": "text", "text": " \n"}]},
        ASSISTANT_TAIL,
        {**ASSISTANT_TAIL, "content": SUMMARY["content"]},
        {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"},
    ):
        assert collapse_repeated_texts([SYSTEM, USER_WHAT, turn], [(2, rows)], contexts) == [(2, rows)], turn


def test_a_repeated_text_names_its_newest_row_and_is_checked_where_it_last_sits():
    contexts = {"s1": "context-1", "s2": "context-2"}
    # The first request after a second summary identical to the first: SUMMARY matches s1 and s2, the
    # retained tail call t was committed between them. Without the reduction this fails closed.
    request = [SYSTEM, USER_WHAT, SUMMARY, ASSISTANT_TAIL, TOOL_TAIL, USER_CONTINUE]
    matched = [(2, [("s1", 86, 38), ("s2", 65, 64)]), (3, [("t", 67, 63)])]
    assert select_rebase_boundary(matched) == (None, REBASE_AMBIGUOUS_REASON)
    assert select_rebase_boundary(collapse_repeated_texts(request, matched, contexts)) == ("s2", "")
    # A newer output elsewhere in the request still wins.
    newer = matched + [(6, [("x1", 9, 70)])]
    assert select_rebase_boundary(collapse_repeated_texts(request + [ASSISTANT_3], newer, contexts)) == ("x1", "")
    # A summary redone after a mid-compaction relaunch, under the whole uncompacted history: the redone row
    # s2 is checked at the text's last position (11), deeper than its 7-item context, exactly like a redone
    # summary with a text of its own; at its first position (2) the depth check would have passed.
    redone = [SYSTEM, USER_WHAT, SUMMARY, ASSISTANT_TAIL, TOOL_TAIL, USER_CONTINUE]
    redone += [ASSISTANT_3, USER_3, ASSISTANT_1, USER_3, USER_WHAT, SUMMARY, USER_CONTINUE]
    repeated = [(2, [("s1", 9, 3), ("s2", 7, 6)]), (3, [("r1", 8, 4)]), (11, [("s1", 9, 3), ("s2", 7, 6)])]
    assert select_rebase_boundary(collapse_repeated_texts(redone, repeated, contexts)) == (
        None,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )
    new_text = [(2, [("s1", 9, 3)]), (3, [("r1", 8, 4)]), (11, [("s2", 7, 6)])]
    assert select_rebase_boundary(new_text) == (None, REBASE_CONTEXT_NOT_LONGER_REASON)
    assert select_rebase_boundary(collapse_repeated_texts(redone, repeated[:2], contexts)) == ("s2", "")


def test_relaxed_digest_tolerates_tool_results_only():
    base = [SYSTEM, USER_1, ASSISTANT_TAIL, TOOL_TAIL]
    marker = "README.md\n[Tool output truncated for compaction: omitted 9 chars]"
    truncated = base[:3] + [{**TOOL_TAIL, "content": marker}]
    assert conversation_digest(base) != conversation_digest(truncated)
    assert conversation_digest_without_tool_results(base) == conversation_digest_without_tool_results(truncated)
    assert conversation_digest_without_tool_results(base) != conversation_digest(base)
    # Tool-result identity, user text and assistant turns still count.
    assert conversation_digest_without_tool_results(base) != conversation_digest_without_tool_results(
        base[:3] + [{**TOOL_TAIL, "tool_call_id": "call_2"}]
    )
    assert conversation_digest_without_tool_results(base) != conversation_digest_without_tool_results(
        [SYSTEM, USER_3, ASSISTANT_TAIL, TOOL_TAIL]
    )
    assert conversation_digest_without_tool_results(base) != conversation_digest_without_tool_results(
        [SYSTEM, USER_1, ASSISTANT_1, TOOL_TAIL]
    )


# --- in-memory index --------------------------------------------------------


def test_rollout_lineage_rebases_only_on_opt_in():
    lineage = RolloutLineage()
    lineage.record("c1", [USER_1, ASSISTANT_1], TOKENS_1, "d1")
    lineage.record("c2", SUMMARY_REQUEST + [SUMMARY], TOKENS_2, "d2", context_len=len(SUMMARY_REQUEST))

    default = lineage.resolve(POST_COMPACTION)
    assert default.status == ParentResolutionStatus.UNRESOLVED and default.reason == "no_match"

    rebased = lineage.resolve(POST_COMPACTION, rebase_on_output_match=True)
    assert rebased.status == ParentResolutionStatus.REBASED
    assert rebased.boundary_parent_call_id == "c2" and rebased.match is None


def test_rollout_lineage_add_entry_indexes_output_fingerprint():
    lineage = RolloutLineage()
    entry = TokenEntry(
        capture_key="r1",
        model_call_id="c2",
        prompt_token_ids=TOKENS_1,
        generation_token_ids=DELTA_2,
        generation_log_probs=[0.0] * len(DELTA_2),
        output_items=[{"type": "message", **SUMMARY}],
    )
    stamp_continuation(entry, SUMMARY_REQUEST)
    stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)
    lineage.add_entry(entry)
    assert lineage.by_output_fingerprint == {assistant_fingerprint([SUMMARY]): ["c2"]}
    status, node, _ = lineage.resolve_node(POST_COMPACTION, rebase_on_output_match=True)
    assert status == ParentResolutionStatus.REBASED and node.call_id == "c2"


def test_rollout_lineage_skips_output_index_for_other_fingerprint_versions():
    lineage = RolloutLineage()
    lineage.record(
        "c2", SUMMARY_REQUEST + [SUMMARY], TOKENS_2, "d2", context_len=3, fingerprint_version=FINGERPRINT_VERSION + 1
    )
    assert lineage.by_output_fingerprint == {}
    resolution = lineage.resolve(POST_COMPACTION, rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED and resolution.reason == "no_match"


# --- both stores: resolution ------------------------------------------------


@pytest.mark.asyncio
async def test_store_rebase_resolution_is_opt_in(store):
    await _seed_compaction(store)
    default = await store.resolve("r1", POST_COMPACTION, identity=CallIdentity())
    assert default.status == ParentResolutionStatus.UNRESOLVED and default.reason == "no_match"
    rebased = await store.resolve("r1", POST_COMPACTION, identity=CallIdentity(), rebase_on_output_match=True)
    assert rebased.status == ParentResolutionStatus.REBASED
    assert rebased.boundary_parent_call_id == "c2"
    assert rebased.match is None


@pytest.mark.asyncio
async def test_retained_tail_shape_rebases_on_first_assistant_item(store):
    await _seed_compaction(store)
    resolution = await store.resolve(
        "r1", POST_COMPACTION_WITH_TAIL, identity=CallIdentity(), rebase_on_output_match=True
    )
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "c2"
    context = await _admit(store, POST_COMPACTION_WITH_TAIL, rebase_on_output_match=True)
    assert context.capture_admission is not None
    assert context.capture_admission.mode == "text"
    assert context.capture_admission.boundary_parent_call_id == "c2"
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_normal_continuation_is_preferred_over_rebase(store):
    await _seed_compaction(store)
    continuation = SUMMARY_REQUEST + [SUMMARY, USER_3]
    resolution = await store.resolve("r1", continuation, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert resolution.match is not None and resolution.match.model_call_id == "c2"
    assert resolution.boundary_parent_call_id is None
    context = await _admit(store, continuation, rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.mode == "token_in"
    assert context.capture_admission.parent_call_id == "c2"
    assert context.capture_admission.boundary_parent_call_id is None


@pytest.mark.asyncio
async def test_edited_history_stays_unresolved_even_with_rebase(store):
    await _seed_compaction(store)
    edited = [SYSTEM, USER_WHAT, EDITED_SUMMARY, USER_CONTINUE]
    resolution = await store.resolve("r1", edited, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED and resolution.reason == "no_match"
    context = await _admit(store, edited, rebase_on_output_match=True)
    assert context.capture_admission is None
    assert context.compaction_cap_exceeded is False
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_two_rows_with_same_output_are_rebase_ambiguous(store):
    await _seed_compaction(store)
    # A retried summary call: same request and text as c2 but different tokens.
    sibling = _c2("c2b", cumulative_hash=hash_token_ids(TOKENS_2 + [7]))
    await store.record(_commit(sibling, SUMMARY_REQUEST, [SUMMARY], staging_chain=("r1/c1", "r1/c2b")))
    resolution = await store.resolve("r1", POST_COMPACTION, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == REBASE_AMBIGUOUS_REASON
    context = await _admit(store, POST_COMPACTION, rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_output_match_at_same_or_shallower_depth_does_not_rebase(store):
    await _seed_compaction(store)
    # ASSISTANT_1 is c1's output, but c1 ran on context_len 1 and the item now
    # sits at position 2: nothing was rewritten onto a shorter context.
    retry_shape = [SYSTEM, USER_3, ASSISTANT_1, USER_CONTINUE]
    resolution = await store.resolve("r1", retry_shape, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == REBASE_CONTEXT_NOT_LONGER_REASON
    context = await _admit(store, retry_shape, rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_rows_from_other_fingerprint_versions_never_rebase(store):
    await store.record(_commit(_c1(), [USER_1], [ASSISTANT_1], staging_chain=("r1/c1",)))
    stale = _c2(fingerprint_version=FINGERPRINT_VERSION + 1)
    await store.record(_commit(stale, SUMMARY_REQUEST, [SUMMARY], staging_chain=("r1/c1", "r1/c2")))
    resolution = await store.resolve("r1", POST_COMPACTION, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED and resolution.reason == "no_match"


# --- both stores: admission ---------------------------------------------------


@pytest.mark.asyncio
async def test_rebase_is_admitted_as_text_root_with_boundary(store):
    await _seed_compaction(store)
    context = await _admit(store, POST_COMPACTION, rebase_on_output_match=True)
    assert context.parent_resolution is not None
    assert context.parent_resolution.status == ParentResolutionStatus.REBASED
    admission = context.capture_admission
    assert admission is not None
    assert admission.mode == "text"
    assert admission.parent_call_id is None and admission.prev_len == 0
    assert admission.staging_chain == [] and admission.required_prefix_token_ids == []
    assert admission.boundary_parent_call_id == "c2"
    assert context.parent_call_id is None  # no token parent
    assert context.compaction_cap_exceeded is False
    assert await _failures(store) == []
    # The admission serializes the boundary for the worker-bound ``ng_capture`` field.
    assert admission.model_dump(mode="json")["boundary_parent_call_id"] == "c2"


@pytest.mark.asyncio
async def test_flag_off_keeps_poisoning_post_compaction_requests(store):
    await _seed_compaction(store)
    context = await _admit(store, POST_COMPACTION)
    assert context.capture_admission is None
    assert context.parent_resolution is not None
    assert context.parent_resolution.status == ParentResolutionStatus.UNRESOLVED
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_unresolved_as_root_admits_plain_root_without_failure(store):
    await _seed_compaction(store)
    edited = [SYSTEM, USER_WHAT, EDITED_SUMMARY, USER_CONTINUE]
    context = await _admit(store, edited, unresolved_as_root=True)
    assert context.parent_resolution is not None
    assert context.parent_resolution.status == ParentResolutionStatus.UNRESOLVED
    admission = context.capture_admission
    assert admission is not None and admission.mode == "text"
    assert admission.boundary_parent_call_id is None
    assert admission.parent_call_id is None
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_unresolved_as_root_does_not_override_rebase(store):
    """With both flags on, a detectable rewrite still records its boundary."""
    await _seed_compaction(store)
    context = await _admit(store, POST_COMPACTION, rebase_on_output_match=True, unresolved_as_root=True)
    assert context.capture_admission is not None
    assert context.capture_admission.boundary_parent_call_id == "c2"


# --- ledger round trip ----------------------------------------------------------


def test_custody_columns_carry_boundary_parent_call_id():
    columns = _custody_columns(_c3(), ("r1/c3",))
    assert columns["boundary_parent_call_id"] == "c2"
    # Every other row keeps its exact shape: the column is written only on a rebased root.
    assert "boundary_parent_call_id" not in _custody_columns(_c1(), ("r1/c1",))


@pytest.mark.asyncio
async def test_boundary_parent_round_trips_through_ledger_and_manifest(store, tmp_path):
    await _seed_compaction(store)
    await store.record(_commit(_c3(), POST_COMPACTION, [ASSISTANT_3], staging_chain=("r1/c3",)))
    manifest = RolloutManifest.model_validate(await store.manifest("r1"))
    by_id = {record.model_call_id: record for record in manifest.records}
    assert by_id["c3"] == _c3()
    assert by_id["c3"].boundary_parent_call_id == "c2"
    assert by_id["c3"].parent_call_id is None and by_id["c3"].mode == "text"
    assert by_id["c1"].boundary_parent_call_id is None
    assert by_id["c2"].boundary_parent_call_id is None
    assert manifest.failures == []
    if isinstance(store, FileLineageStore):
        rows = [json.loads(line) for line in (tmp_path / "r1.lineage.jsonl").read_text().splitlines()]
        c3_row = next(row for row in rows if row["model_call_id"] == "c3")
        assert c3_row["boundary_parent_call_id"] == "c2"
        # A fresh handle (another worker) reloads the column.
        reloaded = RolloutManifest.model_validate(await FileLineageStore(tmp_path).manifest("r1"))
        assert {r.model_call_id: r.boundary_parent_call_id for r in reloaded.records}["c3"] == "c2"
    # An identical replay stays idempotent; changing only the boundary is a conflict.
    await store.record(_commit(_c3(), POST_COMPACTION, [ASSISTANT_3], staging_chain=("r1/c3",)))
    with pytest.raises(ValueError, match="conflicting"):
        await store.record(
            _commit(
                _c3().model_copy(update={"boundary_parent_call_id": "c1"}),
                POST_COMPACTION,
                [ASSISTANT_3],
                staging_chain=("r1/c3",),
            )
        )


@pytest.mark.asyncio
async def test_rebased_root_can_be_continued_normally(store):
    """Calls after the rebased root chain onto it with token_in as usual."""
    await _seed_compaction(store)
    await store.record(_commit(_c3(), POST_COMPACTION, [ASSISTANT_3], staging_chain=("r1/c3",)))
    context = await _admit(
        store, POST_COMPACTION + [ASSISTANT_3, USER_3], model_call_id="c5", rebase_on_output_match=True
    )
    admission = context.capture_admission
    assert admission is not None and admission.mode == "token_in"
    assert admission.parent_call_id == "c3" and admission.staging_chain == ["r1/c3"]
    assert admission.prev_len == len(TOKENS_3)
    assert admission.boundary_parent_call_id is None


# --- cap ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_count_context_rewrites_counts_committed_boundary_roots(store):
    assert await count_context_rewrites(store, "r1") == 0
    await _seed_compaction(store)
    assert await count_context_rewrites(store, "r1") == 0
    await _seed_second_compaction(store)
    assert await count_context_rewrites(store, "r1") == 1
    await store.record_failure("r1", "c9", "worker_capture_failed")
    assert await count_context_rewrites(store, "r1") == 1


@pytest.mark.asyncio
async def test_first_rebase_is_admitted_under_cap(store):
    await _seed_compaction(store)
    context = await _admit(store, POST_COMPACTION, rebase_on_output_match=True, max_context_rewrites_per_rollout=1)
    assert context.capture_admission is not None
    assert context.capture_admission.boundary_parent_call_id == "c2"
    assert context.compaction_cap_exceeded is False
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_rebase_beyond_cap_is_refused_without_failure_row(store):
    await _seed_compaction(store)
    await _seed_second_compaction(store)  # one rebased root (c3) already committed
    context = await _admit(
        store,
        SECOND_POST_COMPACTION,
        model_call_id="c5",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=1,
    )
    assert context.parent_resolution is not None
    assert context.parent_resolution.status == ParentResolutionStatus.REBASED
    assert context.parent_resolution.boundary_parent_call_id == "c4"
    assert context.capture_admission is None
    assert context.compaction_cap_exceeded is True
    assert await _failures(store) == []
    manifest = RolloutManifest.model_validate(await store.manifest("r1"))
    assert sorted(record.model_call_id for record in manifest.records) == ["c1", "c2", "c3", "c4"]


@pytest.mark.asyncio
async def test_cap_of_two_admits_the_second_rebase(store):
    await _seed_compaction(store)
    await _seed_second_compaction(store)
    context = await _admit(
        store,
        SECOND_POST_COMPACTION,
        model_call_id="c5",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=2,
    )
    assert context.capture_admission is not None
    assert context.capture_admission.boundary_parent_call_id == "c4"
    assert context.compaction_cap_exceeded is False


@pytest.mark.asyncio
async def test_cap_does_not_touch_continuations_or_roots(store):
    await _seed_compaction(store)
    await _seed_second_compaction(store)
    continuation = await _admit(
        store,
        SECOND_SUMMARY_REQUEST + [SUMMARY_2, USER_3],
        model_call_id="c6",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=1,
    )
    assert continuation.capture_admission is not None and continuation.capture_admission.mode == "token_in"
    assert continuation.compaction_cap_exceeded is False
    subagent_root = await _admit(
        store,
        [SYSTEM, {"role": "user", "content": "subagent task"}],
        model_call_id="c7",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=1,
    )
    assert subagent_root.capture_admission is not None and subagent_root.capture_admission.mode == "text"
    assert subagent_root.capture_admission.boundary_parent_call_id is None
    assert subagent_root.compaction_cap_exceeded is False


# --- stock OpenCode 1.17.11 request shapes --------------------------------------
# Ported from the verifier's repro_stock_shapes.py so they stay pinned. Each
# committed call is recorded with the request it really saw. Sources (git show
# 7c0e1b431:packages/opencode/src/session/...): compaction.ts renders the head
# with toolOutputMaxChars=2000 and hides earlier compaction user/summary pairs;
# message-v2.ts truncateToolOutput appends the marker below and renders a pruned
# tool result as "[Old tool result content cleared]".

SYS_MAIN = {"role": "system", "content": "coding prompt + environment (date 2026-09-30)"}
SYS_COMP = {"role": "system", "content": "You are an anchored context summarization assistant..."}
TASK = {"role": "user", "content": "fix the bug"}
TOOL_OUTPUT_MAX_CHARS = 2_000
PRUNED_TOOL_OUTPUT = "[Old tool result content cleared]"
PROMPT_1 = {"role": "user", "content": "Create a new anchored summary from the conversation history. ..."}
S1 = {"role": "assistant", "content": "<think>sum</think>## Goal\nfix the bug\n## Progress\n..."}
S1_ALT = {"role": "assistant", "content": "<think>sum</think>## Goal\nfix the bug\n## Progress\n(retried wording)"}
PROMPT_2 = {
    "role": "user",
    "content": "Update the anchored summary below ... <previous-summary>" + S1["content"] + "</previous-summary> ...",
}
S2 = {"role": "assistant", "content": "<think>sum2</think>## Goal\nfix the bug\n## Progress\nmore..."}
CONT = USER_CONTINUE
WHAT = USER_WHAT


def _a(i: int) -> dict:
    return {
        "role": "assistant",
        "content": f"<think>r{i}</think>step {i}",
        "tool_calls": [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": "read", "arguments": f'{{"filePath": "f{i}.py"}}'},
            }
        ],
    }


def _t(i: int, n: int = 5_000) -> dict:
    """A tool output longer than TOOL_OUTPUT_MAX_CHARS."""
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": "x" * n}


def _t_trunc(i: int, n: int = 5_000) -> dict:
    """The same output as stock renders it in a summary request."""
    text = "x" * n
    truncated = text[:TOOL_OUTPUT_MAX_CHARS]
    omitted = len(text) - TOOL_OUTPUT_MAX_CHARS
    return {
        "role": "tool",
        "tool_call_id": f"call_{i}",
        "content": f"{truncated}\n[Tool output truncated for compaction: omitted {omitted} chars]",
    }


def _t_pruned(i: int) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": PRUNED_TOOL_OUTPUT}


def _chain0_request(i: int) -> list[dict]:
    """The request of ordinary call c_i: everything before A_i."""
    items = [SYS_MAIN, TASK]
    for j in range(1, i):
        items += [_a(j), _t(j)]
    return items


def _summary_request(head_calls: int) -> list[dict]:
    """Stock S1 request: head = chain0 before the retained tail, tool outputs truncated."""
    items = [SYS_COMP, TASK]
    for j in range(1, head_calls + 1):
        items += [_a(j), _t_trunc(j)]
    return items + [PROMPT_1]


class _Ledger:
    """Commit stock-shaped calls to a store in order, with distinct hashes."""

    def __init__(self, store) -> None:
        self.store = store
        self.count = 0

    async def commit(self, call_id: str, request: list[dict], response: dict, *, parent=None, boundary=None):
        self.count += 1
        tokens = [self.count] * 10
        record = _call_record(
            call_id,
            request_items=request,
            response_items=[response],
            parent_call_id=parent,
            prev_len=0 if parent is None else 10,
            delta_len=10,
            chain_hash=compute_chain_hash(None, tokens),
            cumulative_hash=hash_token_ids(tokens + [self.count]),
            boundary_parent_call_id=boundary,
        )
        await self.store.record(_commit(record, request, [response], staging_chain=(f"r1/{call_id}",)))


async def _seed_chain0(ledger: _Ledger, calls: int) -> None:
    for i in range(1, calls + 1):
        await ledger.commit(f"c{i}", _chain0_request(i), _a(i), parent=None if i == 1 else f"c{i - 1}")


async def _boundaries(store) -> dict[str, str | None]:
    manifest = RolloutManifest.model_validate(await store.manifest("r1"))
    return {record.model_call_id: record.boundary_parent_call_id for record in manifest.records}


# Three ordinary calls; the retained tail is [A3, T3], so the head covers c1 and c2.
S1_REQUEST = _summary_request(2)
R1_WITH_TAIL = [SYS_MAIN, WHAT, S1, _a(3), _t(3), CONT]
R1_NO_TAIL = [SYS_MAIN, WHAT, S1, CONT]


@pytest.mark.asyncio
async def test_stock_summary_request_with_truncated_tool_outputs_rebases_onto_last_head_call(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    # Flag off: byte-identical to before (the request extends no verified context).
    default = await store.resolve("r1", S1_REQUEST, identity=CallIdentity())
    assert default.status == ParentResolutionStatus.UNRESOLVED and default.reason == "no_match"
    # Rule A: same model-authored turns as c2's continuation, only tool outputs rewritten.
    resolution = await store.resolve("r1", S1_REQUEST, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "c2"
    context = await _admit(store, S1_REQUEST, model_call_id="s1", rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.mode == "text"
    assert context.capture_admission.boundary_parent_call_id == "c2"
    assert context.capture_admission.parent_call_id is None
    assert await _failures(store) == []
    # Without the truncation the same request is a verified continuation of c2 (precedence).
    untruncated = [SYS_COMP, TASK, _a(1), _t(1), _a(2), _t(2), PROMPT_1]
    continuation = await store.resolve("r1", untruncated, identity=CallIdentity(), rebase_on_output_match=True)
    assert continuation.status == ParentResolutionStatus.RESOLVED
    assert continuation.match is not None and continuation.match.model_call_id == "c2"


@pytest.mark.asyncio
async def test_prune_cleared_tool_results_rebase_onto_the_continued_call(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    # compaction.prune cleared T1 inside an otherwise ordinary continuation of c3.
    pruned = [SYS_MAIN, TASK, _a(1), _t_pruned(1), _a(2), _t(2), _a(3), _t(3)]
    assert (await store.resolve("r1", pruned, identity=CallIdentity())).status == ParentResolutionStatus.UNRESOLVED
    resolution = await store.resolve("r1", pruned, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "c3"
    context = await _admit(store, pruned, model_call_id="c4", rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.boundary_parent_call_id == "c3"
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_summary_request_with_edited_assistant_turn_stays_unresolved(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    edited_turn = {**_a(2), "content": "<think>r2</think>never said"}
    edited = [SYS_COMP, TASK, _a(1), _t_trunc(1), edited_turn, _t_trunc(2), PROMPT_1]
    resolution = await store.resolve("r1", edited, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    # Rule A has no candidate; rule B finds A1 (c1, context 2) at position 2: same depth.
    assert resolution.reason == REBASE_CONTEXT_NOT_LONGER_REASON
    context = await _admit(store, edited, model_call_id="s1", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_relaxed_digest_does_not_admit_user_edits(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    edited_user = [SYS_COMP, {"role": "user", "content": "fix a different bug"}] + S1_REQUEST[2:]
    resolution = await store.resolve("r1", edited_user, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == REBASE_CONTEXT_NOT_LONGER_REASON
    context = await _admit(store, edited_user, model_call_id="s1", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_items", [R1_WITH_TAIL, R1_NO_TAIL], ids=["tail", "no_tail"])
async def test_first_post_compaction_request_rebases_onto_summary_call(store, request_items):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    resolution = await store.resolve("r1", request_items, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "s1"
    context = await _admit(store, request_items, model_call_id="r1", rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.boundary_parent_call_id == "s1"
    assert await _failures(store) == []
    # The post-compaction chain continues normally from the rebased root.
    await ledger.commit("r1", request_items, _a(4), boundary="s1")
    continuation = await store.resolve(
        "r1", request_items + [_a(4), _t(4)], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert continuation.status == ParentResolutionStatus.RESOLVED
    assert continuation.match is not None and continuation.match.model_call_id == "r1"


@pytest.mark.asyncio
async def test_multi_call_tail_rebases_onto_summary_not_last_tail_call(store):
    """The retained tail may hold several calls; the summary is still the newest output.

    Here c4 ran on 8 items and s1 on 7, so a greatest-``context_len`` rule would
    name c4; recency (commit order) names s1.
    """
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 4)
    summary_request = _summary_request(2)  # tail = [A3, T3, A4, T4]
    assert len(summary_request) == 7 and len(_chain0_request(4)) == 8
    await ledger.commit("s1", summary_request, S1, boundary="c2")
    r1 = [SYS_MAIN, WHAT, S1, _a(3), _t(3), _a(4), _t(4), CONT]
    resolution = await store.resolve("r1", r1, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "s1"


async def _seed_first_compaction(ledger: _Ledger) -> None:
    """c1..c3, summary s1 (boundary c2), post-compaction r1 (boundary s1) and r2."""
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("r1", R1_WITH_TAIL, _a(4), boundary="s1")
    await ledger.commit("r2", R1_WITH_TAIL + [_a(4), _t(4)], _a(5), parent="r1")


# Second summary request: compaction-1 user + S1 hidden, previous summary only in the
# prompt as user text, tail2 = [A5, T5] excluded, tool outputs truncated again.
S2_REQUEST_TAIL_FIRST = [SYS_COMP, _a(3), _t_trunc(3), CONT, _a(4), _t_trunc(4), PROMPT_2]
S2_REQUEST_NO_TAIL1 = [SYS_COMP, CONT, _a(4), _t_trunc(4), PROMPT_2]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_items", [S2_REQUEST_TAIL_FIRST, S2_REQUEST_NO_TAIL1], ids=["tail1_kept", "no_tail1"])
async def test_second_summary_request_rebases_onto_last_post_compaction_call(store, request_items):
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)
    resolution = await store.resolve("r1", request_items, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    # A3 is c3's output (chain0) and A4 is r1's; r1 is the newest output the request carries.
    assert resolution.boundary_parent_call_id == "r1"
    context = await _admit(store, request_items, model_call_id="s2", rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.boundary_parent_call_id == "r1"
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_second_summary_request_keeping_the_summary_is_a_plain_continuation(store):
    """The implementer's original fixture shape (S1 kept, no truncation) still resolves."""
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)
    impl_shape = [SYS_COMP, WHAT, S1, _a(3), _t(3), CONT, _a(4), _t(4), PROMPT_2]
    resolution = await store.resolve("r1", impl_shape, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert resolution.match is not None and resolution.match.model_call_id == "r1"


@pytest.mark.asyncio
async def test_second_summary_request_prefers_recency_over_context_length(store):
    """chain0 longer than the post-compaction chain: the boundary is still the newest output."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 6)  # c6 ran on 12 items
    summary_request = _summary_request(5)  # tail = [A6, T6]
    await ledger.commit("s1", summary_request, S1, boundary="c5")
    r1_request = [SYS_MAIN, WHAT, S1, _a(6), _t(6), CONT]  # r1 runs on 6 items
    await ledger.commit("r1", r1_request, _a(7), boundary="s1")
    await ledger.commit("r2", r1_request + [_a(7), _t(7)], _a(8), parent="r1")
    s2_request = [SYS_COMP, _a(6), _t_trunc(6), CONT, _a(7), _t_trunc(7), PROMPT_2]
    resolution = await store.resolve("r1", s2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "r1"  # not c6 (context 12 > r1's 6)


@pytest.mark.asyncio
async def test_second_post_compaction_request_rebases_onto_second_summary(store):
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, S2, boundary="r1")
    r2_request = [SYS_MAIN, WHAT, S2, _a(5), _t(5), CONT]
    resolution = await store.resolve("r1", r2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "s2"
    await ledger.commit("r3", r2_request, _a(6), boundary="s2")
    # Three roots per compaction boundary pair: chain0, the summary, the post-compaction chain.
    assert await _boundaries(store) == {
        "c1": None,
        "c2": None,
        "c3": None,
        "s1": "c2",
        "r1": "s1",
        "r2": None,
        "s2": "r1",
        "r3": "s2",
    }
    assert await count_context_rewrites(store, "r1") == 4


@pytest.mark.asyncio
async def test_stock_duplicate_summary_rows_are_rebase_ambiguous(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1a", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("s1b", S1_REQUEST, S1, boundary="c2")  # byte-identical retry
    resolution = await store.resolve("r1", R1_NO_TAIL, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == REBASE_AMBIGUOUS_REASON
    context = await _admit(store, R1_NO_TAIL, model_call_id="r1", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_identical_summary_rows_with_a_retained_tail_are_rebase_ambiguous(store):
    """A byte-identical summary retry beside a retained tail: the tail call must not become the boundary."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1a", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("s1b", S1_REQUEST, S1, boundary="c2")  # byte-identical retry
    # R1_WITH_TAIL carries S1 (ambiguous: s1a, s1b) and A3 (unambiguous: c3, committed BEFORE both).
    resolution = await store.resolve("r1", R1_WITH_TAIL, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == REBASE_AMBIGUOUS_REASON  # not REBASED c3
    context = await _admit(store, R1_WITH_TAIL, model_call_id="r1", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [True, False], ids=["tail", "no_tail"])
async def test_second_summary_identical_to_the_first_rebases_onto_the_second_summary(store, tail):
    """S2 == S1 byte for byte (the update summary copied the previous one, as in v1long-03 rollouts ef38713b..._g13
    and 36d578f3..._g0-a1): S1 matches s1 and s2, written on different contexts, so the second post-compaction
    request continues the newer, s2, instead of failing closed or rebasing onto the tail call r2."""
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)  # c1..c3, s1 (boundary c2), r1 (boundary s1), r2
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, S1, boundary="r1")  # same text as s1
    # S1 matches s1 and s2 (s2 newest); A5 matches r2 (older than s2).
    r2_request = [SYS_MAIN, WHAT, S1] + ([_a(5), _t(5)] if tail else []) + [CONT]
    resolution = await store.resolve("r1", r2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "s2")
    context = await _admit(store, r2_request, model_call_id="x1", rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.mode == "text"
    assert context.capture_admission.boundary_parent_call_id == "s2"
    assert await _failures(store) == []
    # The new segment continues normally from its rebased root.
    await ledger.commit("x1", r2_request, _a(6), boundary="s2")
    continuation = await store.resolve(
        "r1", r2_request + [_a(6), _t(6)], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert continuation.status == ParentResolutionStatus.RESOLVED
    assert continuation.match is not None and continuation.match.model_call_id == "x1"


EMPTY_TURN = {"role": "assistant", "content": ""}
BLANK_TURN = {"role": "assistant", "content": "\n"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn", "retried", "expected"),
    [
        (S1, False, (ParentResolutionStatus.REBASED, None, "s2")),
        (S1, True, (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON, None)),
        (EMPTY_TURN, False, (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON, None)),
        (BLANK_TURN, False, (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON, None)),
        (_a(9), False, (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON, None)),
    ],
    ids=["text", "text_answered_twice", "empty", "blank", "tool_call"],
)
async def test_only_a_text_written_on_different_contexts_names_its_newest_row(store, turn, retried, expected):
    """The summary slot holds ``turn``, written by s1 and again by s2 on the second summary request. Only a plain text
    rebases onto s2. Still ambiguous: the second summary request answered twice (s2, s2b on one context), turns
    without text (every empty or blank turn shares one fingerprint) and tool-call turns (equal only with equal ids)."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, turn, boundary="c2")
    r1_request = [SYS_MAIN, WHAT, turn, _a(3), _t(3), CONT]
    await ledger.commit("r1", r1_request, _a(4), boundary="s1")
    await ledger.commit("r2", r1_request + [_a(4), _t(4)], _a(5), parent="r1")
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, turn, boundary="r1")
    if retried:
        await ledger.commit("s2b", S2_REQUEST_TAIL_FIRST, turn, boundary="r1")
    resolution = await store.resolve(
        "r1", [SYS_MAIN, WHAT, turn, _a(5), _t(5), CONT], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert (resolution.status, resolution.reason or None, resolution.boundary_parent_call_id) == expected


# A mid-compaction relaunch: OpenCode redoes summary 2 but parents it to the relaunch prompt, so the next request
# carries the whole post-compaction-1 history (compaction 2's request renders as WHAT) with the redone summary at its
# end, at position 11, deeper than the redone call's 7-item context.
REPARENTED_HEAD = R1_WITH_TAIL + [_a(4), _t(4), _a(5), _t(5), WHAT]


@pytest.mark.asyncio
@pytest.mark.parametrize("redone", [S2, S1], ids=["new_text", "repeats_s1"])
async def test_a_summary_redone_under_the_uncompacted_history_stays_poisoned(store, redone):
    """That request continues no call, whether the redone text is new or repeats S1 (S1 at position 2 then matches
    the redone row too): it is poisoned as before."""
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)  # c1..c3, s1 (boundary c2), r1 (boundary s1), r2
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, redone, boundary="r1")
    reparented = REPARENTED_HEAD + [redone, CONT]
    resolution = await store.resolve("r1", reparented, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    context = await _admit(store, reparented, model_call_id="x1", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
@pytest.mark.parametrize("redone", [S2, S1], ids=["new_text", "repeats_s1"])
async def test_a_redone_summary_is_checked_at_its_own_position(store, redone):
    """At position 2 (S1) s2's 7-item context would pass the depth check; the repeated text is checked at its last
    position, where the redone summary sits, so it fails for the reason a redone summary with new text does."""
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, redone, boundary="r1")
    resolution = await store.resolve(
        "r1", REPARENTED_HEAD + [redone, CONT], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert (resolution.status, resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )


@pytest.mark.asyncio
async def test_older_ambiguous_pair_does_not_block_a_newer_unambiguous_output(store):
    """d1/r1 = byte-identical retry of the first post-compaction call, r2 continued r1: the second summary
    request carries A4 (ambiguous: d1, r1) and A5 (r2, committed after both), so the boundary is r2."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("d1", R1_WITH_TAIL, _a(4), boundary="s1")
    await ledger.commit("r1", R1_WITH_TAIL, _a(4), boundary="s1")  # identical retry
    await ledger.commit("r2", R1_WITH_TAIL + [_a(4), _t(4)], _a(5), parent="r1")
    s2_request = [SYS_COMP, _a(3), _t_trunc(3), CONT, _a(4), _t_trunc(4), _a(5), _t_trunc(5), PROMPT_2]
    resolution = await store.resolve("r1", s2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "r2"
    # With A5 left out (tail2 = [A5, T5]) the ambiguous pair is the newest output the request carries.
    resolution = await store.resolve("r1", S2_REQUEST_TAIL_FIRST, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.reason) == (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON)


@pytest.mark.asyncio
async def test_matching_row_beats_latest_row(store):
    """Candidate selection is content-driven, not recency-of-ledger-head-driven (PR 3368 R2)."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("s1_retry", S1_REQUEST, S1_ALT, boundary="c2")  # latest row, other text
    resolution = await store.resolve("r1", R1_WITH_TAIL, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert resolution.boundary_parent_call_id == "s1"
    other = await store.resolve(
        "r1", [SYS_MAIN, WHAT, S1_ALT, _a(3), _t(3), CONT], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert other.status == ParentResolutionStatus.REBASED
    assert other.boundary_parent_call_id == "s1_retry"


@pytest.mark.asyncio
async def test_count_context_rewrites_counts_distinct_boundaries(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    assert await count_context_rewrites(store, "r1") == 0
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    assert await count_context_rewrites(store, "r1") == 1
    await ledger.commit("r1", R1_WITH_TAIL, _a(4), boundary="s1")
    assert await count_context_rewrites(store, "r1") == 2
    # A retried first post-compaction request commits a second root under the same boundary.
    await ledger.commit("r1_retry", R1_WITH_TAIL, {**_a(4), "content": "<think>r4b</think>step 4b"}, boundary="s1")
    assert await count_context_rewrites(store, "r1") == 2
    assert await committed_context_rewrite_boundaries(store, "r1") == {"c2", "s1"}


@pytest.mark.asyncio
async def test_retried_post_compaction_request_does_not_consume_a_cap_unit(store):
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    await ledger.commit("r1", R1_WITH_TAIL, _a(4), boundary="s1")
    # Two distinct boundaries are committed; a retry of R1 names the committed boundary s1.
    retry = await _admit(
        store, R1_WITH_TAIL, model_call_id="r1_retry", rebase_on_output_match=True, max_context_rewrites_per_rollout=2
    )
    assert retry.capture_admission is not None and retry.capture_admission.boundary_parent_call_id == "s1"
    assert retry.compaction_cap_exceeded is False
    # A new rewrite (the second summary request, boundary r1) is beyond the cap.
    await ledger.commit("r2", R1_WITH_TAIL + [_a(4), _t(4)], _a(5), parent="r1")
    capped = await _admit(
        store,
        S2_REQUEST_TAIL_FIRST,
        model_call_id="s2",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=2,
    )
    assert capped.parent_resolution is not None
    assert capped.parent_resolution.status == ParentResolutionStatus.REBASED
    assert capped.parent_resolution.boundary_parent_call_id == "r1"
    assert capped.capture_admission is None and capped.compaction_cap_exceeded is True
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_rows_without_relaxed_digest_fall_through_to_rule_b(store, tmp_path):
    """Rows written before the column existed cannot satisfy rule A."""
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    if isinstance(store, FileLineageStore):
        path = tmp_path / "r1.lineage.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(row.pop("context_digest_relaxed") for row in rows)
        path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))
        store = FileLineageStore(tmp_path)  # fresh handle, no cached rows
    else:
        for node in store.index.for_rollout("r1").by_call_id.values():
            node.context_digest_relaxed = ""
    resolution = await store.resolve("r1", S1_REQUEST, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    # Rule B: A2 (c2, context 4) sits at position 4 -> not a rewrite onto a shorter context.
    assert resolution.reason == REBASE_CONTEXT_NOT_LONGER_REASON
    # Rule B itself still works alongside rows without the column.
    await _Ledger(store).commit("s1", S1_REQUEST, S1, boundary="c2")
    post = await store.resolve("r1", R1_WITH_TAIL, identity=CallIdentity(), rebase_on_output_match=True)
    assert post.status == ParentResolutionStatus.REBASED and post.boundary_parent_call_id == "s1"


def test_token_entry_path_rule_a_requires_relaxed_column():
    """The incremental index built from TokenEntry rows carries the relaxed digest via stamp_continuation."""

    def entry_for(call_id: str, request: list[dict], response: dict) -> TokenEntry:
        entry = TokenEntry(
            capture_key="r1",
            model_call_id=call_id,
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4],
            generation_log_probs=[0.0],
            output_items=[{"type": "message", **response}],
        )
        stamp_continuation(entry, request)
        return stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)

    entries = [entry_for(f"c{i}", _chain0_request(i), _a(i)) for i in (1, 2, 3)]
    assert entries[1].continuation_context_digest_relaxed == conversation_digest_without_tool_results(
        _chain0_request(2)
    )
    lineage = RolloutLineage()
    for entry in entries:
        lineage.add_entry(entry, store_tokens=False)
    status, node, _ = lineage.resolve_node(S1_REQUEST, rebase_on_output_match=True)
    assert status == ParentResolutionStatus.REBASED and node.call_id == "c2"

    legacy = RolloutLineage()
    for entry in entries:
        legacy.add_entry(entry.model_copy(update={"continuation_context_digest_relaxed": ""}), store_tokens=False)
    status, node, reason = legacy.resolve_node(S1_REQUEST, rebase_on_output_match=True)
    assert status == ParentResolutionStatus.UNRESOLVED and reason == REBASE_CONTEXT_NOT_LONGER_REASON


def test_rollout_lineage_stock_scenarios_match_repro():
    """The pure index reproduces every scenario of the verifier's repro_stock_shapes.py."""
    lineage = RolloutLineage()

    def rec(call_id: str, request: list[dict], response: dict) -> None:
        lineage.record(call_id, request + [response], [0], f"d-{call_id}", context_len=len(request))

    def resolve(request: list[dict]):
        status, node, reason = lineage.resolve_node(request, rebase_on_output_match=True)
        return status, getattr(node, "call_id", None), reason

    for i in (1, 2, 3):
        rec(f"c{i}", _chain0_request(i), _a(i))
    # A: the summary request as stock renders it, and as the implementer modelled it.
    assert resolve(S1_REQUEST) == (ParentResolutionStatus.REBASED, "c2", "")
    untruncated = [SYS_COMP, TASK, _a(1), _t(1), _a(2), _t(2), PROMPT_1]
    assert resolve(untruncated) == (ParentResolutionStatus.RESOLVED, "c2", "")
    rec("s1", S1_REQUEST, S1)
    # B: first post-compaction request with the retained tail, then its continuation.
    assert resolve(R1_WITH_TAIL) == (ParentResolutionStatus.REBASED, "s1", "")
    rec("r1", R1_WITH_TAIL, _a(4))
    assert resolve(R1_WITH_TAIL + [_a(4), _t(4)]) == (ParentResolutionStatus.RESOLVED, "r1", "")
    rec("r2", R1_WITH_TAIL + [_a(4), _t(4)], _a(5))
    # C: second summary request (previous summary hidden) with and without tail1.
    assert resolve(S2_REQUEST_TAIL_FIRST) == (ParentResolutionStatus.REBASED, "r1", "")
    assert resolve(S2_REQUEST_NO_TAIL1) == (ParentResolutionStatus.REBASED, "r1", "")
    # D: MAX_STEPS_PROMPT appends a non-model assistant item.
    max_steps = [SYS_MAIN, TASK, _a(1), _t(1), {"role": "assistant", "content": "MAX STEPS"}]
    assert resolve(max_steps) == (ParentResolutionStatus.UNRESOLVED, None, REBASE_CONTEXT_NOT_LONGER_REASON)
    # F: quoted / echoed assistant text is not model-authored.
    quoted = [SYS_MAIN, {"role": "user", "content": _a(1)["content"]}]
    assert resolve(quoted) == (ParentResolutionStatus.ROOT, None, "")
    echo = [SYS_MAIN, TASK, _a(1), {"role": "tool", "tool_call_id": "call_1", "content": _a(1)["content"]}]
    assert resolve(echo) == (ParentResolutionStatus.RESOLVED, "c1", "")
    # E: two byte-identical summary rows.
    duplicate = RolloutLineage()
    for i in (1, 2):
        duplicate.record(f"c{i}", _chain0_request(i) + [_a(i)], [0], f"d{i}", context_len=len(_chain0_request(i)))
    for call_id in ("s1a", "s1b"):
        request = _summary_request(1)
        duplicate.record(call_id, request + [S1], [0], f"d-{call_id}", context_len=len(request))
    status, node, reason = duplicate.resolve_node(R1_NO_TAIL, rebase_on_output_match=True)
    assert status == ParentResolutionStatus.UNRESOLVED and reason == REBASE_AMBIGUOUS_REASON


# --- checkpoint restore: rebased roots across attempts ----------------------------------------------------------
# A turn-level restore exports an attempt's ledger rows as dicts and installs them, stamped with the capture key
# they were staged under, as the ledger of the next attempt. The relaunched harness then re-issues its next
# request under that attempt, so rules A and B (and the cap) must work against the carried-over rows.


def _restore_next_attempt(store: FileLineageStore, rollout_id: str = "r1") -> str:
    """Checkpoint ``rollout_id``'s ledger and restore it as the next attempt, as the policy model participant does."""
    records = export_model_records(store, [EpisodeId(rollout_id=rollout_id)], [], {})
    import_model_records(store, records)
    return EpisodeId(rollout_id=rollout_id, attempt=1).capture_key


@pytest.mark.asyncio
async def test_restore_carries_every_column_the_rebase_rules_read(tmp_path):
    store = FileLineageStore(tmp_path)
    ledger = _Ledger(store)
    await _seed_chain0(ledger, 3)
    await ledger.commit("s1", S1_REQUEST, S1, boundary="c2")
    before = {row["model_call_id"]: row for row in store.export_rows("r1")}

    restored_key = _restore_next_attempt(store)

    assert restored_key == "r1-a1"
    after = {row["model_call_id"]: row for row in store.export_rows(restored_key)}
    # The restore adds only the stamp naming the attempt that staged each call.
    assert after == {call_id: {**row, "source_capture_key": "r1"} for call_id, row in before.items()}
    summary_row = after["s1"]
    assert summary_row["boundary_parent_call_id"] == "c2"
    assert summary_row["output_fingerprint"] == assistant_fingerprint([S1])
    assert summary_row["context_digest_relaxed"] == conversation_digest_without_tool_results(S1_REQUEST)
    manifest = RolloutManifest.model_validate(await store.manifest(restored_key))
    placement = {
        record.model_call_id: (record.boundary_parent_call_id, record.source_capture_key)
        for record in manifest.records
    }
    assert placement == {"c1": (None, "r1"), "c2": (None, "r1"), "c3": (None, "r1"), "s1": ("c2", "r1")}


@pytest.mark.asyncio
async def test_restored_attempt_resolves_a_reissued_summary_request_with_rule_a(tmp_path):
    store = FileLineageStore(tmp_path)
    await _seed_chain0(_Ledger(store), 3)
    restored_key = _restore_next_attempt(store)

    resolution = await store.resolve(restored_key, S1_REQUEST, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "c2")
    context = await _admit(store, S1_REQUEST, rollout_id=restored_key, model_call_id="s1", rebase_on_output_match=True)
    admission = context.capture_admission
    assert admission is not None and admission.mode == "text" and admission.parent_call_id is None
    assert (admission.rollout_id, admission.boundary_parent_call_id) == (restored_key, "c2")
    assert await _failures(store, rollout_id=restored_key) == []
    # Without the rewrite the same request still continues the carried-over row with token reuse.
    untruncated = [SYS_COMP, TASK, _a(1), _t(1), _a(2), _t(2), PROMPT_1]
    continuation = await store.resolve(restored_key, untruncated, identity=CallIdentity(), rebase_on_output_match=True)
    assert continuation.status == ParentResolutionStatus.RESOLVED
    assert continuation.match is not None and continuation.match.model_call_id == "c2"


@pytest.mark.asyncio
async def test_restored_attempt_rebases_with_rule_b_and_caps_on_carried_over_boundaries(tmp_path):
    store = FileLineageStore(tmp_path)
    await _seed_first_compaction(_Ledger(store))  # c1..c3, s1 (boundary c2), r1 (boundary s1), r2
    restored_key = _restore_next_attempt(store)

    # The first post-compaction request re-issued after the restore: the summary is the newest output.
    first = await store.resolve(restored_key, R1_WITH_TAIL, identity=CallIdentity(), rebase_on_output_match=True)
    assert (first.status, first.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "s1")
    # The second summary request: recency is the exported row order, so r1 (not c3) is the boundary.
    second = await store.resolve(
        restored_key, S2_REQUEST_TAIL_FIRST, identity=CallIdentity(), rebase_on_output_match=True
    )
    assert (second.status, second.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "r1")
    # Boundaries committed before the checkpoint count toward the cap of the restored attempt.
    assert await committed_context_rewrite_boundaries(store, restored_key) == {"c2", "s1"}
    capped = await _admit(
        store,
        S2_REQUEST_TAIL_FIRST,
        rollout_id=restored_key,
        model_call_id="s2",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=2,
    )
    assert capped.capture_admission is None and capped.compaction_cap_exceeded is True
    admitted = await _admit(
        store,
        S2_REQUEST_TAIL_FIRST,
        rollout_id=restored_key,
        model_call_id="s2",
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=3,
    )
    assert admitted.capture_admission is not None and admitted.capture_admission.boundary_parent_call_id == "r1"
    assert await _failures(store, rollout_id=restored_key) == []


@pytest.mark.asyncio
async def test_restored_attempt_rebases_onto_a_second_summary_identical_to_the_first(tmp_path):
    """The carried-over rows keep their context digests, so a repeated summary resolves after a restore too."""
    store = FileLineageStore(tmp_path)
    ledger = _Ledger(store)
    await _seed_first_compaction(ledger)  # c1..c3, s1 (boundary c2), r1 (boundary s1), r2
    await ledger.commit("s2", S2_REQUEST_TAIL_FIRST, S1, boundary="r1")  # same text as s1
    restored_key = _restore_next_attempt(store)

    r2_request = [SYS_MAIN, WHAT, S1, _a(5), _t(5), CONT]
    resolution = await store.resolve(restored_key, r2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "s2")


@pytest.mark.asyncio
async def test_rule_a_ignores_ledger_rows_of_another_fingerprint_version(tmp_path):
    """A row the continuation pass ignores (another fingerprint algorithm, e.g. carried over from another build)
    cannot anchor a rule-A rebase either."""
    await _seed_chain0(_Ledger(FileLineageStore(tmp_path)), 3)
    path = tmp_path / "r1.lineage.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["model_call_id"] == "c2":
            row["fingerprint_version"] = FINGERPRINT_VERSION + 1
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))
    store = FileLineageStore(tmp_path)  # fresh handle, no cached rows

    resolution = await store.resolve("r1", S1_REQUEST, identity=CallIdentity(), rebase_on_output_match=True)

    # No current-version rule-A candidate; rule B sees only A1 (c1, context 2) at position 2.
    assert (resolution.status, resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )


@pytest.mark.asyncio
async def test_cap_read_after_a_retire_leaves_the_call_unadmitted_without_a_failure_row(tmp_path):
    class RetiredBeforeTheCapRead(FileLineageStore):
        async def manifest(self, rollout_id: str) -> dict:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")

    await _seed_compaction(FileLineageStore(tmp_path))
    store = RetiredBeforeTheCapRead(tmp_path)

    context = await _admit(store, POST_COMPACTION, rebase_on_output_match=True, max_context_rewrites_per_rollout=1)

    assert context.parent_resolution is not None
    assert context.parent_resolution.status == ParentResolutionStatus.REBASED
    assert context.capture_admission is None and context.compaction_cap_exceeded is False
    assert await _failures(FileLineageStore(tmp_path)) == []


# --- end to end: sink -> ledger -> heuristic terminal -> forest rebuild --------------------------------------------
# Ported from the verifier's test_stock_shapes_end_to_end.py. Every request goes through ``resolve_parent`` and
# the row is committed as ``external_capture._finalize_admitted_response`` commits it, with internally consistent
# synthetic token deltas, so the committed manifest and snapshots feed ``select_terminal_call`` and
# ``verify_and_linearize_all`` unchanged. Rollout: chain0 c1..c5, compaction 1 (tail [A4, A5]) -> s1, retried
# first post-compaction call (d1 committed, then r1), r2 calls `task` -> subagent u1, u2 (B2 is r2's tool result),
# r3, compaction 2 (tail [A8] or none) -> s2, x1 (R2), x2 (final text).

SEGMENT = CHAIN_KIND_COMPACTION_SEGMENT
SUMMARY_KIND = CHAIN_KIND_COMPACTION_SUMMARY
SUBAGENT = CHAIN_KIND_SUBAGENT
TERMINAL = CHAIN_KIND_TERMINAL
SYS_SUB = {"role": "system", "content": "subagent prompt (date 2026-09-30)"}
TASK_SUB = {"role": "user", "content": "Find where parse_header() is called and report the call sites."}
B1 = {
    "role": "assistant",
    "content": "<think>b1</think>Searching.",
    "tool_calls": [
        {"id": "call_b1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern": "parse_header"}'}}
    ],
}
TB1 = {"role": "tool", "tool_call_id": "call_b1", "content": "src/parser.py:12\nsrc/cli.py:40"}
B2 = {"role": "assistant", "content": "parse_header() is called from src/parser.py:12 and src/cli.py:40."}


def _a_tool(i: int, *, name: str, arguments: str) -> dict:
    return {
        **_a(i),
        "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def _a_text(i: int, text: str) -> dict:
    return {**_a(i), "content": text}


def _final(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _prompt_2(previous: dict) -> dict:
    """buildPrompt({previousSummary}): the previous summary is user text, never an assistant item."""
    return {
        "role": "user",
        "content": "Update the anchored summary below ... <previous-summary>"
        + previous["content"]
        + "</previous-summary> ...",
    }


def _tool_for(assistant: dict, content: str) -> dict:
    return {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": content}


def _truncated(tool: dict) -> dict:
    """message-v2.ts truncateToolOutput as the summary request renders a tool message."""
    text = tool["content"]
    if len(text) <= TOOL_OUTPUT_MAX_CHARS:
        return dict(tool)
    omitted = len(text) - TOOL_OUTPUT_MAX_CHARS
    marker = f"\n[Tool output truncated for compaction: omitted {omitted} chars]"
    return {**tool, "content": text[:TOOL_OUTPUT_MAX_CHARS] + marker}


def _head(turns: list[tuple[dict, dict]]) -> list[dict]:
    items: list[dict] = []
    for assistant, tool in turns:
        items += [assistant, _truncated(tool)]
    return items


def _chain0_from(i: int, turns: dict[int, tuple[dict, dict]]) -> list[dict]:
    items = [SYS_MAIN, TASK]
    for j in range(1, i):
        items += list(turns[j])
    return items


class _Sim:
    """Resolve each request through the sink and commit the row the worker would stage."""

    def __init__(self, store, *, rebase: bool = True, cap: int | None = None) -> None:
        self.store = store
        self.rebase = rebase
        self.cap = cap
        self.clock = 1_000.0
        self.next_token = 1
        self.snapshots: dict[str, StagedCallBaseSnapshot] = {}
        self.cumulative: dict[str, list[int]] = {}
        self.requests: dict[str, list[dict]] = {}

    def tokens(self, n: int) -> list[int]:
        start = self.next_token
        self.next_token += n
        return list(range(start, start + n))

    async def admit(self, call_id: str, request: list[dict]) -> CaptureContext:
        context = CaptureContext(
            capture_key="r1",
            model_call_id=call_id,
            token_sink=None,
            lineage_store=self.store,
            external_staging=True,
            rebase_on_output_match=self.rebase,
            max_context_rewrites_per_rollout=self.cap,
        )
        self.clock += 1.0
        context.admitted_at = self.clock
        token = set_token_sink(context)
        try:
            await resolve_parent(request)
        finally:
            reset_token_sink(token)
        return context

    async def call(
        self,
        call_id: str,
        request: list[dict],
        response: dict | list[dict],
        *,
        tokens: tuple[list[int], list[int]] | None = None,
    ) -> CaptureContext:
        context = await self.admit(call_id, request)
        admission = context.capture_admission
        assert admission is not None, f"{call_id} was not admitted: {context.parent_resolution}"
        parent = admission.parent_call_id
        prefix = list(self.cumulative[parent]) if parent else []
        carry, generated = tokens if tokens is not None else (self.tokens(3 if parent is None else 2), self.tokens(2))
        delta = carry + generated
        masks = [0.0] * len(carry) + [1.0] * len(generated)
        logprobs = [0.0] * len(carry) + [-0.5] * len(generated)
        parent_snapshot = self.snapshots[parent] if parent else None
        chain_hash = compute_chain_hash(parent_snapshot.chain_hash if parent_snapshot else None, delta)
        cumulative_hash = hash_token_ids(prefix + delta)
        prev_len, delta_len = len(prefix), len(delta)
        assert prev_len == admission.prev_len, (call_id, prev_len, admission.prev_len)
        extras_digest = compute_extras_digest(None)
        common = dict(
            capture_key="r1",
            model_call_id=call_id,
            parent_call_id=parent,
            mode=admission.mode,
            prev_len=prev_len,
            delta_len=delta_len,
            cum_len=prev_len + delta_len,
            weight_version=1,
            extras_digest=extras_digest,
            chain_hash=chain_hash,
            cumulative_hash=cumulative_hash,
        )
        digest = compute_staging_digest(
            schema_version=STAGING_SCHEMA_VERSION,
            digest_version=STAGING_DIGEST_VERSION,
            extras_digest_version=EXTRAS_DIGEST_VERSION,
            token_ids_delta=delta,
            token_mask_delta=masks,
            generation_log_probs_delta=logprobs,
            **common,
        )
        snapshot = StagedCallBaseSnapshot(
            digest=digest,
            token_ids_delta=delta,
            token_mask_delta=masks,
            generation_log_probs_delta=logprobs,
            **common,
        )
        staging_key = f"r1/{call_id}"
        outputs = response if isinstance(response, list) else [response]
        record = CallRecord(
            model_call_id=call_id,
            parent_call_id=parent,
            prev_len=prev_len,
            delta_len=delta_len,
            cum_len=prev_len + delta_len,
            weight_version=1,
            digest=digest,
            extras_digest=extras_digest,
            staging_key=staging_key,
            mode=admission.mode,
            chain_hash=chain_hash,
            cumulative_hash=cumulative_hash,
            response_id=f"chatcmpl-{call_id}",
            admitted_at=context.admitted_at,
            output_fingerprint=assistant_fingerprint(outputs) or None,
            continuation_fingerprint=assistant_fingerprint(list(request) + outputs) or None,
            fingerprint_version=FINGERPRINT_VERSION,
            boundary_parent_call_id=admission.boundary_parent_call_id,
            retained_tail_call_id=admission.retained_tail_call_id,
            root_reason=admission.root_reason,
        )
        await self.store.record(
            CaptureLedgerCommit(
                capture_key="r1",
                record=record,
                staging_chain=tuple(admission.staging_chain) + (staging_key,),
                request_items=list(context.request_items or []),
                response_items=outputs,
            )
        )
        self.snapshots[call_id] = snapshot
        self.cumulative[call_id] = prefix + delta
        self.requests[call_id] = list(request)
        return context

    async def manifest(self) -> RolloutManifest:
        return RolloutManifest.model_validate(await self.store.manifest("r1"))

    async def receipt(self, terminal: str | None = None) -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot]]:
        manifest = await self.manifest()
        selection = "content"
        if terminal is None:
            chosen = select_terminal_call(manifest.records)
            assert chosen.reason == "selected", chosen
            terminal = chosen.terminal_model_call_id
            selection = "heuristic"
        receipt = RolloutReceipt(
            capture_key="r1", terminal_model_call_id=terminal, manifest=manifest.records, terminal_selection=selection
        )
        return receipt, [self.snapshots[record.model_call_id] for record in manifest.records]


def _outcome(context: CaptureContext) -> tuple[str, str | None]:
    resolution = context.parent_resolution
    assert resolution is not None
    if resolution.status == ParentResolutionStatus.RESOLVED:
        return ("resolved", resolution.match.model_call_id)
    if resolution.status == ParentResolutionStatus.REBASED:
        return ("rebased", resolution.boundary_parent_call_id)
    if resolution.status == ParentResolutionStatus.ROOT:
        return ("root", None)
    return ("unresolved", resolution.reason)


def _rows_of(result) -> list[tuple]:
    return [
        (row.terminal_model_call_id, row.chain_kind, row.segment_index, row.boundary_parent_call_id, row.chain_index)
        for row in result.rows
    ]


def _assert_rows_match_single_chain(result, receipt, snapshots) -> None:
    """Every published row equals the single-chain rebuild of a receipt declaring that row's leaf."""
    for row in result.rows:
        single = verify_and_linearize(
            receipt.model_copy(update={"terminal_model_call_id": row.terminal_model_call_id}), snapshots
        )
        assert dataclasses.replace(row, chain_index=0, chain_kind=TERMINAL, segment_index=0) == single


class _Stop(Exception):
    def __init__(self, request: list[dict]) -> None:
        self.request = request


async def _run_stock_rollout(
    sim: _Sim,
    *,
    stop_before: str | None = None,
    tail2: int = 1,
    s2: dict = S2,
    a5: dict | None = None,
    a7: dict | None = None,
    d1_identical: bool = False,
) -> dict[str, Any]:
    trace: dict[str, Any] = {}

    async def step(call_id, request, response, expect, **kw):
        if call_id == stop_before:
            raise _Stop(request)
        context = await sim.call(call_id, request, response, **kw)
        assert _outcome(context) == expect, (call_id, _outcome(context), expect)
        trace[call_id] = context
        return context

    turns = {i: (_a(i), _t(i)) for i in range(1, 6)}
    if a5 is not None:
        turns[5] = (a5, _tool_for(a5, "x" * 5_000))
    await step("c1", _chain0_from(1, turns), turns[1][0], ("root", None))
    for i in range(2, 6):
        await step(f"c{i}", _chain0_from(i, turns), turns[i][0], ("resolved", f"c{i - 1}"))
    # compaction 1: head = [TASK, A1..A3 (+ truncated outputs)], tail = [A4, A5]
    s1_request = [SYS_COMP, TASK] + _head([turns[1], turns[2], turns[3]]) + [PROMPT_1]
    await step("s1", s1_request, S1, ("rebased", "c3"))
    r1 = [SYS_MAIN, WHAT, S1, *turns[4], *turns[5], CONT]
    trace["R1"] = r1
    a6 = _a(6)
    if d1_identical:
        same = (sim.tokens(3), sim.tokens(2))
        await step("d1", r1, a6, ("rebased", "s1"), tokens=same)
        await step("r1", r1, a6, ("rebased", "s1"), tokens=same)
    else:
        await step("d1", r1, _a_text(6, "<think>r6a</think>step 6 (first attempt)"), ("rebased", "s1"))
        await step("r1", r1, a6, ("rebased", "s1"))
    arguments = json.dumps({"description": "find call sites", "prompt": TASK_SUB["content"]})
    a7 = a7 or _a_tool(7, name="task", arguments=arguments)
    t6 = _t(6)
    await step("r2", r1 + [a6, t6], a7, ("resolved", "d1" if d1_identical else "r1"))
    # subagent session (same rollout id, own system prompt)
    await step("u1", [SYS_SUB, TASK_SUB], B1, ("root", None))
    await step("u2", [SYS_SUB, TASK_SUB, B1, TB1], B2, ("resolved", "u1"))
    t7 = _tool_for(a7, B2["content"])  # the tool result echoes B2
    a8, t8 = _a(8), _t(8)
    await step("r3", r1 + [a6, t6, a7, t7], a8, ("resolved", "r2"))
    # compaction 2: visible = [WHAT, S1, A4, A5, CONT, A6, A7, A8]; WHAT + S1 hidden; tail2 = [A8] or none
    post_turns = [(a6, t6), (a7, t7), (a8, t8)]
    head2 = _head([turns[4], turns[5]]) + [CONT] + _head(post_turns[: len(post_turns) - tail2])
    s2_request = [SYS_COMP] + head2 + [_prompt_2(S1)]
    await step("s2", s2_request, s2, ("rebased", "r2" if tail2 else "r3"))
    r2_request = [SYS_MAIN, WHAT, s2] + ([a8, t8] if tail2 else []) + [CONT]
    a9 = _a(9)
    await step("x1", r2_request, a9, ("rebased", "s2"))
    await step("x2", r2_request + [a9, _t(9)], _final("Done."), ("resolved", "x1"))
    return trace


@pytest.mark.asyncio
@pytest.mark.parametrize("tail2", [1, 0], ids=["tail2_one_call", "tail2_none"])
async def test_e2e_stock_two_compactions_every_call_admitted_and_forest_is_the_designed_one(store, tail2):
    sim = _Sim(store)
    await _run_stock_rollout(sim, tail2=tail2)

    assert await _failures(store) == []
    s2_boundary = "r2" if tail2 else "r3"
    assert await _boundaries(store) == {
        "c1": None, "c2": None, "c3": None, "c4": None, "c5": None,
        "s1": "c3",  # rule A: the last HEAD call (c4, c5 are the retained tail and stay in chain0)
        "d1": "s1", "r1": "s1",  # rule B: the summary is the newest output R1 carries
        "r2": None, "u1": None, "u2": None, "r3": None,
        "s2": s2_boundary,  # rule B: newest post-compaction output in the second summary's head
        "x1": "s2", "x2": None,
    }  # fmt: skip
    # the cap counts DISTINCT boundaries: 5 rebased roots, 4 boundaries (d1/r1 share s1)
    assert await count_context_rewrites(store, "r1") == 4

    manifest = await sim.manifest()
    assert select_terminal_call(manifest.records) == TerminalSelection("x2", "selected")

    receipt, snapshots = await sim.receipt()
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result) == [
        ("x2", TERMINAL, 4, "s2", 0),
        ("c5", SEGMENT, 0, None, 1),
        ("s1", SUMMARY_KIND, 1, "c3", 2),
        ("r3", SEGMENT, 2, "s1", 3),
        ("s2", SUMMARY_KIND, 3, s2_boundary, 4),
        ("u2", SUBAGENT, 0, None, 5),
    ]
    assert [row.model_call_ids for row in result.rows] == [
        ["x1", "x2"], ["c1", "c2", "c3", "c4", "c5"], ["s1"], ["r1", "r2", "r3"], ["s2"], ["u1", "u2"],
    ]  # fmt: skip
    # the dead retry is abandoned (same boundary as r1, which was continued), nothing else is skipped
    assert result.skipped == [SkippedChain("d1", SKIP_ABANDONED_ROOT)]
    assert (result.num_roots, result.num_boundary_roots) == (7, 5)
    _assert_rows_match_single_chain(result, receipt, snapshots)
    for row in result.rows:
        expected_mask = [m for call_id in row.model_call_ids for m in sim.snapshots[call_id].token_mask_delta]
        assert row.token_mask == expected_mask and any(row.token_mask)
        assert row.token_ids == sim.cumulative[row.terminal_model_call_id]
    # the summary rows train the summary generation
    assert result.rows[2].token_mask == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert result.rows[4].token_mask == [0.0, 0.0, 0.0, 1.0, 1.0]
    # a witness-declared terminal yields the same forest
    witness_receipt, _ = await sim.receipt(terminal="x2")
    assert _rows_of(verify_and_linearize_all(witness_receipt, snapshots)) == _rows_of(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("tail2", [1, 0], ids=["tail2_one_call", "tail2_none"])
async def test_e2e_identical_summaries_train_the_rows_distinct_summaries_train(store, tail2, tmp_path):
    """S2 byte-identical to S1 (the update summary copied the previous one): R2 rebases onto s2, the newer call that
    wrote the text, instead of failing closed (``rebase_ambiguous``, which poisoned the rollout) or rebasing onto the
    tail call r3 (which would dangle s2 and make the heuristic terminal s2). The rollout then trains exactly the rows
    it trains when S2 has a text of its own: the same calls, segments, boundaries, tokens and masks."""
    sim = _Sim(store)
    await _run_stock_rollout(sim, s2=S1, tail2=tail2)  # every call asserts its outcome; x1 rebases onto s2
    assert await _failures(store) == []
    distinct_store = (
        FileLineageStore(tmp_path / "distinct") if isinstance(store, FileLineageStore) else InMemoryLineageStore()
    )
    distinct = _Sim(distinct_store)
    await _run_stock_rollout(distinct, tail2=tail2)
    assert await _boundaries(store) == await _boundaries(distinct_store)

    manifest = await sim.manifest()
    assert select_terminal_call(manifest.records) == TerminalSelection("x2", "selected")
    receipt, snapshots = await sim.receipt()
    result = verify_and_linearize_all(receipt, snapshots)
    distinct_receipt, distinct_snapshots = await distinct.receipt()
    assert result == verify_and_linearize_all(distinct_receipt, distinct_snapshots)
    assert _rows_of(result)[0] == ("x2", TERMINAL, 4, "s2", 0)
    assert result.skipped == [SkippedChain("d1", SKIP_ABANDONED_ROOT)]
    _assert_rows_match_single_chain(result, receipt, snapshots)


@pytest.mark.asyncio
async def test_e2e_tail_turn_equal_to_a_later_post_compaction_output_fails_closed(store):
    """A5 (tail of compaction 1, by c5) byte-identical to A7 (by r2): the second summary request's newest output
    is ambiguous (c5 or r2), so it fails closed instead of rebasing onto the older A6/r1."""
    dup = _a(5)
    sim = _Sim(store)
    with pytest.raises(_Stop) as stop:
        await _run_stock_rollout(sim, stop_before="s2", a5=dup, a7=dup, tail2=1)
    s2_request = stop.value.request
    resolution = await store.resolve("r1", s2_request, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.reason) == (ParentResolutionStatus.UNRESOLVED, REBASE_AMBIGUOUS_REASON)
    context = await sim.admit("s2", s2_request)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_e2e_identical_retry_of_the_first_post_compaction_call(store):
    """d1 and r1 byte-identical. Both stores collapse the pair (min call id wins as r2's parent): in nt4 Gym the file
    store's ``_resolve_row`` runs the shared matcher, which treats calls with identical cumulative tokens as
    interchangeable (Gerald's base poisoned r2 there). The second summary request still rebases onto r2 (the
    ambiguous d1/r1 pair is OLDER than r2)."""
    sim = _Sim(store)
    await _run_stock_rollout(sim, d1_identical=True)
    assert await _failures(store) == []
    receipt, snapshots = await sim.receipt()
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result)[0] == ("x2", TERMINAL, 4, "s2", 0)
    assert [row.model_call_ids for row in result.rows][3] == ["d1", "r2", "r3"]
    assert result.skipped == [SkippedChain("r1", SKIP_ABANDONED_ROOT)]  # identical cumulative hash


@pytest.mark.asyncio
async def test_e2e_edited_summary_with_a_tail_keeps_the_real_summary_row(store):
    """The SUMMARY edited in R1 with the retained tail: rule B falls through to the tail's last call c5 (not a
    stock shape; the heuristic terminal is s1). With a witness naming the live chain, the real summary call s1
    is a childless root with its own prompt and no shared boundary: published as a subagent row, not dropped."""
    sim = _Sim(store)
    with pytest.raises(_Stop) as stop:
        await _run_stock_rollout(sim, stop_before="d1")
    with_tail = copy.deepcopy(stop.value.request)
    with_tail[2] = {"role": "assistant", "content": "a summary the model never produced"}
    resolution = await store.resolve("r1", with_tail, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "c5")
    await sim.call("e1", with_tail, _a(6))
    manifest = await sim.manifest()
    assert select_terminal_call(manifest.records) == TerminalSelection("s1", "selected")  # documented misfire
    receipt, snapshots = await sim.receipt(terminal="e1")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result) == [
        ("e1", TERMINAL, 1, "c5", 0),
        ("c5", SEGMENT, 0, None, 1),
        ("s1", SUBAGENT, 0, "c3", 2),
    ]
    assert result.skipped == []
    assert result.rows[2].token_mask == [0.0, 0.0, 0.0, 1.0, 1.0]


# --- the log line of a request that continues no recorded call -----------------------------------------------------
# These requests stand in for the shapes of requests that link to no recorded call.

CUT_SUMMARY = {"role": "assistant", "content": "<think>sum</think>## Goal\nfix the"}
RELAUNCH = {"role": "user", "content": "Continue working on the task from where you left off."}
# c1's output at the depth c1 ran at, then a turn nobody recorded: rule B finds no shorter context.
RESTARTED = [USER_1, ASSISTANT_1, USER_WHAT, CUT_SUMMARY, RELAUNCH]
SINK_LOGGER = "nemo_gym.models.token_capture.sink"


def _logged_request(caplog, marker: str) -> tuple[str, dict]:
    [line] = [record.getMessage() for record in caplog.records if marker in record.getMessage()]
    return line, json.loads(line.split("Request: ", 1)[1])


@pytest.mark.asyncio
async def test_unresolved_request_is_poisoned_with_its_reason_and_shape_logged(store, caplog):
    await _seed_compaction(store)
    with caplog.at_level("WARNING", logger=SINK_LOGGER):
        context = await _admit(store, RESTARTED, rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]
    line, shape = _logged_request(caplog, "poisoning the call")
    assert line.startswith(
        "Unresolved parent for model call c3 of rollout r1 (reason=rebase_context_not_longer, 5 request items); "
        "poisoning the call."
    )
    assert shape["items"] == 5
    assert shape["kinds"] == {"user": 3, "assistant": 2}
    assert (shape["model_authored"], shape["last_model_authored_at"]) == (2, 3)
    assert shape["empty_assistant_at"] == []
    assert [item["at"] for item in shape["tail"]] == [0, 1, 2, 3, 4]
    assert shape["tail"][3] == {"at": 3, "kind": "assistant", "chars": 33}
    assert shape["tail"][4]["chars"] == len(RELAUNCH["content"])
    assert "text" not in shape["tail"][4]
    assert shape["ledger"] == {
        "committed": 2,
        "failures": 0,
        "newest_committed": "c2",
        "same_turns": [],
        "newest_carried_output": {"call": "c1", "at": 1},
        "uncommitted_model_authored_at": [3],
    }


@pytest.mark.asyncio
async def test_poison_log_names_calls_with_the_same_turns_and_empty_assistant_turns(store, caplog):
    """Same model-authored turns as c1's continuation (an empty assistant turn adds nothing to them), but the
    user turn before them was edited. Without the rewrite rules the reason is ``no_match``."""
    await _seed_compaction(store)
    empty = {"role": "assistant", "content": ""}
    edited = [{"role": "user", "content": "a different task"}, ASSISTANT_1, empty, USER_3]
    with caplog.at_level("WARNING", logger=SINK_LOGGER):
        await _admit(store, edited)
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]
    line, shape = _logged_request(caplog, "poisoning the call")
    assert "(reason=no_match, 4 request items)" in line
    assert shape["empty_assistant_at"] == [2]
    assert shape["ledger"]["same_turns"] == ["c1"]
    assert shape["ledger"]["uncommitted_model_authored_at"] == [2]


@pytest.mark.asyncio
async def test_a_request_carrying_no_committed_output_logs_no_carried_output(store, caplog):
    await _seed_compaction(store)
    with caplog.at_level("WARNING", logger=SINK_LOGGER):
        context = await _admit(store, [USER_1, CUT_SUMMARY, RELAUNCH], rebase_on_output_match=True)
    assert context.capture_admission is None
    _, shape = _logged_request(caplog, "poisoning the call")
    assert shape["ledger"]["newest_carried_output"] is None
    assert shape["ledger"]["uncommitted_model_authored_at"] == [1]


def test_describe_unlinked_request_never_raises():
    described = describe_unlinked_request([USER_1, "not an item"], None)
    assert described.startswith("<undescribed: ValueError")


# --- rule C: a tool call the harness repaired in place --------------------------------------------------------------
# OpenCode answers a call to a tool it does not have by storing the call as one to its ``invalid`` tool (the original
# name and the error become the arguments; the call id and the turn's text stay) and re-sends the turn that way, so
# the next request can never continue the call token for token. In nt4 Gym the tool-call-turn fallback already reads
# OpenCode's exact placeholder back and resolves such a request as a token continuation (tests at the end of this
# section); rule C keeps covering every other in-place repair (``_a_repaired``) and a repair under pruned tool results. Seen on GPU (job 8072429, rollout c7a747c2..._g4):
# the model's ``read`` call came out with its arguments in the name, and every later call of the rollout was poisoned.

BAD_NAME = "read file=\"f3.py\" |\n  sed -n '1,5p'\n</parameter>"
INVALID_ERROR = f"Model tried to call unavailable tool '{BAD_NAME}'. Available tools: bash, edit, invalid, read."


def _a_bad(i: int) -> dict:
    """A_i as the model wrote it: the parser took the call's arguments into its name."""
    return _a_tool(i, name=BAD_NAME, arguments="{}")


def _a_placeholder(i: int) -> dict:
    """The same turn as OpenCode 1.x stores and re-sends it: same text and call id, its ``invalid`` tool with exactly
    ``{"tool", "error"}`` as arguments. The nt4 tool-call-turn fallback (``echoed_tool_call_turn_fingerprints``) reads
    this placeholder back as the served call, so the request resolves as an ordinary token continuation."""
    return _a_tool(i, name="invalid", arguments=json.dumps({"tool": BAD_NAME, "error": INVALID_ERROR}))


def _a_repaired(i: int) -> dict:
    """A repair the tool-call-turn fallback does not read back: same text and call id, another tool name and
    arguments of another shape (here the placeholder with an extra key). Only rule C rebases past it."""
    return _a_tool(i, name="invalid", arguments=json.dumps({"tool": BAD_NAME, "error": INVALID_ERROR, "input": "{}"}))


def _t_invalid(i: int) -> dict:
    return {
        "role": "tool",
        "tool_call_id": f"call_{i}",
        "content": f"The arguments provided to the tool are invalid: {INVALID_ERROR}",
    }


# c3's request carries A1, A2; the request after the repair carries A3 as OpenCode re-sends it.
REPAIRED = _chain0_request(3) + [_a_repaired(3), _t_invalid(3)]


async def _seed_bad_call(ledger: _Ledger) -> None:
    """c1, c2 as usual; c3 is the call whose tool call OpenCode repairs."""
    await _seed_chain0(ledger, 2)
    await ledger.commit("c3", _chain0_request(3), _a_bad(3), parent="c2")


def test_tool_call_rewrite_key_keeps_the_text_and_call_ids_only():
    assert tool_call_rewrite_key([_a_bad(3)]) == tool_call_rewrite_key([_a_repaired(3)])
    assert assistant_fingerprint([_a_bad(3)]) != assistant_fingerprint([_a_repaired(3)])
    # The turn's text and the call id still count.
    edited = {**_a_repaired(3), "content": "<think>r3</think>never said"}
    assert tool_call_rewrite_key([edited]) != tool_call_rewrite_key([_a_bad(3)])
    other_id = {**_a_repaired(3), "tool_calls": [{**_a_repaired(3)["tool_calls"][0], "id": "call_9"}]}
    assert tool_call_rewrite_key([other_id]) != tool_call_rewrite_key([_a_bad(3)])
    # Tool results and user items do not; a second model-authored turn does.
    assert tool_call_rewrite_key([_a_bad(3), _t_invalid(3), USER_3]) == tool_call_rewrite_key([_a_bad(3)])
    assert tool_call_rewrite_key([_a_bad(3), _t_invalid(3), _a(4)]) != tool_call_rewrite_key([_a_bad(3)])
    # No tool call, no key.
    assert tool_call_rewrite_key([ASSISTANT_1]) == "" and tool_call_rewrite_key([USER_1]) == ""
    # Dialect-neutral like assistant_fingerprint: a Chat turn keys like its Responses message and function_call.
    text = [{"type": "output_text", "text": "<think>r3</think>step 3"}]
    responses = [
        {"type": "message", "role": "assistant", "content": text},
        {"type": "function_call", "call_id": "call_3", "name": "invalid", "arguments": "{}"},
    ]
    assert tool_call_rewrite_key(responses) == tool_call_rewrite_key([_a_bad(3)])


def test_select_tool_call_rewrite_boundary_needs_exactly_one_repaired_call():
    request = _chain0_request(3)

    def candidate(call_id: str, output: dict, *, rewrite_key: str | None = None) -> tuple:
        return (
            call_id,
            len(request),
            conversation_digest(request),
            conversation_digest_without_tool_results(request),
            assistant_fingerprint([output]),
            tool_call_rewrite_key([output]) if rewrite_key is None else rewrite_key,
        )

    repaired = request + [_a_repaired(3), _t_invalid(3)]
    assert select_tool_call_rewrite_boundary(repaired, [candidate("c3", _a_bad(3))]) == "c3"
    # Two calls with the same output (ids included) cannot be told apart.
    twins = [candidate("c3", _a_bad(3)), candidate("c3b", _a_bad(3))]
    assert select_tool_call_rewrite_boundary(repaired, twins) is None
    # An unchanged output is a continuation (or rule A), not a repair.
    assert select_tool_call_rewrite_boundary(request + [_a_bad(3), _t(3)], [candidate("c3", _a_bad(3))]) is None
    # A row without the key (no tool call, or written before the column existed) never matches.
    assert select_tool_call_rewrite_boundary(repaired, [candidate("c3", _a_bad(3), rewrite_key="")]) is None
    # The request must hold the output after the recorded context.
    assert select_tool_call_rewrite_boundary(request, [candidate("c3", _a_bad(3))]) is None


@pytest.mark.asyncio
async def test_repaired_tool_call_rebases_onto_the_call_that_made_it(store):
    await _seed_bad_call(_Ledger(store))
    # Flag off: the request continues no verified context, as before.
    default = await store.resolve("r1", REPAIRED, identity=CallIdentity())
    assert (default.status, default.reason) == (ParentResolutionStatus.UNRESOLVED, "no_match")
    # Rules A and B name nothing (A3 changed; the newest carried output A2 sits at the depth c2 ran at); rule C does.
    resolution = await store.resolve("r1", REPAIRED, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED and resolution.match is None
    assert (resolution.boundary_parent_call_id, resolution.reason) == ("c3", TOOL_CALL_REWRITE_REASON)
    context = await _admit(store, REPAIRED, model_call_id="c4", rebase_on_output_match=True)
    admission = context.capture_admission
    assert admission is not None and admission.mode == "text" and admission.parent_call_id is None
    assert admission.boundary_parent_call_id == "c3"
    assert context.compaction_cap_exceeded is False
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_the_call_after_a_repaired_tool_call_continues_its_new_root(store):
    ledger = _Ledger(store)
    await _seed_bad_call(ledger)
    await ledger.commit("c4", REPAIRED, _a(4), boundary="c3")
    resolution = await store.resolve(
        "r1", REPAIRED + [_a(4), _t(4)], identity=CallIdentity(), rebase_on_output_match=True
    )
    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert resolution.match is not None and resolution.match.model_call_id == "c4"


@pytest.mark.asyncio
async def test_prune_cleared_tool_results_do_not_hide_a_tool_call_repair(store):
    await _seed_bad_call(_Ledger(store))
    pruned = [SYS_MAIN, TASK, _a(1), _t_pruned(1), _a(2), _t(2), _a_repaired(3), _t_invalid(3)]
    resolution = await store.resolve("r1", pruned, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert (resolution.boundary_parent_call_id, resolution.reason) == ("c3", TOOL_CALL_REWRITE_REASON)


EDITED_REPAIR = {**_a_repaired(3), "content": "<think>r3</think>never said"}
OTHER_CALL_REPAIR = {**_a_repaired(3), "tool_calls": [{**_a_repaired(3)["tool_calls"][0], "id": "call_9"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tail",
    [
        # The turn's text changed: an edit, whatever happened to the call.
        [EDITED_REPAIR, _t_invalid(3)],
        # Another call id: not the call c3 made.
        [OTHER_CALL_REPAIR, {**_t_invalid(3), "tool_call_id": "call_9"}],
        # A later request: c4 (the first call after the repair) was never committed, so nothing continues it.
        [_a_repaired(3), _t_invalid(3), _a(4), _t(4)],
    ],
    ids=["edited_text", "other_call_id", "later_request"],
)
async def test_requests_that_do_not_follow_a_repair_of_the_call_stay_unresolved(store, tail):
    await _seed_bad_call(_Ledger(store))
    resolution = await store.resolve(
        "r1", _chain0_request(3) + tail, identity=CallIdentity(), rebase_on_output_match=True
    )
    assert (resolution.status, resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )
    context = await _admit(store, _chain0_request(3) + tail, model_call_id="c4", rebase_on_output_match=True)
    assert context.capture_admission is None
    assert await _failures(store) == [UNRESOLVED_PARENT_REASON]


@pytest.mark.asyncio
async def test_a_repaired_turn_on_an_edited_context_stays_unresolved(store):
    await _seed_bad_call(_Ledger(store))
    edited = [SYS_MAIN, {"role": "user", "content": "fix a different bug"}] + REPAIRED[2:]
    resolution = await store.resolve("r1", edited, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )


@pytest.mark.asyncio
async def test_rows_without_the_rewrite_key_never_rebase_a_repair(store, tmp_path):
    """Rows written before the column existed cannot satisfy rule C (fail closed, as before)."""
    await _seed_bad_call(_Ledger(store))
    if isinstance(store, FileLineageStore):
        path = tmp_path / "r1.lineage.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(row.pop("output_rewrite_key") for row in rows)
        path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))
        store = FileLineageStore(tmp_path)  # fresh handle, no cached rows
    else:
        for node in store.index.for_rollout("r1").by_call_id.values():
            node.output_rewrite_key = ""
    resolution = await store.resolve("r1", REPAIRED, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.reason) == (
        ParentResolutionStatus.UNRESOLVED,
        REBASE_CONTEXT_NOT_LONGER_REASON,
    )


def test_token_entry_path_keys_tool_call_repairs():
    """The incremental index built from TokenEntry rows keys each output for rule C."""

    def entry_for(call_id: str, request: list[dict], response: dict) -> TokenEntry:
        entry = TokenEntry(
            capture_key="r1",
            model_call_id=call_id,
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4],
            generation_log_probs=[0.0],
            output_items=[{"type": "message", **response}],
        )
        stamp_continuation(entry, request)
        return stamp_lineage(entry, None, parent_resolution=ParentResolutionStatus.ROOT)

    lineage = RolloutLineage()
    for call_id, request, response in [
        ("c1", _chain0_request(1), _a(1)),
        ("c2", _chain0_request(2), _a(2)),
        ("c3", _chain0_request(3), _a_bad(3)),
    ]:
        lineage.add_entry(entry_for(call_id, request, response), store_tokens=False)
    assert lineage.by_call_id["c3"].output_rewrite_key == tool_call_rewrite_key([_a_bad(3)])
    status, node, reason = lineage.resolve_node(REPAIRED, rebase_on_output_match=True)
    assert (status, node.call_id, reason) == (ParentResolutionStatus.REBASED, "c3", TOOL_CALL_REWRITE_REASON)
    # Off by default, like rules A and B.
    status, node, reason = lineage.resolve_node(REPAIRED)
    assert (status, node, reason) == (ParentResolutionStatus.UNRESOLVED, None, "no_match")


@pytest.mark.asyncio
async def test_restored_attempt_rebases_a_repaired_tool_call_with_rule_c(tmp_path):
    store = FileLineageStore(tmp_path)
    await _seed_bad_call(_Ledger(store))
    restored_key = _restore_next_attempt(store)
    rows = {row["model_call_id"]: row for row in store.export_rows(restored_key)}
    assert rows["c3"]["output_rewrite_key"] == tool_call_rewrite_key([_a_bad(3)])
    resolution = await store.resolve(restored_key, REPAIRED, identity=CallIdentity(), rebase_on_output_match=True)
    assert (resolution.status, resolution.boundary_parent_call_id) == (ParentResolutionStatus.REBASED, "c3")


@pytest.mark.asyncio
async def test_a_tool_call_repair_is_admitted_with_a_warning_and_a_compaction_without(store, caplog):
    await _seed_bad_call(_Ledger(store))
    with caplog.at_level("WARNING", logger=SINK_LOGGER):
        await _admit(store, REPAIRED, model_call_id="c4", rebase_on_output_match=True)
    [line] = [record.getMessage() for record in caplog.records if "Tool-call rewrite" in record.getMessage()]
    assert line.startswith("Tool-call rewrite for rollout r1: model call c4 continues call c3,")
    caplog.clear()
    compaction = InMemoryLineageStore()
    await _seed_compaction(compaction)
    with caplog.at_level("WARNING", logger=SINK_LOGGER):
        context = await _admit(compaction, POST_COMPACTION, rebase_on_output_match=True)
    assert context.capture_admission is not None and context.capture_admission.boundary_parent_call_id == "c2"
    assert not [record for record in caplog.records if "Tool-call rewrite" in record.getMessage()]


@pytest.mark.asyncio
async def test_e2e_a_repaired_tool_call_splits_the_rollout_at_the_call_that_made_it(store):
    """Before rule C the request after the repair poisoned c4 and every later call; now the rollout trains as two
    segments: the chain up to the call the model made (its tokens exactly as generated) and the new root."""
    sim = _Sim(store)
    for i, response in ((1, _a(1)), (2, _a(2)), (3, _a_bad(3))):
        context = await sim.call(f"c{i}", _chain0_request(i), response)
        assert _outcome(context) == (("root", None) if i == 1 else ("resolved", f"c{i - 1}"))
    context = await sim.call("c4", REPAIRED, _a(4))
    assert _outcome(context) == ("rebased", "c3")
    context = await sim.call("c5", REPAIRED + [_a(4), _t(4)], _final("Done."))
    assert _outcome(context) == ("resolved", "c4")
    assert await _failures(store) == []
    assert await _boundaries(store) == {"c1": None, "c2": None, "c3": None, "c4": "c3", "c5": None}

    manifest = await sim.manifest()
    assert select_terminal_call(manifest.records) == TerminalSelection("c5", "selected")
    receipt, snapshots = await sim.receipt()
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result) == [("c5", TERMINAL, 1, "c3", 0), ("c3", SEGMENT, 0, None, 1)]
    assert [row.model_call_ids for row in result.rows] == [["c4", "c5"], ["c1", "c2", "c3"]]
    assert result.skipped == [] and (result.num_roots, result.num_boundary_roots) == (2, 1)
    _assert_rows_match_single_chain(result, receipt, snapshots)
    for row in result.rows:
        assert row.token_ids == sim.cumulative[row.terminal_model_call_id]


# --- nt4 Gym: the upstream tool-call-turn fallback reads OpenCode's placeholder before rule C ------------------------

PLACEHOLDER_REPAIRED = _chain0_request(3) + [_a_placeholder(3), _t_invalid(3)]


@pytest.mark.asyncio
@pytest.mark.parametrize("rebase", [False, True], ids=["rebase_off", "rebase_on"])
async def test_opencode_placeholder_repair_resolves_as_a_token_continuation(store, rebase):
    """The fallback continues the call token for token, which beats starting a new root at it (rule C)."""
    await _seed_bad_call(_Ledger(store))
    resolution = await store.resolve(
        "r1", PLACEHOLDER_REPAIRED, identity=CallIdentity(), rebase_on_output_match=rebase
    )
    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert (resolution.match.model_call_id, resolution.reason) == ("c3", "tool_call_turn")
    assert resolution.boundary_parent_call_id is None
    context = await _admit(store, PLACEHOLDER_REPAIRED, model_call_id="c4", rebase_on_output_match=rebase)
    admission = context.capture_admission
    assert admission is not None and admission.mode == "token_in" and admission.parent_call_id == "c3"
    assert admission.boundary_parent_call_id is None
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_opencode_placeholder_under_pruned_tool_results_still_needs_rule_c(store):
    """The fallback verifies the exact context; with pruned tool results only rule C's relaxed digest links it."""
    await _seed_bad_call(_Ledger(store))
    pruned = [SYS_MAIN, TASK, _a(1), _t_pruned(1), _a(2), _t(2), _a_placeholder(3), _t_invalid(3)]
    default = await store.resolve("r1", pruned, identity=CallIdentity())
    assert (default.status, default.reason) == (ParentResolutionStatus.UNRESOLVED, "no_match")
    resolution = await store.resolve("r1", pruned, identity=CallIdentity(), rebase_on_output_match=True)
    assert resolution.status == ParentResolutionStatus.REBASED
    assert (resolution.boundary_parent_call_id, resolution.reason) == ("c3", TOOL_CALL_REWRITE_REASON)


@pytest.mark.asyncio
async def test_e2e_opencode_placeholder_repair_keeps_the_rollout_one_chain(store):
    sim = _Sim(store)
    for i, response in ((1, _a(1)), (2, _a(2)), (3, _a_bad(3))):
        await sim.call(f"c{i}", _chain0_request(i), response)
    context = await sim.call("c4", PLACEHOLDER_REPAIRED, _a(4))
    assert _outcome(context) == ("resolved", "c3")
    context = await sim.call("c5", PLACEHOLDER_REPAIRED + [_a(4), _t(4)], _final("Done."))
    assert _outcome(context) == ("resolved", "c4")
    assert await _failures(store) == []
    assert set((await _boundaries(store)).values()) == {None}
    receipt, snapshots = await sim.receipt()
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result) == [("c5", TERMINAL, 0, None, 0)]
    assert result.rows[0].model_call_ids == ["c1", "c2", "c3", "c4", "c5"]
    assert (result.num_roots, result.num_boundary_roots) == (1, 0)


# --- nt4 Gym: plain continuation is unchanged with the knobs on ---------------------------------------------------


@pytest.mark.asyncio
async def test_plain_continuation_with_rebase_on_is_byte_identical_to_rebase_off(tmp_path):
    """No rewrite: the knobs change neither the admission, the wire form, the ledger rows' custody columns, nor the
    manifest. The only additions are the two lineage-only columns every new row carries."""
    rows_by_mode = {}
    for rebase in (False, True):
        store = FileLineageStore(tmp_path / str(rebase))
        sim = _Sim(store, rebase=rebase, cap=4 if rebase else None)
        outcomes = []
        for i in (1, 2, 3):
            context = await sim.call(f"c{i}", _chain0_request(i), _a(i))
            outcomes.append(_outcome(context))
            admission = context.capture_admission
            assert "boundary_parent_call_id" not in admission.model_dump(mode="json")
            assert context.compaction_cap_exceeded is False
        assert outcomes == [("root", None), ("resolved", "c1"), ("resolved", "c2")]
        manifest = await store.manifest("r1")
        assert all("boundary_parent_call_id" not in record for record in manifest["records"])
        rows = store.export_rows("r1")
        assert all("boundary_parent_call_id" not in row for row in rows)
        assert all(row["context_digest_relaxed"] for row in rows)
        rows_by_mode[rebase] = (manifest, rows)
        receipt, snapshots = await sim.receipt()
        result = verify_and_linearize_all(receipt, snapshots)
        assert _rows_of(result) == [("c3", TERMINAL, 0, None, 0)]
        assert result.rows[0] == verify_and_linearize(receipt, snapshots)
    assert rows_by_mode[False] == rows_by_mode[True]


def test_call_record_wire_form_omits_an_unset_boundary_and_round_trips_a_set_one():
    plain = _c1()
    assert "boundary_parent_call_id" not in plain.model_dump(mode="json")
    assert "boundary_parent_call_id" not in json.loads(plain.model_dump_json())
    rebased = _c3()
    dumped = rebased.model_dump(mode="json")
    assert dumped["boundary_parent_call_id"] == "c2"
    assert CallRecord.model_validate(dumped) == rebased
    # Identity omission (OmitsAbsentIdentity) still applies next to the boundary omission.
    assert "agent_instance" not in dumped and "agent_kind" not in dumped
    with pytest.raises(ValidationError, match="parentless"):
        CallRecord.model_validate({**_c2().model_dump(mode="json"), "boundary_parent_call_id": "c1"})
    with pytest.raises(ValidationError, match="cannot name the row itself"):
        CallRecord.model_validate({**dumped, "boundary_parent_call_id": "c3"})


def test_capture_admission_boundary_is_text_only_and_omitted_when_unset():
    text = CaptureAdmission(capture_key="r1", model_call_id="c3", mode="text")
    assert "boundary_parent_call_id" not in text.model_dump(mode="json")
    rebased = CaptureAdmission(capture_key="r1", model_call_id="c3", mode="text", boundary_parent_call_id="c2")
    assert rebased.model_dump(mode="json")["boundary_parent_call_id"] == "c2"
    assert CaptureAdmission.model_validate(rebased.model_dump(mode="json")) == rebased
    with pytest.raises(ValidationError, match="only valid on a text"):
        CaptureAdmission(
            capture_key="r1",
            model_call_id="c3",
            mode="token_in",
            parent_call_id="c2",
            prev_len=3,
            staging_chain=["r1/c2"],
            parent_chain_hash="a" * 64,
            boundary_parent_call_id="c2",
        )
    with pytest.raises(ValidationError, match="cannot name the admitted call itself"):
        CaptureAdmission(capture_key="r1", model_call_id="c3", mode="text", boundary_parent_call_id="c3")


@pytest.mark.asyncio
async def test_a_replayed_commit_of_a_row_written_before_the_rewrite_columns_is_a_no_op(tmp_path):
    """A row an older Gym wrote has no ``context_digest_relaxed`` / ``output_rewrite_key``; replaying its commit must
    not raise a conflict, and a row with a different custody column still must."""
    store = FileLineageStore(tmp_path)
    commit = _commit(_c1(), [USER_1], [ASSISTANT_1], staging_chain=("r1/c1",))
    await store.record(commit)
    path = tmp_path / "r1.lineage.jsonl"
    [row] = [json.loads(line) for line in path.read_text().splitlines()]
    for column in ("context_digest_relaxed", "output_rewrite_key", "tool_call_turn_fingerprint"):
        row.pop(column)
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    replay = FileLineageStore(tmp_path)
    await replay.record(commit)
    assert len(replay.export_rows("r1")) == 1
    conflicting = _commit(
        _c1().model_copy(update={"weight_version": 99}), [USER_1], [ASSISTANT_1], staging_chain=("r1/c1",)
    )
    with pytest.raises(ValueError, match="conflicting lineage record"):
        await replay.record(conflicting)


# --- nt4 Gym: unresolved as root versus poisoning -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("unresolved_as_root", [False, True])
async def test_an_edited_history_is_poisoned_unless_unresolved_as_root(store, unresolved_as_root, caplog):
    await _seed_compaction(store)
    edited = [USER_1, EDITED_SUMMARY, USER_3]
    with caplog.at_level("INFO", logger=SINK_LOGGER):
        context = await _admit(
            store, edited, rebase_on_output_match=True, unresolved_as_root=unresolved_as_root, model_call_id="c9"
        )
    if unresolved_as_root:
        admission = context.capture_admission
        assert admission is not None and admission.mode == "text"
        assert admission.parent_call_id is None and admission.boundary_parent_call_id is None
        assert await _failures(store) == []
        assert any("admitting a plain text root" in record.getMessage() for record in caplog.records)
    else:
        assert context.capture_admission is None
        assert await _failures(store) == [UNRESOLVED_PARENT_REASON]
        assert any("poisoning the call" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_unresolved_as_root_never_bypasses_the_cap(store):
    """The cap only refuses rebased roots; an unresolved-as-root admission names no boundary and is not counted."""
    await _seed_compaction(store)
    context = await _admit(
        store,
        [USER_1, EDITED_SUMMARY, USER_3],
        rebase_on_output_match=True,
        unresolved_as_root=True,
        max_context_rewrites_per_rollout=1,
        model_call_id="c9",
    )
    assert context.capture_admission is not None and context.compaction_cap_exceeded is False
    assert await count_context_rewrites(store, "r1") == 0


# --- nt4 Gym: deterministic forest linearization -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forest_linearization_is_deterministic_and_independent_of_the_entry_point(store):
    sim = _Sim(store)
    await _run_stock_rollout(sim, tail2=1)
    receipt, snapshots = await sim.receipt()
    first = verify_and_linearize_all(receipt, snapshots)
    again = verify_and_linearize_all(receipt.model_copy(deep=True), [s.model_copy(deep=True) for s in snapshots])
    assert first == again
    assert [row.chain_index for row in first.rows] == list(range(len(first.rows)))
    # Row 0 is always the receipt's terminal chain, exactly as the single-chain entry point builds it.
    assert dataclasses.replace(first.terminal, segment_index=0) == verify_and_linearize(receipt, snapshots)
    # Every published row is its own chain: no call trains twice.
    trained = [call_id for row in first.rows for call_id in row.model_call_ids]
    assert len(trained) == len(set(trained))


@pytest.mark.asyncio
async def test_a_subagent_chain_is_published_beside_the_terminal_chain(store):
    """A subagent session (its own root, no boundary) becomes a ``subagent`` row; the parent session trains as one
    terminal chain."""
    sim = _Sim(store)
    await sim.call("c1", _chain0_request(1), _a(1))
    await sim.call("b1", [SYS_SUB, TASK_SUB], B1)
    await sim.call("b2", [SYS_SUB, TASK_SUB, B1, TB1], B2)
    await sim.call("c2", _chain0_request(2), _final("Done."))
    receipt, snapshots = await sim.receipt(terminal="c2")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows_of(result) == [("c2", TERMINAL, 0, None, 0), ("b2", SUBAGENT, 0, None, 1)]
    assert [row.model_call_ids for row in result.rows] == [["c1", "c2"], ["b1", "b2"]]
    assert result.skipped == [] and (result.num_roots, result.num_boundary_roots) == (2, 0)
    _assert_rows_match_single_chain(result, receipt, snapshots)


# --- nt4 Gym: the middleware threads the knobs onto every capture context -------------------------------------------


@pytest.mark.parametrize(
    ("knobs", "expected"),
    [
        ({}, (False, False, None)),
        (
            {"rebase_on_output_match": True, "unresolved_as_root": True, "max_context_rewrites_per_rollout": 6},
            (True, True, 6),
        ),
    ],
    ids=["defaults", "all_on"],
)
def test_capture_middleware_threads_the_rewrite_knobs_onto_the_capture_context(knobs, expected):
    import asyncio

    from nemo_gym.models.model_call_capture import _CaptureMiddleware
    from nemo_gym.models.token_capture.sink import current_capture_context

    seen: list[CaptureContext | None] = []

    async def app(_scope, receive, send):
        await receive()
        seen.append(current_capture_context())
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b'{"output":[]}', "more_body": False})

    async def receive():
        return {"type": "http.request", "body": b'{"input":"hi"}', "more_body": False}

    async def send(_message):
        pass

    path = "/ng-rollout/r1/training-token-capture/v1/responses"
    asyncio.run(
        _CaptureMiddleware(app, store=None, model_server_name="srv", token_capture_enabled=True, **knobs)(
            {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "headers": []},
            receive,
            send,
        )
    )
    [context] = seen
    assert context is not None and context.capture_key == "r1"
    assert (
        context.rebase_on_output_match,
        context.unresolved_as_root,
        context.max_context_rewrites_per_rollout,
    ) == expected
    assert context.compaction_cap_exceeded is False


# Shapes from the Claude Code 2.1.318 CLI probe. The header and tail are
# harness text, only the normalized middle can name the model's answer.
_CC_HEADER = (
    "This session is being continued from a previous conversation that ran out of context. "
    "The summary below covers the earlier portion of the conversation.\n\n"
    "<system-reminder>\n<tools-used-before-summary>Bash</tools-used-before-summary>\n</system-reminder>\n"
)
_CC_PROMPT = {"role": "user", "content": "Your task is to create a detailed summary of this conversation."}
_CC_OUTPUT = {
    "role": "assistant",
    "content": "<analysis>fixture</analysis>\n<summary>\ufeff  Keep 17. $$ $& $' $`\n\n\nContinue.  \ufeff</summary>",
}
_CC_CARRY = {"role": "user", "content": _CC_HEADER + "Summary:\nKeep 17. $$ $& $' $`\n\nContinue."}


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [True, False])
async def test_claude_summary_and_retained_action_receive_loss_exactly_once(store, tail):
    sim = _Sim(store)
    await sim.call("head", [USER_1], ASSISTANT_1)
    if tail:
        await sim.call("tool", [USER_1, ASSISTANT_1, USER_3], ASSISTANT_TAIL)
    await sim.call("summary", [USER_1, ASSISTANT_1, _CC_PROMPT], _CC_OUTPUT)
    post = [_CC_CARRY] + ([ASSISTANT_TAIL, TOOL_TAIL] if tail else [])
    admitted = await sim.call("next", post, ASSISTANT_3)
    assert _outcome(admitted) == ("rebased", "summary")
    await sim.call("end", post + [ASSISTANT_3, USER_3], _final("done"))
    receipt, snapshots = await sim.receipt()
    rows = verify_and_linearize_all(receipt, snapshots).rows
    assert [row.model_call_ids for row in rows] == [["next", "end"], ["head", "summary"]] + (
        [["head", "tool"]] if tail else []
    )
    assert rows[1].summary_call_id == "summary"
    for row in rows:
        assert row.token_ids == sim.cumulative[row.terminal_model_call_id]
    owned = [t for row in rows for t, m in zip(row.token_ids, row.token_mask) if m]
    expected = [t for snap in snapshots for t, m in zip(snap.token_ids_delta, snap.token_mask_delta) if m]
    assert sorted(owned) == sorted(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["edited", "suffix", "missing", "duplicate", "stale", "swapped_tail", "foreign"])
async def test_claude_bad_summary_never_falls_back_to_retained_action(store, damage):
    sim = _Sim(store)
    await sim.call("head", [USER_1], ASSISTANT_1)
    await sim.call("tool", [USER_1, ASSISTANT_1, USER_3], ASSISTANT_TAIL)
    if damage != "foreign":
        await sim.call("summary", [USER_1, ASSISTANT_1, _CC_PROMPT], _CC_OUTPUT)
    if damage in {"duplicate", "stale"}:
        other = _CC_OUTPUT if damage == "duplicate" else _final("something else")
        await sim.call("retry", [USER_1, ASSISTANT_1, _CC_PROMPT], other)
    carrier = dict(_CC_CARRY)
    if damage == "edited":
        carrier["content"] = carrier["content"].replace("17", "18")
    elif damage == "suffix":
        carrier["content"] += "one more thing"
    elif damage == "missing":
        carrier = USER_1
    result = await sim.admit("next", [carrier, ASSISTANT_1 if damage == "swapped_tail" else ASSISTANT_TAIL, TOOL_TAIL])
    assert result.capture_admission is None
    assert result.parent_resolution.reason.startswith("summary_")
    assert await _failures(store)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "tools", "wrong_arg", "partial", "edited_text"])
async def test_claude_converted_multipart_messages_match_whole_retained_turn(store, mode):
    from nemo_gym.models.anthropic_converter import AnthropicConverter
    from nemo_gym.models.base_responses_api_model import _request_messages
    from nemo_gym.models.token_capture.records import response_to_output_items

    def converted(messages):
        return _request_messages(
            AnthropicConverter().anthropic_request_to_responses(
                {"model": "test", "max_tokens": 512, "messages": messages}
            )
        )

    def text_block(text):
        return {"type": "text", "text": text}

    def multipart(message):
        return {"role": "user", "content": [text_block(message["content"]), text_block("Reminder.")]}

    retained = {
        "role": "assistant",
        "content": [
            text_block("two calls"),
            *[{"type": "tool_use", "id": i, "name": "Bash", "input": {"command": "pwd"}} for i in ("a", "b")],
        ],
    }
    results = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": i, "content": "/tmp"} for i in ("a", "b")],
    }
    sim = _Sim(store)
    await sim.call("head", converted([USER_1]), ASSISTANT_1)
    served = response_to_output_items({"type": "message", **copy.deepcopy(retained)})
    await sim.call("tail", converted([USER_1, ASSISTANT_1, USER_3]), served)
    output = {"role": "assistant", "content": [{"type": "output_text", "text": _CC_OUTPUT["content"]}]}
    await sim.call("summary", converted([USER_1, ASSISTANT_1, multipart(_CC_PROMPT)]), output)
    if mode == "edited_text":
        retained["content"][0]["text"] = "edited"
    elif mode != "complete":
        retained["content"].pop(0)
        if mode == "wrong_arg":
            retained["content"][0]["input"] = {"command": "ls"}
        elif mode == "partial":
            retained["content"].pop()
    post = converted([multipart(_CC_CARRY), retained, results])
    if mode not in {"complete", "tools"}:
        assert _outcome(await sim.admit("terminal", post)) == ("unresolved", "summary_unverified_tail")
        return
    await sim.call("terminal", post, ASSISTANT_3)
    receipt, snapshots = await sim.receipt()
    rows = verify_and_linearize_all(receipt, snapshots).rows
    assert [row.terminal_model_call_id for row in rows] == ["terminal", "summary", "tail"]
    assert rows[2].loss_excluded_call_ids == ("head",)


@pytest.mark.asyncio
async def test_claude_two_sequential_summaries_keep_their_own_contexts(store):
    sim = _Sim(store)
    await sim.call("h", [USER_1], ASSISTANT_1)
    await sim.call("t1", [USER_1, ASSISTANT_1, USER_3], ASSISTANT_TAIL)
    await sim.call("s1", [USER_1, ASSISTANT_1, _CC_PROMPT], _CC_OUTPUT)
    post = [_CC_CARRY, ASSISTANT_TAIL, TOOL_TAIL]
    await sim.call("mid", post, ASSISTANT_3)
    await sim.call("t2", post + [ASSISTANT_3, USER_3], _a(2))
    await sim.call("s2", post + [ASSISTANT_3, _CC_PROMPT], _final("<summary>Progress.</summary>"))
    post2 = [{"role": "user", "content": _CC_HEADER + "Summary:\nProgress."}, _a(2), _t(2)]
    await sim.call("end", post2, _final("done"))
    receipt, snapshots = await sim.receipt()
    rows = verify_and_linearize_all(receipt, snapshots).rows
    assert [row.model_call_ids for row in rows] == [["end"], ["h", "s1"], ["h", "t1"], ["mid", "s2"], ["mid", "t2"]]
    assert [row.summary_call_id for row in rows] == [None, "s1", None, "s2", None]
    assert [row.token_ids for row in rows] == [sim.cumulative[row.terminal_model_call_id] for row in rows]
    assert sum(sum(r.token_mask) for r in rows) == 14


@pytest.mark.asyncio
async def test_claude_restored_fork_requires_exact_carrier(tmp_path):
    store = FileLineageStore(tmp_path)
    sim = _Sim(store)
    await sim.call("head", [USER_1], ASSISTANT_1)
    await sim.call("tool", [USER_1, ASSISTANT_1, USER_3], ASSISTANT_TAIL)
    await sim.call("summary", [USER_1, ASSISTANT_1, _CC_PROMPT], _CC_OUTPUT)
    restored = _restore_next_attempt(store)
    for carrier, valid in ((_CC_CARRY, True), ({"role": "user", "content": _CC_HEADER + "wrong"}, False)):
        resolution = await store.resolve(
            restored, [carrier, ASSISTANT_TAIL, TOOL_TAIL], identity=CallIdentity(), rebase_on_output_match=True
        )
        if valid:
            assert resolution.boundary_parent_call_id == "summary"
            assert resolution.retained_tail_call_id == "tool"
        else:
            assert resolution.reason == "summary_mismatch"


# --- mini-SWE compaction (rule D) ----------------------------------------------


def _mini_swe_compaction(summary: str) -> dict:
    return {
        "role": "user",
        "content": "[Context compaction] Your earlier work on this task was replaced by the summary below to free up "
        "context space. Continue working on the task from where you left off.\n\n"
        f"<summary>\n{summary.strip()}\n</summary>",
    }


MINI_SYSTEM = {"role": "system", "content": "You are a helpful assistant that can interact with a computer."}
MINI_TASK = {"role": "user", "content": "Please solve this issue: fix the parser"}
MINI_PROMPT = {
    "role": "user",
    "content": "Your context window is almost full, so the conversation so far will be replaced by a summary that you write now.\n"
    "Respond with the summary only. Do not call any tools.",
}
MINI_FEEDBACK = {"role": "user", "content": "Tool call error"}


def _said(text: str) -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [("S one", "S two"), ("\n\nSame.\n", "\n\nSame.\n")], ids=["distinct", "repeated"])
async def test_mini_swe_compactions_link_every_segment_and_train_each_call_once(store, texts):
    """Two compactions, each with a rejected response just before it and just after it."""
    head = [MINI_SYSTEM, MINI_TASK]
    sim = _Sim(store)
    request, boundary = head, None
    for number, summary in enumerate(texts):
        prefix = f"p{number}"
        first = await sim.call(f"{prefix}a", request, _a(number * 10))
        assert first.capture_admission.boundary_parent_call_id == boundary
        request = request + [_a(number * 10), _t(number * 10)]
        # Rejected for its format: mini-SWE drops the answer and sends feedback, so this call stays childless.
        await sim.call(f"{prefix}x", request, _said("no tool call"))
        request = request + [MINI_FEEDBACK]
        await sim.call(f"{prefix}b", request, _a(number * 10 + 1))
        request = request + [_a(number * 10 + 1), _t(number * 10 + 1)]
        await sim.call(f"{prefix}s", request + [MINI_PROMPT], _said(summary))
        request, boundary = [*head, _mini_swe_compaction(summary)], f"{prefix}s"
    # The first call after the last compaction is rejected too, and its retry starts from the same summary.
    await sim.call("dead", request, _said("no tool call"))
    await sim.call("z1", request + [MINI_FEEDBACK], _a(30))
    await sim.call("z2", request + [MINI_FEEDBACK, _a(30), _t(30)], _a(31))

    assert await _failures(store) == []
    assert (await _boundaries(store))["z1"] == "p1s"
    receipt, snapshots = await sim.receipt()
    # Without a witness, parent links alone find the last segment, not the first.
    assert receipt.terminal_model_call_id == "z2"
    result = verify_and_linearize_all(receipt, snapshots)
    assert [(row.chain_kind, row.model_call_ids) for row in result.rows] == [
        (TERMINAL, ["z1", "z2"]),
        (SEGMENT, ["p0a", "p0b", "p0s"]),
        (SEGMENT, ["p1a", "p1b", "p1s"]),
    ]
    assert result.skipped == [SkippedChain("dead", SKIP_ABANDONED_ROOT)]


@pytest.mark.asyncio
async def test_a_mini_swe_summary_the_model_did_not_write_starts_a_plain_root(store):
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("s", [*head, _a(0), _t(0), MINI_PROMPT], _said("What I did."))
    context = await sim.admit("z", [*head, _mini_swe_compaction("Something else.")])
    assert context.capture_admission.mode == "text"
    assert context.capture_admission.boundary_parent_call_id is None
    # A task that quotes the message is a task, not a continuation.
    context = await sim.admit("y", [MINI_SYSTEM, _mini_swe_compaction("What I did.")])
    assert context.capture_admission.boundary_parent_call_id is None
    assert await _failures(store) == []


@pytest.mark.asyncio
async def test_a_mini_swe_summary_stays_a_plain_root_without_rebasing(store):
    sim = _Sim(store, rebase=False)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("s", [*head, _a(0), _t(0), MINI_PROMPT], _said("What I did."))
    context = await sim.admit("z", [*head, _mini_swe_compaction("What I did.")])
    assert context.capture_admission.mode == "text"
    assert context.capture_admission.boundary_parent_call_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output",
    [
        [_said(" \n\t Did A.\n\nThen B. \n\n\n")],
        [{**_said(""), "content": [{"type": "output_text", "text": t} for t in ("\n Did A.\n", "\nThen B. ")]}],
        [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "hm"}]}, _said("Did A.\n\nThen B.")],
    ],
    ids=["whitespace", "several-parts", "after-reasoning"],
)
async def test_a_mini_swe_summary_matches_the_text_mini_swe_keeps(store, output):
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("s", [*head, _a(0), _t(0), MINI_PROMPT], output)
    context = await sim.admit("z", [*head, _mini_swe_compaction("Did A.\n\nThen B.")])
    assert context.capture_admission.boundary_parent_call_id == "s"


@pytest.mark.asyncio
async def test_rejected_responses_after_a_mini_swe_compaction_keep_its_boundary(store):
    """A summary written after one step has no longer a context than the third try after it."""
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("s", [*head, _a(0), _t(0), MINI_PROMPT], _said("Did A."))
    request = [*head, _mini_swe_compaction("Did A.")]
    for attempt in range(4):
        context = await sim.call(f"x{attempt}", request, _said("no tool call"))
        assert context.capture_admission.boundary_parent_call_id == "s"
        request = [*request, MINI_FEEDBACK]


@pytest.mark.asyncio
async def test_only_an_answer_to_the_mini_swe_summary_prompt_is_a_boundary(store):
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("b", [*head, _a(0), _t(0), MINI_FEEDBACK], _said("Did A."))
    context = await sim.admit("z", [*head, _mini_swe_compaction("Did A.")])
    assert context.capture_admission.boundary_parent_call_id is None


@pytest.mark.asyncio
async def test_an_empty_mini_swe_summary_just_before_the_end_keeps_the_rollout(store):
    """The empty answer and the last step are childless siblings; the id mini-SWE's agent returns settles it."""
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, _a(0))
    await sim.call("s", [*head, _a(0), _t(0), MINI_PROMPT], _said("Did A."))
    request = [*head, _mini_swe_compaction("Did A.")]
    await sim.call("b", request, _a(1))
    request = [*request, _a(1), _t(1)]
    await sim.call("empty", [*request, MINI_PROMPT], _said(""))
    await sim.call("last", request, _a(2))

    records = (await sim.manifest()).records
    assert select_terminal_call(records).terminal_model_call_id is None
    # The run stopped on the last command's result, so its output has no trailing model turn to match either.
    scored = {"id": "chatcmpl-last", "output": [_a(0), _t(0), _said("Did A."), _a(1), _t(1), _a(2), _t(2)]}
    attribution = resolve_terminal(records, scored)
    assert (attribution.model_call_id, attribution.method) == ("last", "response_id")
    receipt, snapshots = await sim.receipt(attribution.model_call_id)
    result = verify_and_linearize_all(receipt, snapshots)
    assert [(row.chain_kind, row.model_call_ids) for row in result.rows] == [
        (TERMINAL, ["b", "last"]),
        (SEGMENT, ["a", "s"]),
    ]


REASONED = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "let me look"}]}
CALLED = {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": '{"command": "ls"}'}
CALLED_AGAIN = {**CALLED, "call_id": "call_2"}
RETURNED = {"type": "function_call_output", "call_id": "call_1", "output": "README.md"}
FORMAT_ERROR = {"role": "user", "content": "No tool calls found. Every reply must call a tool."}


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [[_said("The proof is complete.")], [REASONED]], ids=["text", "reasoning"])
async def test_a_rejected_mini_swe_reply_just_before_the_last_call_keeps_the_rollout(store, dropped):
    """A reply mini-SWE rejected and the last call are childless siblings; the id its agent returns settles it."""
    sim = _Sim(store)
    head = [MINI_SYSTEM, MINI_TASK]
    await sim.call("a", head, [REASONED, CALLED])
    request = [*head, REASONED, CALLED, RETURNED]
    await sim.call("rejected", request, dropped)
    context = await sim.call("last", [*request, FORMAT_ERROR], [REASONED, CALLED_AGAIN])
    assert context.capture_admission.parent_call_id == "a"

    records = (await sim.manifest()).records
    assert select_terminal_call(records).terminal_model_call_id is None
    output = [REASONED, CALLED, RETURNED, *dropped, REASONED, CALLED_AGAIN, {**RETURNED, "call_id": "call_2"}]
    attribution = resolve_terminal(records, {"id": "chatcmpl-last", "output": output})
    assert (attribution.model_call_id, attribution.method) == ("last", "response_id")
    receipt, snapshots = await sim.receipt(attribution.model_call_id)
    result = verify_and_linearize_all(receipt, snapshots)
    assert [(row.chain_kind, row.model_call_ids) for row in result.rows] == [(TERMINAL, ["a", "last"])]


async def _seed_reasoning_only_reply(store, *, retries: int = 1, echo_reasoning: bool = True) -> list[dict]:
    """A tool turn, then ``retries`` replies of only reasoning; returns the request mini-SWE sends next."""
    request = [SYSTEM, USER_1]
    reply = [REASONED, CALLED]
    root = _call_record(
        "tool", request_items=request, response_items=reply, delta_len=900, chain_hash=CHAIN_HASH_1,
        cumulative_hash=hash_token_ids(TOKENS_1),
    )  # fmt: skip
    await store.record(_commit(root, request, reply, staging_chain=["r1/tool"]))
    request = [*request, *(reply if echo_reasoning else [CALLED]), RETURNED]
    for index in range(retries):
        delta = list(range(50 + index))
        dropped = _call_record(
            f"dropped{index}", request_items=request, response_items=[REASONED], parent_call_id="tool", prev_len=900,
            delta_len=len(delta), chain_hash=compute_chain_hash(CHAIN_HASH_1, delta),
            cumulative_hash=hash_token_ids(TOKENS_1 + delta),
        )  # fmt: skip
        await store.record(_commit(dropped, request, [REASONED], staging_chain=["r1/tool", f"r1/dropped{index}"]))
        request = [*request, FORMAT_ERROR]
    return request


@pytest.mark.parametrize("rebase", [False, True])
@pytest.mark.parametrize("retries", [1, 2])
@pytest.mark.parametrize("typed", [False, True])
async def test_a_dropped_reasoning_only_reply_does_not_hide_its_parent(store, retries, typed, rebase):
    request = await _seed_reasoning_only_reply(store, retries=retries)
    if typed:
        request = [{**item, "type": "message"} if item == FORMAT_ERROR else item for item in request]
    resolution = await store.resolve("r1", request, rebase_on_output_match=rebase, identity=CallIdentity())
    assert resolution.status == ParentResolutionStatus.RESOLVED
    assert resolution.match.model_call_id == "tool"


async def test_an_echoed_reasoning_only_reply_stays_ambiguous(store):
    request = await _seed_reasoning_only_reply(store)
    resolution = await store.resolve("r1", [*request[:-1], REASONED, FORMAT_ERROR], identity=CallIdentity())
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == "ambiguous"


async def test_a_harness_that_hides_reasoning_stays_ambiguous(store):
    """Without any echoed reasoning the request may continue the reasoning-only reply itself."""
    request = await _seed_reasoning_only_reply(store, echo_reasoning=False)
    resolution = await store.resolve("r1", request, identity=CallIdentity())
    assert resolution.status == ParentResolutionStatus.UNRESOLVED
    assert resolution.reason == "ambiguous"
