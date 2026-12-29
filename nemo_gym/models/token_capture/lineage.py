# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resolve the recorded call that a request continues.

A rollout can contain several model calls.
Training consumes their exact tokens as one contiguous sequence.
Request-time lineage identifies the earlier call that each request continues.

``assistant_fingerprint`` is the lookup key.
It hashes model-authored turns and ignores user and tool content added between calls.
``conversation_digest`` verifies the unchanged request context.
A digest mismatch rejects the claimed lineage before any parent tokens are reused.

The shared ``LineageResolver`` resolves entries already committed by ``TokenSink``.
``FileLineageStore`` tails the token JSONL through the token store's lock.
Each child receives its parent's cumulative tokens.
Downstream inference consumes those tokens to supply the exact prompt prefix.

Every supported record distinguishes a root, a resolved parent, and an unresolved boundary.
The builder uses token-prefix matching only when a verified parent is absent from the frozen snapshot.
It never uses prefix matching to cross an unresolved boundary.

A delivered chain contains exactly the tokens the policy emitted over the recorded context.
The hashes ignore reasoning and selected items that a harness may omit when it echoes model output.
These differences do not change the captured token sequence.
Ambiguous matches remain unresolved rather than risking tokens from the wrong call.

Claude Code carries a user-text wrapper, which bypasses the generic output
rules. A unique normalized summary must match in the same capture, agent
and model. A retained tool turn belongs to the sibling branch and is trained
in its original context, not on the rewritten prompt.

Context rewrites (``rebase_on_output_match``)
--------------------------------------------
A harness may rewrite the context around the model's own output. OpenCode compaction does it
twice per boundary. When the caller opts in and the continuation pass (the strict fingerprint and
the tool-call-turn fallback) verified no parent, three further rules may resolve ``REBASED``, naming a committed call as the *boundary parent*; the
request is then admitted as a token-free ``text`` root.

Rule A (context rewrite): the request's model-authored turns equal exactly one committed
call's continuation fingerprint but its recorded context digest does not verify, while the
tool-result-tolerant digest (``conversation_digest_without_tool_results``) over the same
``context_len`` items does. The harness kept every model-authored turn and rewrote only tool
outputs: OpenCode's summary request truncates each tool output to 2 000 chars, and
``compaction.prune`` clears old ones. Boundary = that call.

Rule B (output rebase): for every model-authored item of the request, look its fingerprint up
among committed ``output_fingerprint`` values. Items matching no row are ignored; items
matching several rows are ambiguous, unless they repeat a text (below). Among the unambiguous
items take the one whose row was committed most recently (the most recent model output the
request carries) and require that row's ``context_len`` to exceed the item's position (its
output moved onto a shorter context). Boundary = that row. This is the first post-compaction
request (the summary is the newest output, the retained tail is older) and the second summary
request (the previous summary is hidden; the newest output is the last post-compaction call).
No unambiguous item but at least one ambiguous item is ``rebase_ambiguous``, and so is an
ambiguous item whose candidate rows include one committed after the chosen row: the newest
output the request carries may then be the ambiguous one (a byte-identical summary retry
beside a retained tail), and rebasing onto the older tail call would mislabel the boundary and
strand the real summary row, so the request fails closed instead. A newest row at the same or a
shallower depth is a retry, not a rewrite, and stays ``rebase_context_not_longer``; nothing
matching is ``no_match``.

A repeated text is an item that is a plain text turn (some text, no tool call) and matches
several rows, each recorded on a different context: the session wrote the same text again, as
when OpenCode's update summary copies the previous summary byte for byte. A session's request
carries its own newest output, so the item stands for the newest of those rows
(``collapse_repeated_texts``) and the rows before it are copies the session moved past. Every
position of the text is checked against that row, so a repeated summary that sits under the
whole uncompacted history (OpenCode reparents a summary it redoes after a mid-compaction
relaunch) stays ``rebase_context_not_longer``, exactly as a redone summary with new text does.
The other ambiguities stay: rows on one context answered one request (a retry; which answer
the harness kept is unknown), every empty or reasoning-only turn has the same fingerprint, and
equal tool-call turns need equal call ids. The choice moves no tokens: a ``REBASED`` request is
a token-free root, and its boundary only names the call its segment follows.

Recency is commit order (ledger row order / index insertion order), not ``context_len``: a
post-compaction chain restarts with a short context, so ``context_len`` cannot order outputs
across a boundary, and with a multi-call retained tail the last tail call's context is longer
than the summary call's.

Rule C (tool-call rewrite), tried only when rules A and B name no boundary: the request
continues exactly one committed call whose output the harness repaired in place. Its leading
``context_len`` items verify against the call's recorded context (exactly, or up to tool-result
payloads as in rule A), and the items after them carry the call's output with the same text and
tool-call ids (``tool_call_rewrite_key``) but a different ``assistant_fingerprint``: a tool
call's name or arguments changed, and nothing model-authored follows. OpenCode does this to a
call of a tool it does not have: it stores and re-sends the call as one to its ``invalid`` tool
(the original name and the error as arguments, the call id kept), so the next request could
never continue the call token for token. Boundary = that call; the resolution's ``reason`` is
``tool_call_rewrite``. An edited text or a changed call id is not a repair and stays unresolved.
OpenCode's ``invalid`` placeholder with exactly ``{"tool", "error"}`` arguments is already read back
by the tool-call-turn fallback (``echoed_tool_call_turn_fingerprints``), which resolves the request
as an ordinary token continuation; rule C only catches repairs that fallback does not read.

Rule D (mini-SWE compaction): mini-SWE 3 continues from its system prompt, its task and one user
message that wraps the summary, so the request carries no model-authored item and rules A to C cannot
see it. A committed call whose request ended with mini-SWE's summary prompt is indexed by its stripped
text (``mini_swe_summary_key``); the newest one that wrote the wrapped text, from a longer context than
the compacted prefix, is the boundary. No match leaves the request the plain root it already was: the
text only links two segments, it never admits tokens.

A checkpoint restore installs the exported ledger rows of an attempt, in commit order and
otherwise verbatim apart from the ``source_capture_key`` stamp, as the ledger of the next attempt
(``FileLineageStore.import_rows_many``). Every column the rules read (``fingerprint``,
``context_len``, ``context_digest``, ``context_digest_relaxed``, ``output_fingerprint``,
``output_rewrite_key``, ``fingerprint_version``, ``boundary_parent_call_id``) rides along, so a
relaunched harness's request resolves against the carried-over rows exactly as it would have
against the original ledger, and the cap counts the boundaries committed before the checkpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.models.token_capture.claude_compaction import (
    is_claude_summary_request,
    matches_summary_key,
    summary_carrier,
    summary_key,
)
from nemo_gym.models.token_capture.fingerprint import (
    FINGERPRINT_VERSION,
    assistant_fingerprint,
    conversation_digest,
    conversation_digest_without_tool_results,
    echoed_tool_call_turn_fingerprints,
    item_text,
    retained_tools_key,
    tool_call_rewrite_key,
    tool_call_turn_fingerprint,
    trailing_assistant_turn,
)
from nemo_gym.models.token_capture.fingerprint import (
    canonicalize_tool_arguments as canonicalize_tool_arguments,
)
from nemo_gym.models.token_capture.lineage_scope import (
    LineageScopeKey,
    entry_lineage_scope,
    inherited_identity_columns,
    lineage_scope_key,
    row_lineage_scope,
    same_agent_other_server,
)
from nemo_gym.models.token_capture.protocols import (
    CaptureAdmissionError,
    LineageMatch,
    LineageResolution,
    RolloutRemovalPayload,
    RolloutRetiredError,
)
from nemo_gym.models.token_capture.reasoning import capture_chat_tool_turns, hermes_alias_lookup
from nemo_gym.models.token_capture.records import CallIdentity, ParentResolutionStatus, TokenEntry, cumulative_tokens


if TYPE_CHECKING:
    from nemo_gym.models.token_capture.staging.records import CallRecord, CaptureLedgerCommit


logger = logging.getLogger(__name__)


def _log_late_write_dropped(rollout_id: str, model_call_id: str, staging_key: str | None = None) -> None:
    # A call that finished after its rollout was retired, such as one from an abandoned attempt or a request
    # the client had already retried. Nobody will read its row, so this is not an error.
    # The worker staged the call's tokens before the ledger refused the row, so no manifest names them;
    # the warning carries the staging key for the framework that has to remove them.
    if staging_key is None:
        logger.warning("Discarding the ledger row of model call %s: rollout %s is retired.", model_call_id, rollout_id)
        return
    logger.warning(
        "Discarding the ledger row of model call %s: rollout %s is retired. "
        "Its staged tokens (staging key %s) are in no manifest, so the framework must remove them.",
        model_call_id,
        rollout_id,
        staging_key,
    )


# Unresolved reasons produced by the context-rewrite (rebase) pass.
REBASE_AMBIGUOUS_REASON = "rebase_ambiguous"
REBASE_CONTEXT_NOT_LONGER_REASON = "rebase_context_not_longer"
# mini-SWE 3.1.0's compaction prompt and message (``minisweagent.context.compact``).
_MINI_SWE_SUMMARY_PROMPT_PREFIX = "Your context window is almost full, so the conversation so far will be replaced by "
_MINI_SWE_COMPACTION_PREFIX = "[Context compaction] "
_MINI_SWE_SUMMARY_OPEN = "\n<summary>\n"
_MINI_SWE_SUMMARY_CLOSE = "\n</summary>"
# The reason a ``REBASED`` resolution carries when rule C (a tool call repaired in place) named the boundary.
TOOL_CALL_REWRITE_REASON = "tool_call_rewrite"


def _custody_columns(record: CallRecord, staging_chain: tuple[str, ...] | list[str] = ()) -> dict:
    """Return the ledger custody columns for one committed ``CallRecord``.

    ``_manifest_from_rows`` rebuilds the ``CallRecord`` from these columns, so
    the mapping must stay a lossless round trip.
    """
    return {
        "parent_call_id": record.parent_call_id,
        "staging_key": record.staging_key,
        "weight_version": record.weight_version,
        "prev_len": record.prev_len,
        "delta_len": record.delta_len,
        "cum_len": record.cum_len,
        "staging_digest": record.digest,
        "extras_digest": record.extras_digest,
        "mode": record.mode,
        "admitted_at": record.admitted_at,
        "staging_chain": list(staging_chain) if staging_chain else [],
        "chain_hash": record.chain_hash,
        "cumulative_hash": record.cumulative_hash,
        "response_id": record.response_id,
        "output_fingerprint": record.output_fingerprint or None,
        "continuation_fingerprint": record.continuation_fingerprint or None,
        "fingerprint_version": record.fingerprint_version,
        "replay": record.replay.model_dump(exclude={"schema_version"}) if record.replay is not None else None,
        "output_items": [item.model_dump(exclude={"schema_version"}) for item in record.output_items]
        if record.output_items is not None
        else None,
        "response_status": record.response_status,
        "finish_reason": record.finish_reason,
        "last_output_item": record.last_output_item,
        "root_reason": record.root_reason,
        "source_capture_key": record.source_capture_key,
        **({"retained_tail_call_id": record.retained_tail_call_id} if record.retained_tail_call_id else {}),
        **CallIdentity(agent_instance=record.agent_instance, model_ref=record.model_ref).columns(),
        # Written only on a REBASED (context-rewrite) root, so every other row keeps its exact shape;
        # ``_manifest_from_rows`` reads an absent column as ``None``.
        **(
            {"boundary_parent_call_id": record.boundary_parent_call_id}
            if record.boundary_parent_call_id is not None
            else {}
        ),
    }


# Lineage-only ledger columns added after rows were already being written. A replayed commit of a row
# written before a column existed compares equal without it (the reader cannot backfill it safely).
_LATER_LINEAGE_ONLY_COLUMNS = frozenset(
    {
        "tool_call_turn_fingerprint",
        "context_digest_relaxed",
        "output_rewrite_key",
        "summary_key",
        "mini_swe_summary_key",
        "retained_tools_key",
    }
)


def _manifest_from_rows(capture_key: str, rows: list[dict]) -> dict:
    """Build the token-free ``RolloutManifest`` payload from ledger rows.

    Committed custody rows become ``CallRecord`` payloads; failure rows become
    ``failures`` entries. Lineage-only rows (local capture) carry no custody
    columns and are not part of a capture manifest.
    """
    # Deferred: staging.records pulls in the digest module; lineage stays light.
    from nemo_gym.models.token_capture.records import (
        LEDGER_ROW_MISSING_CHAIN_HASH_REASON,
        LEDGER_ROW_MISSING_RESPONSE_ID_REASON,
    )
    from nemo_gym.models.token_capture.staging.records import (
        CallRecord,
        ManifestFailure,
        RolloutManifest,
    )

    records = []
    failures = []
    # A failure row written without an identity inherits it from its call's intent row.
    identities = {id(row): columns for row, columns in zip(rows, inherited_identity_columns(rows))}
    refused = {row["model_call_id"] for row in rows if row.get("refused_before_generation")}
    completed = {row["model_call_id"] for row in rows if row.get("staging_key")} | refused
    attempted = list(dict.fromkeys(row["model_call_id"] for row in rows if row.get("intent")))
    # Keep refusals in the audit log, but require training custody only for calls that could generate.
    attempted = [call_id for call_id in attempted if call_id not in refused]
    pending = [row["model_call_id"] for row in rows if row.get("intent") and row["model_call_id"] not in completed]
    for row in rows:
        if row.get("intent"):
            continue
        identity = identities[id(row)]
        if row.get("failure_reason") is not None:
            failures.append(
                ManifestFailure(
                    model_call_id=str(row["model_call_id"]),
                    reason=str(row["failure_reason"]),
                    **identity,
                )
            )
        elif row.get("staging_key") is not None:
            if not row.get("response_id"):
                # A custody row without a served response id is a stamping
                # bug, not a tolerated legacy shape. Poison the rollout
                # (fail-closed) instead of crashing the manifest route.
                failures.append(
                    ManifestFailure(
                        model_call_id=str(row["model_call_id"]),
                        reason=LEDGER_ROW_MISSING_RESPONSE_ID_REASON,
                        **identity,
                    )
                )
                continue
            if not row.get("chain_hash") or not row.get("cumulative_hash"):
                # Same treatment for a custody row missing either chain digest:
                # without them the row cannot anchor verification.
                failures.append(
                    ManifestFailure(
                        model_call_id=str(row["model_call_id"]),
                        reason=LEDGER_ROW_MISSING_CHAIN_HASH_REASON,
                        **identity,
                    )
                )
                continue
            records.append(
                CallRecord(
                    model_call_id=str(row["model_call_id"]),
                    parent_call_id=row.get("parent_call_id"),
                    prev_len=int(row["prev_len"]),
                    delta_len=int(row["delta_len"]),
                    cum_len=int(row["cum_len"]),
                    weight_version=int(row["weight_version"]),
                    digest=str(row["staging_digest"]),
                    extras_digest=str(row["extras_digest"]),
                    staging_key=str(row["staging_key"]),
                    mode=str(row["mode"]),
                    chain_hash=str(row["chain_hash"]),
                    cumulative_hash=str(row["cumulative_hash"]),
                    response_id=str(row["response_id"]),
                    admitted_at=row.get("admitted_at"),
                    output_fingerprint=row.get("output_fingerprint") or None,
                    continuation_fingerprint=row.get("continuation_fingerprint") or None,
                    fingerprint_version=int(row.get("fingerprint_version") or 0),
                    replay=row.get("replay"),
                    output_items=row.get("output_items"),
                    response_status=row.get("response_status"),
                    last_output_item=row.get("last_output_item"),
                    root_reason=row.get("root_reason"),
                    # Set on rows a checkpoint restore carried over from an earlier attempt.
                    source_capture_key=row.get("source_capture_key"),
                    # A row written before the column existed reads as an unstated reason.
                    finish_reason=row.get("finish_reason") or None,
                    # Set on a REBASED (context-rewrite) root; absent on every other row.
                    retained_tail_call_id=row.get("retained_tail_call_id"),
                    boundary_parent_call_id=row.get("boundary_parent_call_id") or None,
                    **identity,
                )
            )
    manifest = RolloutManifest(
        capture_key=capture_key,
        records=records,
        failures=failures,
        attempted_call_ids=attempted,
        pending_call_ids=pending,
    )
    return manifest.model_dump(mode="json")


def _rows_of_lineage_scope(rows: list[dict], scope: LineageScopeKey) -> list[dict]:
    """The rows of the calls of one lineage scope, with failure rows inheriting their intent's identity."""
    return [
        row
        for row, columns in zip(rows, inherited_identity_columns(rows))
        if "model_call_id" in row and row_lineage_scope(columns) == scope
    ]


def _intent_row(model_call_id: str, identity: CallIdentity | None) -> dict:
    return {"model_call_id": model_call_id, "intent": True, **(identity.columns() if identity is not None else {})}


def _failure_row(model_call_id: str, reason: str, identity: CallIdentity | None) -> dict:
    return {
        "model_call_id": model_call_id,
        "failure_reason": reason,
        **(identity.columns() if identity is not None else {}),
    }


def _validate_call_intent(rows: list[dict], model_call_id: str) -> None:
    if any(row.get("admissions_closed") for row in rows):
        raise CaptureAdmissionError("Capture admissions are closed for this rollout")
    if any(row.get("model_call_id") == model_call_id for row in rows):
        raise CaptureAdmissionError(f"Capture call ID already registered: {model_call_id}")


def _refusal_row(rows: list[dict], model_call_id: str, identity: CallIdentity | None = None) -> dict | None:
    row = {
        "model_call_id": model_call_id,
        "refused_before_generation": True,
        **(identity.columns() if identity is not None else {}),
    }
    existing = [r for r in rows if r.get("model_call_id") == model_call_id and not r.get("intent")]
    if existing == [row]:
        return None
    if existing or not any(r.get("model_call_id") == model_call_id and r.get("intent") for r in rows):
        raise ValueError(f"Cannot settle non-pending call as refused: {model_call_id}")
    return row


@dataclass
class LineageNode:
    call_id: str
    # ``None`` means the index is metadata-only.
    # A resolved match loads tokens from ``entry_offset``.
    cum_tokens: list[int] | None
    cum_len: int
    digest: str
    entry_offset: int = -1
    # These fields describe the request context sent for this call.
    # They exclude the model's response.
    # The item count is stable while the harness stays in one dialect.
    # A mid-rollout dialect switch can misalign it; verification then fails closed.
    context_len: int = 0
    context_digest: str = ""
    parent_call_id: str | None = None
    prompt_is_delta: bool = False
    staging_key: str = ""
    staging_chain: list[str] = field(default_factory=list)
    chain_hash: str = ""
    alias_lookup_fingerprint: str = ""
    alias_lookup_context_digest: str = ""
    # ``assistant_fingerprint`` of this call's own response items; the lookup
    # key of the context-rewrite pass. Empty when unknown.
    output_fingerprint: str = ""
    # ``conversation_digest_without_tool_results`` of the same request items as
    # ``context_digest``. Empty on rows written before the column existed;
    # rule A of the context-rewrite pass is then unavailable for that row.
    context_digest_relaxed: str = ""
    # ``tool_call_rewrite_key`` of this call's own response items; rule C of
    # the context-rewrite pass. Empty when the output has no tool call or the
    # row predates the column.
    output_rewrite_key: str = ""
    boundary_parent_call_id: str | None = None
    summary_key: str = ""
    # ``mini_swe_summary_key`` of this call; rule D of the context-rewrite pass.
    mini_swe_summary_key: str = ""
    retained_tools_key: str = ""
    retained_tail_call_id: str | None = None

    def rebased(self, reason: str) -> LineageResolution:
        """Return a text-root decision without materializing the rewritten prefix."""
        return LineageResolution(
            ParentResolutionStatus.REBASED,
            reason=reason,
            boundary_parent_call_id=self.call_id,
            retained_tail_call_id=self.retained_tail_call_id,
        )


def mini_swe_summary_key(request_items: Sequence[dict], response_items: Sequence[dict]) -> str:
    """Key the answer to mini-SWE's summary prompt by the text mini-SWE carries on, or "" for any other call.

    mini-SWE joins the text of the answer's messages and strips it.
    """
    request = request_items[-1] if request_items else None
    if not isinstance(request, dict) or request.get("role") != "user":
        return ""
    if not item_text(request).startswith(_MINI_SWE_SUMMARY_PROMPT_PREFIX):
        return ""
    parts = []
    for item in response_items:
        if item.get("role") == "assistant":
            content = item.get("content") or []
            blocks = [{"text": content}] if isinstance(content, str) else content
            parts += [block["text"] for block in blocks if isinstance(block.get("text"), str)]
    text = "".join(parts).strip()
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def mini_swe_summary(messages: list[dict]) -> tuple[str, int]:
    """Return the summary mini-SWE's compaction message carries and the length of the prefix it ends, or ("", 0).

    Feedback on rejected responses can follow the message. The task itself is never read, only user messages after it.
    """
    users = 0
    for position, item in enumerate(messages):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        users += 1
        text = item_text(item)
        if users > 1 and text.startswith(_MINI_SWE_COMPACTION_PREFIX):
            _, opened, rest = text.partition(_MINI_SWE_SUMMARY_OPEN)
            summary, closed, tail = rest.rpartition(_MINI_SWE_SUMMARY_CLOSE)
            return (summary, position + 1) if opened and closed and not tail else ("", 0)
    return "", 0


def rebase_lookup_keys(messages: list[dict]) -> list[tuple[int, str]]:
    """Return ``(position, fingerprint)`` for every model-authored item of the request.

    Items are identified exactly as ``assistant_fingerprint`` identifies
    model-authored turns (an ``assistant`` role or a Responses ``function_call``),
    so each key equals the ``output_fingerprint`` a single-item response recorded.
    Empty when the request has no model-authored item.
    """
    keys: list[tuple[int, str]] = []
    for position, message in enumerate(messages or []):
        fingerprint = assistant_fingerprint([message])
        if fingerprint:
            keys.append((position, fingerprint))
    return keys


def collapse_repeated_texts(
    messages: list[dict],
    matched_items: list[tuple[int, list[tuple[str, int, int]]]],
    context_digests: Mapping[str, str],
) -> list[tuple[int, list[tuple[str, int, int]]]]:
    """Reduce every repeated text among rule B's ``matched_items`` to the newest row that wrote it.

    ``matched_items`` is ``select_rebase_boundary``'s input for the request ``messages``, and
    ``context_digests`` maps each matched call id to its recorded ``context_digest``. A repeated text
    is an item that is a plain text turn (some text, no tool call) and matched several rows, each
    recorded on a different context; it keeps its position and only its newest row (module docs).
    Every other item is returned unchanged, so its ambiguity stays: rows on one context are answers
    to one request, empty or reasoning-only turns share one fingerprint, and tool-call turns match
    only with equal call ids.
    """
    collapsed: list[tuple[int, list[tuple[str, int, int]]]] = []
    for position, rows in matched_items:
        digests = {context_digests.get(call_id) or "" for call_id, _, _ in rows}
        if (
            len(rows) > 1
            and "" not in digests
            and len(digests) == len(rows)
            and item_text(messages[position]).strip()
            and not tool_call_rewrite_key([messages[position]])
        ):
            rows = [max(rows, key=lambda row: row[2])]
        collapsed.append((position, rows))
    return collapsed


def select_rebase_boundary(matched_items: list[tuple[int, list[tuple[str, int, int]]]]) -> tuple[str | None, str]:
    """Pick the boundary parent for rule B of the context-rewrite pass.

    ``matched_items`` holds, per model-authored request item that matched at
    least one committed row, ``(position, [(call_id, context_len, order), ...])``
    with one tuple per distinct matching row; ``order`` is the row's commit
    order (ledger row order / index insertion order). Returns
    ``(boundary_call_id, "")`` or ``(None, reason)``.

    Items matching several rows are ambiguous and never chosen (the callers
    first reduce a repeated text to its newest row, ``collapse_repeated_texts``).
    Among the unambiguous items the one whose row was committed last is the
    most recent model output the request carries; its row must have run on a
    context longer than the item's position, otherwise this is a retry of that
    call (same depth) rather than its output moved onto a shorter context. A
    row the request carries at several positions is checked at the last one.

    An ambiguous item whose candidate rows include one committed *after* the
    chosen row fails closed (``rebase_ambiguous``): the newest output the
    request carries may be the ambiguous one (a byte-identical summary retry
    beside a retained tail), and falling through to the older tail call would
    name the wrong boundary and strand the real summary row. Ambiguous items
    whose rows are all older than the chosen row (an identical retry pair the
    session moved past) do not block it.
    """
    if not matched_items:
        return None, "no_match"
    unambiguous = [(position, rows[0]) for position, rows in matched_items if len(rows) == 1]
    if not unambiguous:
        return None, REBASE_AMBIGUOUS_REASON
    # Newest row first; one row carried at several positions (a repeated text) is checked at the last.
    position, (call_id, context_len, order) = max(unambiguous, key=lambda item: (item[1][2], item[0]))
    newest_ambiguous = max((row[2] for _, rows in matched_items if len(rows) > 1 for row in rows), default=order)
    if newest_ambiguous > order:
        return None, REBASE_AMBIGUOUS_REASON
    if context_len <= position:
        return None, REBASE_CONTEXT_NOT_LONGER_REASON
    return call_id, ""


def select_tool_call_rewrite_boundary(
    messages: list[dict], candidates: Sequence[tuple[str, int, str, str, str, str]]
) -> str | None:
    """Pick the boundary parent for rule C of the context-rewrite pass, or ``None``.

    ``candidates`` holds one ``(call_id, context_len, context_digest, context_digest_relaxed,
    output_fingerprint, output_rewrite_key)`` per committed call. A call matches when the request's
    leading ``context_len`` items verify against its recorded context (exactly, or up to tool-result
    payloads as in rule A) and the items after them carry its output with the same text and tool-call
    ids (``tool_call_rewrite_key``) but a different ``assistant_fingerprint``; anything model-authored
    after that output changes the key, so it never matches. A call without the key (an output without a
    tool call, or a row written before the column existed) never matches. Returns the call id when
    exactly one call matches. Keys and digests are computed once per distinct ``context_len``.
    """
    tails: dict[int, tuple[str, str]] = {}
    heads: dict[tuple[int, bool], str] = {}

    def head_digest(context_len: int, relaxed: bool) -> str:
        if (context_len, relaxed) not in heads:
            head = messages[:context_len]
            heads[context_len, relaxed] = (
                conversation_digest_without_tool_results(head) if relaxed else conversation_digest(head)
            )
        return heads[context_len, relaxed]

    matched: set[str] = set()
    for call_id, context_len, context_digest, context_digest_relaxed, output_fingerprint, rewrite_key in candidates:
        if not rewrite_key or not output_fingerprint or not context_digest or not 0 < context_len < len(messages):
            continue
        if context_len not in tails:
            tail = messages[context_len:]
            tails[context_len] = (tool_call_rewrite_key(tail), assistant_fingerprint(tail))
        tail_key, tail_fingerprint = tails[context_len]
        if tail_key != rewrite_key or tail_fingerprint == output_fingerprint:
            continue
        if head_digest(context_len, False) == context_digest or (
            context_digest_relaxed and head_digest(context_len, True) == context_digest_relaxed
        ):
            matched.add(call_id)
    return next(iter(matched)) if len(matched) == 1 else None


def stamp_continuation(
    entry: TokenEntry,
    request_items: list[dict],
    *,
    match_chat_tool_reasoning: bool = False,
    match_hermes_parallel_tool_ids: bool = False,
) -> TokenEntry:
    """Add compact lookup metadata before the token entry is committed."""
    output_items = list(entry.output_items)
    entry.continuation_fingerprint = assistant_fingerprint(list(request_items) + output_items)
    entry.parent_lookup_fingerprint = ""
    entry.alias_lookup_fingerprint = ""
    entry.alias_lookup_context_digest = ""
    if match_chat_tool_reasoning:
        raw_request, raw_output = request_items, output_items
        request_items = capture_chat_tool_turns(request_items)
        output_items = capture_chat_tool_turns(output_items)
        entry.parent_lookup_fingerprint = assistant_fingerprint(list(request_items) + output_items)
        if match_hermes_parallel_tool_ids:
            entry.alias_lookup_fingerprint, entry.alias_lookup_context_digest = hermes_alias_lookup(
                raw_request, raw_output, entry.parent_lookup_fingerprint
            )
    entry.continuation_context_len = len(request_items)
    entry.continuation_context_digest = conversation_digest(request_items)
    entry.continuation_context_digest_relaxed = conversation_digest_without_tool_results(request_items)
    entry.fingerprint_version = FINGERPRINT_VERSION
    return entry


@dataclass
class RolloutLineage:
    """Keep an append-only per-rollout call index."""

    by_fingerprint: dict[str, list[str]] = field(default_factory=dict)
    by_call_id: dict[str, LineageNode] = field(default_factory=dict)
    # Full model-turn identity, ignoring only tool arguments. A known ID alone
    # must not attach additional, missing, or altered model output to a parent.
    by_tool_call_turn: dict[str, list[str]] = field(default_factory=dict)
    # Cache the cumulative token count for memory bounds.
    total_tokens: int = 0
    # Committed calls keyed by the fingerprint of their own response items.
    # Only consulted by the opt-in context-rewrite pass.
    by_output_fingerprint: dict[str, list[str]] = field(default_factory=dict)

    def resolve_node(
        self, messages: list[dict], *, rebase_on_output_match: bool = False
    ) -> tuple[ParentResolutionStatus, "LineageNode | None", str]:
        """Return the parent decision without touching token arrays.

        Matching needs only fingerprints, digests, and lengths.
        The caller materializes tokens for the single winner.
        With ``rebase_on_output_match`` a request that no committed call
        continues may instead resolve ``REBASED`` (rules A, B and C of the
        module docs); the returned node is then the boundary parent, not a
        token parent, and the reason names rule C when it decided.
        """
        fingerprint = assistant_fingerprint(messages)
        carrier = summary_carrier(messages) if rebase_on_output_match else None
        if rebase_on_output_match and self.by_call_id:
            # A missing/rewritten wrapper must never fall through to the generic
            # output matcher and accidentally rebase onto just the retained tool.
            last = next(reversed(self.by_call_id.values()))
            if last.summary_key and not is_claude_summary_request({"messages": messages}):
                if carrier is None:
                    return ParentResolutionStatus.UNRESOLVED, None, "summary_missing"
                return self._summary_boundary(messages, carrier)
        if not fingerprint:
            if carrier is not None:
                return self._summary_boundary(messages, carrier)
            if rebase_on_output_match and (boundary := self._mini_swe_boundary(messages)) is not None:
                return ParentResolutionStatus.REBASED, boundary, ""
            return ParentResolutionStatus.ROOT, None, ""
        # dict.fromkeys: a call id indexed twice (e.g. by racing refreshes) is one candidate.
        call_ids = list(dict.fromkeys(self.by_fingerprint.get(fingerprint) or []))
        same_turns = [node for call_id in call_ids if (node := self.by_call_id.get(call_id)) is not None]
        candidates = [node for node in same_turns if self._continues(node, messages, fingerprint)]
        reason = ""
        if not candidates:
            # Only arguments may differ, and every model item after the recorded
            # context must belong to the captured output turn.
            candidates = self._candidates_by_tool_call_turn(messages)
            reason = "tool_call_turn"
        if len(candidates) > 1:
            # Calls with identical cumulative tokens are interchangeable on either path.
            digests = {(node.digest, node.cum_len) for node in candidates}
            if len(digests) == 1 and candidates[0].digest:
                candidates = [min(candidates, key=lambda node: node.call_id)]
        if len(candidates) > 1:
            # A reply of only reasoning has its parent's fingerprint. A harness that echoes reasoning but
            # dropped that reply (mini-SWE after a turn with no tool call) sends none where it would start.
            echoed = [node for node in candidates if not self._dropped_reasoning_only(node, messages)]
            if (
                len(echoed) == 1
                and echoed[0].output_fingerprint
                # The parent's reply opens with its own reasoning here, so this harness does not hide reasoning.
                and messages[echoed[0].context_len].get("type") == "reasoning"
            ):
                candidates = echoed
        if len(candidates) != 1:
            # The context-rewrite pass runs only when no committed call is continued, on either
            # the strict or the tool-call-turn path: an ambiguous continuation is not a rewrite.
            if not candidates and rebase_on_output_match:
                if carrier is not None:
                    return self._summary_boundary(messages, carrier)
                # Rule A: same model-authored turns, only tool outputs rewritten.
                rewritten = [node for node in same_turns if self._continues_relaxed(node, messages)]
                if len(rewritten) == 1:
                    return ParentResolutionStatus.REBASED, rewritten[0], ""
                # Rule B: the newest committed output the request carries.
                boundary, reason = self._rebase_node(messages)
                if boundary is not None:
                    return ParentResolutionStatus.REBASED, boundary, ""
                # Rule C: a committed call's output whose tool call the harness repaired in place.
                repaired = select_tool_call_rewrite_boundary(
                    messages,
                    [
                        (
                            node.call_id,
                            node.context_len,
                            node.context_digest,
                            node.context_digest_relaxed,
                            node.output_fingerprint,
                            node.output_rewrite_key,
                        )
                        for node in self.by_call_id.values()
                    ],
                )
                if repaired is not None:
                    return ParentResolutionStatus.REBASED, self.by_call_id[repaired], TOOL_CALL_REWRITE_REASON
                return ParentResolutionStatus.UNRESOLVED, None, reason
            return ParentResolutionStatus.UNRESOLVED, None, "no_match" if not candidates else "ambiguous"
        return ParentResolutionStatus.RESOLVED, candidates[0], reason

    def _summary_boundary(
        self, messages: list[dict], carrier: str
    ) -> tuple[ParentResolutionStatus, LineageNode | None, str]:
        """Link the exact summary fork, keeping the sibling tool calls for separate loss."""
        unresolved = ParentResolutionStatus.UNRESOLVED
        summaries = [node for node in self.by_call_id.values() if node.summary_key]
        matches = [node for node in summaries if matches_summary_key(carrier, node.summary_key)]
        if len(matches) != 1:
            return unresolved, None, "summary_ambiguous" if matches else "summary_mismatch"
        summary = matches[0]
        if summary is not summaries[-1]:
            return unresolved, None, "summary_stale"

        # Each retained action must follow the previous one on the sibling branch.
        order = {call_id: i for i, call_id in enumerate(self.by_call_id)}
        tail = None
        # The Anthropic converter splits a turn with text and parallel
        # tool calls into several Responses items. Match the complete turn.
        turns: list[list[dict]] = []
        for item in messages:
            if item.get("type") == "reasoning":
                continue
            if item.get("role") == "assistant" or item.get("type") in ("function_call", "custom_tool_call"):
                if not turns:
                    turns.append([])
                turns[-1].append(item)
            elif turns and turns[-1]:
                turns.append([])
        for turn in turns:
            if not turn:
                continue
            key = assistant_fingerprint(turn)
            ids = set(self.by_output_fingerprint.get(key, ()))
            if all(item.get("type") == "function_call" for item in turn):
                ids.update(node.call_id for node in self.by_call_id.values() if node.retained_tools_key == key)
            parent = tail or summary.parent_call_id or summary.boundary_parent_call_id
            if not parent:
                return unresolved, None, "summary_unverified_tail"
            eligible = [
                c
                for c in ids
                if c in order and order[c] < order[summary.call_id] and self.by_call_id[c].parent_call_id == parent
            ]
            if len(eligible) != 1:
                return unresolved, None, "summary_unverified_tail"
            tail = eligible[0]
        return ParentResolutionStatus.REBASED, replace(summary, retained_tail_call_id=tail), "summary_rebase"

    def _mini_swe_boundary(self, messages: list[dict]) -> "LineageNode | None":
        """Rule D: the committed call that wrote the summary this request continues from."""
        summary, prefix_len = mini_swe_summary(messages)
        if not summary:
            return None
        key = hashlib.sha256(summary.encode()).hexdigest()
        matches = [
            node
            for node in self.by_call_id.values()
            if node.mini_swe_summary_key == key and node.context_len > prefix_len
        ]
        if not matches:
            logger.warning("A mini-SWE compaction summary matches no committed call; its segment starts unlinked.")
            return None
        return matches[-1]

    def _candidates_by_tool_call_turn(self, messages: list[dict]) -> list["LineageNode"]:
        """Find complete output turns with unchanged context and only rewritten arguments.

        Candidates of every key the echoed turn can match are pooled, so the caller decides
        uniqueness over all of them (``echoed_tool_call_turn_fingerprints``).
        """
        return [
            node
            for key in echoed_tool_call_turn_fingerprints(trailing_assistant_turn(messages))
            for call_id in self.by_tool_call_turn.get(key) or []
            if (node := self.by_call_id.get(call_id)) is not None
            and self._continues(node, messages)
            # The context check covers the prefix, while the lookup covers only
            # the trailing turn. Account for every model item between them too.
            and key in echoed_tool_call_turn_fingerprints(messages[node.context_len :])
        ]

    def _index_tool_call_turn(self, call_id: str, response_items: list[dict]) -> None:
        """Index a newly admitted call's complete output, omitting only tool arguments."""
        key = tool_call_turn_fingerprint(response_items)
        if key:
            self.by_tool_call_turn.setdefault(key, []).append(call_id)

    def _rebase_node(self, messages: list[dict]) -> tuple["LineageNode | None", str]:
        """Rule B: find the committed call whose output this request was rebased onto.

        Every model-authored item of the request is looked up by its own
        fingerprint among committed outputs; ``collapse_repeated_texts`` keeps
        the newest row of a repeated text, and ``select_rebase_boundary`` picks
        the most recently committed unambiguous hit and checks that its call
        ran on a longer context than the item's position (see module docs).
        """
        order = {call_id: index for index, call_id in enumerate(self.by_call_id)}
        matched: list[tuple[int, list[tuple[str, int, int]]]] = []
        for position, fingerprint in rebase_lookup_keys(messages):
            call_ids = list(dict.fromkeys(self.by_output_fingerprint.get(fingerprint) or []))
            rows = [
                (node.call_id, node.context_len, order[node.call_id])
                for call_id in call_ids
                if (node := self.by_call_id.get(call_id)) is not None
            ]
            if rows:
                matched.append((position, rows))
        digests = {call_id: self.by_call_id[call_id].context_digest for _, rows in matched for call_id, _, _ in rows}
        call_id, reason = select_rebase_boundary(collapse_repeated_texts(messages, matched, digests))
        if call_id is None:
            return None, reason
        return self.by_call_id[call_id], ""

    def resolve(self, messages: list[dict], *, rebase_on_output_match: bool = False) -> LineageResolution:
        """Return the immutable parent decision for this request.

        A request without model-authored history is a root.
        A request with unverified history is unresolved.
        Calls with identical cumulative tokens resolve to the smallest call ID.
        """
        status, node, reason = self.resolve_node(messages, rebase_on_output_match=rebase_on_output_match)
        if status == ParentResolutionStatus.REBASED:
            return node.rebased(reason)
        if status != ParentResolutionStatus.RESOLVED:
            return LineageResolution(status, reason=reason)
        if node.cum_tokens is None:
            raise ValueError("metadata-only lineage node requires caller-side materialization")
        return LineageResolution(
            ParentResolutionStatus.RESOLVED,
            reason=reason,
            match=LineageMatch(
                model_call_id=node.call_id,
                cumulative_token_ids=tuple(node.cum_tokens),
                digest=node.digest,
                staging_chain=tuple(node.staging_chain),
                prev_len=node.cum_len,
                chain_hash=node.chain_hash,
            ),
        )

    @staticmethod
    def _continues(node: LineageNode, messages: list[dict], lookup_fingerprint: str = "") -> bool:
        """Return whether this request extends the node's recorded context.

        The leading ``context_len`` items must match the recorded request.
        A rewritten or summarized context fails verification.
        Verification excludes the model response because dialects can echo it as different item counts.
        """
        context_digest = node.context_digest
        if lookup_fingerprint and lookup_fingerprint == node.alias_lookup_fingerprint:
            context_digest = node.alias_lookup_context_digest
        if not context_digest:
            # Fail closed when no context digest is available.
            return False
        if len(messages) < node.context_len:
            return False
        return conversation_digest(messages[: node.context_len]) == context_digest

    @staticmethod
    def _dropped_reasoning_only(node: LineageNode, messages: list[dict]) -> bool:
        """Return whether the node's output had no text or tool call and the request does not carry it."""
        if node.output_fingerprint or len(messages) <= node.context_len:
            return False
        following = messages[node.context_len]
        # Anything the model could have written there means the reply may have been echoed.
        return following.get("role") == "user" and following.get("type") in (None, "message")

    def _index_fingerprints(self, node: LineageNode, fingerprint: str) -> None:
        for key in (fingerprint, node.alias_lookup_fingerprint):
            if key:
                self.by_fingerprint.setdefault(key, []).append(node.call_id)

    @staticmethod
    def _continues_relaxed(node: LineageNode, messages: list[dict]) -> bool:
        """Return whether this request extends the node's context up to its tool outputs.

        Rule A of the context-rewrite pass: same roles, same user text, same
        model-authored turns and tool calls over the leading ``context_len``
        items, tool-result payloads free to differ. Never a token-reuse test.
        Rows without the relaxed column (written before it existed) fail closed.
        """
        if not node.context_digest_relaxed:
            return False
        if len(messages) < node.context_len:
            return False
        return conversation_digest_without_tool_results(messages[: node.context_len]) == node.context_digest_relaxed

    def add_entry(self, entry: TokenEntry, *, store_tokens: bool = True, entry_offset: int = -1) -> None:
        """Index lookup metadata carried by one committed token entry.

        ``store_tokens=False`` keeps token arrays in the durable log.
        """
        lookup_fingerprint = entry.parent_lookup_fingerprint or entry.continuation_fingerprint
        if not lookup_fingerprint:
            return
        if entry.fingerprint_version is not None and entry.fingerprint_version != FINGERPRINT_VERSION:
            # A different algorithm produced this fingerprint; matching it would be luck.
            return
        if getattr(entry, "prompt_is_delta", False) and store_tokens:
            # A memory-only index cannot reconstruct a delta chain.
            raise ValueError("delta records require a durable-log-backed lineage store")
        try:
            output_fingerprint = assistant_fingerprint(list(entry.output_items or []))
            output_rewrite_key = tool_call_rewrite_key(list(entry.output_items or []))
        except (TypeError, ValueError):
            output_fingerprint = output_rewrite_key = ""
        node = LineageNode(
            call_id=entry.model_call_id,
            cum_tokens=cumulative_tokens(entry) if store_tokens else None,
            cum_len=entry.cum_len if entry.cum_len is not None else len(cumulative_tokens(entry)),
            digest=entry.digest or "",
            entry_offset=entry_offset,
            context_len=entry.continuation_context_len,
            context_digest=entry.continuation_context_digest,
            parent_call_id=entry.parent_call_id,
            prompt_is_delta=entry.prompt_is_delta,
            alias_lookup_fingerprint=entry.alias_lookup_fingerprint,
            alias_lookup_context_digest=entry.alias_lookup_context_digest,
            output_fingerprint=output_fingerprint,
            context_digest_relaxed=getattr(entry, "continuation_context_digest_relaxed", "") or "",
            output_rewrite_key=output_rewrite_key,
        )
        previous = self.by_call_id.get(entry.model_call_id)
        if previous is not None:
            if previous != node:
                raise ValueError(f"conflicting lineage record for model call {entry.model_call_id}")
            return
        self.total_tokens += node.cum_len
        self.by_call_id[entry.model_call_id] = node
        self._index_fingerprints(node, lookup_fingerprint)
        self._index_tool_call_turn(entry.model_call_id, list(entry.output_items or []))
        if output_fingerprint:
            self.by_output_fingerprint.setdefault(output_fingerprint, []).append(entry.model_call_id)

    def record(
        self,
        call_id: str,
        messages: list[dict],
        cum_tokens: list[int],
        digest: str,
        context_len: int | None = None,
        *,
        staging_key: str = "",
        parent_staging_chain: list[str] | None = None,
        cum_len: int | None = None,
        chain_hash: str = "",
        alias_lookup_fingerprint: str = "",
        alias_lookup_context_digest: str = "",
        fingerprint_version: int | None = None,
        parent_call_id: str | None = None,
        boundary_parent_call_id: str | None = None,
    ) -> None:
        """Index a completed call by its continuation fingerprint.

        ``context_len`` counts the request items before the model response.
        The default assumes one synthesized response item. Multi-item responses
        (for example, text plus tool calls) must pass the request item count explicitly
        so the fallback indexes the complete output turn.
        ``cum_len`` must be passed explicitly for token-free custody rows,
        where ``cum_tokens`` is empty; a child's ``prev_len`` reads it.
        The response items ``messages[context_len:]`` are also indexed by their
        own fingerprint (and keyed for rule C) for the context-rewrite pass,
        unless ``fingerprint_version`` names a different algorithm than this
        reader's (mirrors the ledger's ``fingerprint_version`` gate).
        """
        resolved_context_len = context_len if context_len is not None else max(len(messages or []) - 1, 0)
        output_fingerprint = output_rewrite_key = ""
        if fingerprint_version is None or fingerprint_version == FINGERPRINT_VERSION:
            output_fingerprint = assistant_fingerprint((messages or [])[resolved_context_len:])
            output_rewrite_key = tool_call_rewrite_key((messages or [])[resolved_context_len:])
        request_items = (messages or [])[:resolved_context_len]
        node = LineageNode(
            call_id=call_id,
            cum_tokens=list(cum_tokens),
            cum_len=cum_len if cum_len is not None else len(cum_tokens),
            digest=digest,
            parent_call_id=parent_call_id,
            boundary_parent_call_id=boundary_parent_call_id,
            summary_key=summary_key(request_items, messages[resolved_context_len:]),
            mini_swe_summary_key=mini_swe_summary_key(request_items, messages[resolved_context_len:]),
            retained_tools_key=retained_tools_key(messages[resolved_context_len:]),
            context_len=resolved_context_len,
            context_digest=conversation_digest(request_items),
            staging_key=staging_key,
            staging_chain=list(parent_staging_chain) if parent_staging_chain else [],
            chain_hash=chain_hash,
            alias_lookup_fingerprint=alias_lookup_fingerprint,
            alias_lookup_context_digest=alias_lookup_context_digest,
            output_fingerprint=output_fingerprint,
            context_digest_relaxed=conversation_digest_without_tool_results(request_items),
            output_rewrite_key=output_rewrite_key,
        )
        previous = self.by_call_id.get(call_id)
        if previous is not None:
            if previous != node:
                raise ValueError(f"conflicting lineage record for model call {call_id}")
            return
        self.total_tokens += node.cum_len
        self.by_call_id[call_id] = node
        self._index_fingerprints(node, assistant_fingerprint(messages))
        self._index_tool_call_turn(call_id, list((messages or [])[node.context_len :]))
        if output_fingerprint:
            self.by_output_fingerprint.setdefault(output_fingerprint, []).append(call_id)


MODEL_SERVER_CHANGED_REASON = "model_server_changed"
# The root reason of a request that carries model turns when its lineage scope has made no call: the turns are
# input the caller supplied, such as another agent instance's transcript, not this lineage scope's earlier output.
FIRST_CALL_REASON = "first_call"


def resolve_within_lineage_scope(
    lineages: Mapping[LineageScopeKey, RolloutLineage],
    scope: LineageScopeKey,
    request_items: list[dict],
    *,
    rebase_on_output_match: bool = False,
) -> tuple[ParentResolutionStatus, LineageNode | None, str]:
    """Resolve a request's parent among its own lineage scope's calls only.

    A request whose only match was served by another model server for the same agent instance is a root
    with reason ``model_server_changed``: its context is the other server's output, which this server's
    tokens cannot continue.
    """
    lineage = lineages.get(scope) or RolloutLineage()
    status, node, reason = lineage.resolve_node(request_items, rebase_on_output_match=rebase_on_output_match)
    if status == ParentResolutionStatus.UNRESOLVED and reason == "no_match":
        for other, other_lineage in lineages.items():
            if same_agent_other_server(scope, other) and (
                other_lineage.resolve_node(request_items)[0] == ParentResolutionStatus.RESOLVED
            ):
                return ParentResolutionStatus.ROOT, None, MODEL_SERVER_CHANGED_REASON
    return status, node, reason


class LineageIndex:
    """Bound worker-local lineage by rollout and cumulative token counts.

    This index backs the single-worker fallback.
    Shared stores provide cross-worker visibility.
    Each rollout keeps one ``RolloutLineage`` per lineage scope (agent instance and model server), so parent search
    never crosses agent instances; the lineage scopes of a rollout count once against ``max_rollouts``.
    Eviction removes the oldest rollout with all its lineage scopes.
    An evicted parent leaves later continuations unresolved and the builder masks them.
    The only live rollout is never evicted.
    """

    def __init__(self, max_rollouts: int = 512, max_tokens: int = 8_000_000) -> None:
        self._max_rollouts = max_rollouts
        self._max_tokens = max_tokens
        self._rollouts: dict[str, dict[LineageScopeKey, RolloutLineage]] = {}

    def for_rollout(self, rollout_id: str, scope: LineageScopeKey = (None, None)) -> RolloutLineage:
        return self.lineage_scopes(rollout_id).setdefault(scope, RolloutLineage())

    def lineage_scopes(self, rollout_id: str) -> dict[LineageScopeKey, RolloutLineage]:
        """Every lineage scope's lineage of one rollout, creating the rollout if needed."""
        scopes = self._rollouts.get(rollout_id)
        if scopes is None:
            scopes = {}
            self._rollouts[rollout_id] = scopes
        self._evict()
        return scopes

    def _evict(self) -> None:
        # Check after every access because existing rollouts can grow.
        while self._rollouts and (len(self._rollouts) > self._max_rollouts or self.total_tokens > self._max_tokens):
            oldest = next(iter(self._rollouts))
            # Never evict the only rollout.
            if len(self._rollouts) == 1:
                return
            self._rollouts.pop(oldest)

    @property
    def total_tokens(self) -> int:
        return sum(lineage.total_tokens for scopes in self._rollouts.values() for lineage in scopes.values())

    def drop(self, rollout_id: str) -> None:
        """Release a rollout's lineage early.

        Gym's model server has no rollout-completion signal.
        An in-process framework can call this when it retires the records.
        """
        self._rollouts.pop(rollout_id, None)

    def clear(self) -> None:
        self._rollouts.clear()

    def __len__(self) -> int:
        return len(self._rollouts)


class InMemoryLineageStore:
    """Reference resolver for in-process framework backends and tests.

    Production wiring uses ``FileLineageStore`` when a token store exists.
    Its index is memory-only.
    Eviction or restart leaves affected continuations unresolved.
    It cannot tell an evicted rollout from a lineage scope that never called, so it does not root a
    lineage scope's first call with ``first_call``: a request that carries model turns it cannot match
    stays unresolved.
    That failure mode is safe but can mask otherwise usable rollouts.
    Multi-worker deployments require a shared ``LineageResolver``.
    The resolution index evicts rollouts under memory bounds, so this store
    cannot serve as an external-staging capture ledger (completeness would
    break); it remains for unit tests and single-worker development. Its
    ledger rows are kept in a separate unbounded map so ledger unit tests see
    file-store semantics.
    """

    def __init__(self, max_rollouts: int = 512, max_tokens: int = 8_000_000) -> None:
        self.index = LineageIndex(max_rollouts=max_rollouts, max_tokens=max_tokens)
        self._ledgers: dict[str, list[dict]] = {}
        self._retired: set[str] = set()
        self._started: set[str] = set()

    async def resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        *,
        identity: CallIdentity,
        rebase_on_output_match: bool = False,
    ) -> LineageResolution:
        scope = lineage_scope_key(identity)
        scopes = self.index.lineage_scopes(rollout_id)
        status, node, reason = resolve_within_lineage_scope(
            scopes, scope, request_items, rebase_on_output_match=rebase_on_output_match
        )
        if status == ParentResolutionStatus.REBASED:
            return node.rebased(reason)
        if status == ParentResolutionStatus.RESOLVED:
            return self.index.for_rollout(rollout_id, scope).resolve(request_items)
        return LineageResolution(status, reason=reason)

    async def put(self, entry: TokenEntry) -> None:
        """Publish one committed entry to the worker-local index."""
        self.index.for_rollout(entry.capture_key, entry_lineage_scope(entry)).add_entry(entry)

    def is_process_shared(self) -> bool:
        return False

    async def begin_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Register one unique call before dispatch; independent calls may overlap."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        _validate_call_intent(rows, model_call_id)
        rows.append(_intent_row(model_call_id, identity))

    async def refuse_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Settle an acknowledged refusal without erasing its audit record."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        row = _refusal_row(rows, model_call_id, identity)
        if row is not None:
            rows.append(row)

    async def close_admissions(self, rollout_id: str) -> dict:
        """Stop new calls idempotently; admitted calls may still commit."""
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        rows = self._ledgers.setdefault(rollout_id, [])
        if not any(row.get("admissions_closed") for row in rows):
            rows.append({"admissions_closed": True})
        return _manifest_from_rows(rollout_id, rows)

    async def record(self, commit: CaptureLedgerCommit) -> None:
        # Custody rows are token-free (mirrors FileLineageStore): the chain
        # hash covers continuity, so the index keeps tokens only for
        # lineage-only local-capture rows that inject prompt prefixes.
        record = commit.record
        if commit.capture_key in self._retired:
            _log_late_write_dropped(commit.capture_key, record.model_call_id, record.staging_key)
            return
        rows = self._ledgers.setdefault(commit.capture_key, [])
        row = {"model_call_id": record.model_call_id, **_custody_columns(record, commit.staging_chain)}
        if commit.alias_lookup_fingerprint:
            row["alias_lookup_fingerprint"] = commit.alias_lookup_fingerprint
            row["alias_lookup_context_digest"] = commit.alias_lookup_context_digest
        # Write-once per model call (CaptureLedger contract): an identical
        # replay is a no-op, any differing field is a conflict. Checked on the
        # full custody row, not just the columns the lineage index keeps.
        existing = next(
            (r for r in rows if r.get("model_call_id") == record.model_call_id and not r.get("intent")), None
        )
        if existing is not None:
            if existing != row:
                raise ValueError(f"conflicting lineage record for model call {record.model_call_id}")
            return
        if record.fingerprint_version == FINGERPRINT_VERSION:
            self.index.for_rollout(commit.capture_key, row_lineage_scope(row)).record(
                record.model_call_id,
                list(commit.request_items) + list(commit.response_items),
                [],
                record.cumulative_hash,
                context_len=len(commit.request_items),
                staging_key=record.staging_key,
                parent_staging_chain=list(commit.staging_chain),
                cum_len=record.cum_len,
                chain_hash=record.chain_hash,
                alias_lookup_fingerprint=commit.alias_lookup_fingerprint or "",
                alias_lookup_context_digest=commit.alias_lookup_context_digest or "",
                parent_call_id=record.parent_call_id,
                boundary_parent_call_id=record.boundary_parent_call_id,
                fingerprint_version=record.fingerprint_version,
            )
        rows.append(row)

    async def record_failure(
        self, capture_key: str, model_call_id: str, reason: str, *, identity: CallIdentity | None = None
    ) -> None:
        if capture_key in self._retired:
            _log_late_write_dropped(capture_key, model_call_id)
            return
        rows = self._ledgers.setdefault(capture_key, [])
        row = _failure_row(model_call_id, reason, identity)
        if not any(existing == row for existing in rows):
            rows.append(row)

    async def manifest(self, capture_key: str) -> dict:
        if capture_key in self._retired:
            raise RolloutRetiredError(f"rollout {capture_key} is retired")
        return _manifest_from_rows(capture_key, list(self._ledgers.get(capture_key) or []))

    async def has_rows(self, rollout_id: str, *, identity: CallIdentity) -> bool:
        scope = lineage_scope_key(identity)
        if _rows_of_lineage_scope(self._ledgers.get(rollout_id) or [], scope):
            return True
        if rollout_id in self._retired:
            raise RolloutRetiredError(f"rollout {rollout_id} is retired")
        return bool(self.index.lineage_scopes(rollout_id).get(scope, RolloutLineage()).by_call_id)

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        self._retired.update(capture_keys)
        return self._remove(capture_keys)

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        self._retired.difference_update(capture_keys)
        return self._remove(capture_keys)

    def _remove(self, capture_keys: list[str]) -> RolloutRemovalPayload:
        removed, absent = [], []
        for rollout_id in capture_keys:
            (removed if self._ledgers.pop(rollout_id, None) is not None else absent).append(rollout_id)
            self._started.discard(rollout_id)
            self.index.drop(rollout_id)
        return {"removed": removed, "absent": absent}

    def mark_started(self, rollout_id: str) -> None:
        """Record that a restored attempt has started; see ``FileLineageStore.mark_started``."""
        if rollout_id not in self._retired:
            self._started.add(rollout_id)

    async def delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Delete the rollouts no ``mark_started`` names; see ``FileLineageStore.delete_unstarted``."""
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return await self.delete([key for key in validate_capture_keys(capture_keys) if key not in self._started])

    async def close(self) -> None:
        self.index.clear()
        self._ledgers.clear()
        self._retired.clear()
        self._started.clear()


class IncrementalLineageStore:
    """Base class for lineage resolvers over any committed-entry backend.

    An external backend implements two hooks.
    It inherits Gym's matcher, bounded index, locking, and token materialization.
    Hash-for-hash agreement is the wire contract.
    The backend remains the source of truth when cache rows are evicted.
    A resolved match loads only the winning call's token chain.

    Required hooks:
      ``_fetch_new_entries(rollout_id, cursor)`` -> ``(items, new_cursor)`` where
        ``items`` is ``[(TokenEntry, ref), ...]`` in commit order since ``cursor``
        (``None`` means from the beginning) and ``ref`` is any handle that
        ``_load_entry`` can use later (byte offset, KV key, ...). Raise
        ``CursorReset`` when the cursor no longer describes the backend (file
        rotated, namespace recreated); the base refetches from the beginning.
      ``_load_entry(rollout_id, ref)`` -> ``TokenEntry`` for one committed record.

    Optional hooks:
      ``_load_entries(rollout_id, refs)`` — batch-load one parent chain
        (default: call ``_load_entry`` for each reference).
      ``_read_locked(rollout_id)`` — context manager held around fetch+resolve
        for backends with a read-lock discipline (default: no lock).
      ``is_process_shared()`` — default ``True``; an external backend exists to
        be shared, and the multi-worker startup check trusts this answer.
    """

    class CursorReset(Exception):
        """The stored cursor no longer describes the backend; refetch from scratch."""

    def __init__(self, *, max_cached_rollouts: int = 65536, max_cached_tokens: int = 8_000_000) -> None:
        import threading

        if max_cached_rollouts < 1:
            raise ValueError("max_cached_rollouts must be positive")
        if max_cached_tokens < 1:
            raise ValueError("max_cached_tokens must be positive")
        # (cursor, refs, lineages): one lineage per lineage scope (agent instance, model server), at index 2 for
        # diagnostics/tooling. A rollout's lineage scopes share one cache row, so they count once against the bound.
        self._cache: dict[str, tuple[Any, dict[str, Any], dict[LineageScopeKey, RolloutLineage]]] = {}
        self._max_cached_rollouts = max_cached_rollouts
        # Keep only the latest materialized parent for each rollout.
        # The global token bound avoids recreating full-record memory growth.
        self._materialized: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._materialized_tokens = 0
        self._max_cached_tokens = max_cached_tokens
        self._cache_guard = threading.Lock()
        # Fixed lock striping bounds synchronization metadata.
        # Hash collisions only serialize unrelated rollouts.
        self._rollout_locks = tuple(threading.Lock() for _ in range(256))

    # -- hooks ----------------------------------------------------------------
    def _fetch_new_entries(self, rollout_id: str, cursor: Any) -> tuple[list[tuple[TokenEntry, Any]], Any]:
        raise NotImplementedError

    def _load_entry(self, rollout_id: str, ref: Any) -> TokenEntry:
        raise NotImplementedError

    def _load_entries(self, rollout_id: str, refs: list[Any]) -> list[TokenEntry]:
        """Load several committed entries.

        Backends can override this hook to fetch a parent chain in one operation.
        """
        return [self._load_entry(rollout_id, ref) for ref in refs]

    def _read_locked(self, rollout_id: str):
        from contextlib import nullcontext

        return nullcontext()

    # -- shared machinery -----------------------------------------------------
    def _rollout_lock(self, rollout_id: str):
        return self._rollout_locks[hash(rollout_id) % len(self._rollout_locks)]

    def _cache_put(
        self, rollout_id: str, value: tuple[Any, dict[str, Any], dict[LineageScopeKey, RolloutLineage]]
    ) -> None:
        """Insert or touch a cache row with LRU semantics.

        Reinsert a touched row so dictionary order tracks recency.
        Eviction only requires a later backend refetch.
        """
        with self._cache_guard:
            self._cache.pop(rollout_id, None)
            self._cache[rollout_id] = value
            while len(self._cache) > self._max_cached_rollouts:
                oldest = next(iter(self._cache))
                if oldest == rollout_id:
                    break
                self._cache.pop(oldest)
                materialized = self._materialized.pop(oldest, None)
                if materialized is not None:
                    self._materialized_tokens -= len(materialized[1])

    def _cached_materialized(self, rollout_id: str) -> tuple[str, tuple[int, ...]] | None:
        with self._cache_guard:
            return self._materialized.get(rollout_id)

    def _remember_materialized(self, rollout_id: str, call_id: str, tokens: tuple[int, ...]) -> None:
        with self._cache_guard:
            previous = self._materialized.pop(rollout_id, None)
            if previous is not None:
                self._materialized_tokens -= len(previous[1])
            if len(tokens) > self._max_cached_tokens:
                return
            self._materialized[rollout_id] = (call_id, tokens)
            self._materialized_tokens += len(tokens)
            while self._materialized_tokens > self._max_cached_tokens:
                oldest = next(iter(self._materialized))
                evicted = self._materialized.pop(oldest)
                self._materialized_tokens -= len(evicted[1])

    def _refresh(self, rollout_id: str) -> tuple[dict[str, Any], dict[LineageScopeKey, RolloutLineage]]:
        with self._cache_guard:
            cached = self._cache.get(rollout_id)
        cursor, refs, lineages = cached if cached is not None else (None, {}, {})
        try:
            items, cursor = self._fetch_new_entries(rollout_id, cursor)
        except IncrementalLineageStore.CursorReset:
            refs, lineages = {}, {}
            items, cursor = self._fetch_new_entries(rollout_id, None)
        for entry, ref in items:
            refs[entry.model_call_id] = ref
            # Metadata-only: tokens stay in the backend behind ``ref``.
            lineages.setdefault(entry_lineage_scope(entry), RolloutLineage()).add_entry(
                entry, store_tokens=False, entry_offset=ref if isinstance(ref, int) else -1
            )
        self._cache_put(rollout_id, (cursor, refs, lineages))
        return refs, lineages

    def _materialize(
        self, rollout_id: str, node: LineageNode, refs: dict[str, Any], lineage: RolloutLineage
    ) -> tuple[int, ...]:
        """Load one RESOLVED parent's cumulative tokens from the backend.

        Read the chain in one batch and append each token segment once.
        Digest verification makes stale references fail closed.
        """
        from nemo_gym.models.token_capture.records import compute_digest

        # Metadata carries enough lineage to collect every backend reference before loading tokens.
        cached = self._cached_materialized(rollout_id)
        chain: list[LineageNode] = []
        seen: set[str] = set()
        current = node
        cached_tokens: tuple[int, ...] | None = None
        while True:
            if cached is not None and current.call_id == cached[0]:
                cached_tokens = cached[1]
                break
            if current.call_id in seen:
                raise ValueError(f"delta chain for {node.call_id} contains a cycle")
            if len(chain) >= 10_000:
                raise ValueError(f"delta chain for {node.call_id} exceeds sane depth")
            seen.add(current.call_id)
            chain.append(current)
            if not current.prompt_is_delta:
                break
            if not current.parent_call_id:
                raise ValueError(f"delta record {current.call_id} has no parent call id")
            parent = lineage.by_call_id.get(current.parent_call_id)
            if parent is None:
                raise ValueError(f"delta record {current.call_id} has no indexed parent")
            current = parent

        ordered_nodes = list(reversed(chain))
        missing_ref = next((item.call_id for item in ordered_nodes if item.call_id not in refs), None)
        if missing_ref is not None:
            raise ValueError(f"lineage node for {missing_ref} has no backend ref")
        entries = (
            self._load_entries(rollout_id, [refs[item.call_id] for item in ordered_nodes]) if ordered_nodes else []
        )

        tokens = list(cached_tokens or ())
        for expected, entry in zip(ordered_nodes, entries, strict=True):
            if entry.model_call_id != expected.call_id:
                raise ValueError(f"ref for {expected.call_id} points at {entry.model_call_id}")
            if entry.prompt_is_delta != expected.prompt_is_delta:
                raise ValueError(f"metadata for {expected.call_id} disagrees with its stored entry")
            tokens.extend(entry.prompt_token_ids)
            tokens.extend(entry.generation_token_ids)
        if node.digest and compute_digest(tokens) != node.digest:
            raise ValueError(f"materialized tokens for {node.call_id} fail their digest")
        materialized = tuple(tokens)
        self._remember_materialized(rollout_id, node.call_id, materialized)
        return materialized

    async def resolve(
        self,
        rollout_id: str,
        request_items: list[dict],
        *,
        identity: CallIdentity,
        rebase_on_output_match: bool = False,
    ) -> LineageResolution:
        return await asyncio.to_thread(
            self._resolve, rollout_id, request_items, lineage_scope_key(identity), rebase_on_output_match
        )

    def _resolve(
        self, rollout_id: str, request_items: list[dict], scope: LineageScopeKey, rebase_on_output_match: bool = False
    ) -> LineageResolution:
        return self._resolve_entries(rollout_id, request_items, scope, rebase_on_output_match)[0]

    def _resolve_entries(
        self, rollout_id: str, request_items: list[dict], scope: LineageScopeKey, rebase_on_output_match: bool = False
    ) -> tuple[LineageResolution, bool]:
        """Resolve among the lineage scope's committed entries; also return whether the lineage scope has any."""
        with self._rollout_lock(rollout_id), self._read_locked(rollout_id):
            refs, lineages = self._refresh(rollout_id)
            status, node, reason = resolve_within_lineage_scope(
                lineages, scope, request_items, rebase_on_output_match=rebase_on_output_match
            )
            if status == ParentResolutionStatus.REBASED:
                return node.rebased(reason), True
            if status != ParentResolutionStatus.RESOLVED:
                return LineageResolution(status, reason=reason), scope in lineages
            lineage = lineages[scope]
            tokens = (
                node.cum_tokens if node.cum_tokens is not None else self._materialize(rollout_id, node, refs, lineage)
            )
            return LineageResolution(
                ParentResolutionStatus.RESOLVED,
                reason=reason,
                match=LineageMatch(
                    model_call_id=node.call_id,
                    cumulative_token_ids=tuple(tokens),
                    digest=node.digest,
                ),
            ), True

    def is_process_shared(self) -> bool:
        return True

    async def close(self) -> None:
        with self._cache_guard:
            self._cache.clear()
            self._materialized.clear()
            self._materialized_tokens = 0


_LEDGER_SUFFIX = ".lineage.jsonl"
_STARTED_SUFFIX = ".lineage.started"
# Every per-attempt capture file but the lock, which every process touching the key must keep sharing.
_CAPTURE_FILE_SUFFIXES = (
    _LEDGER_SUFFIX,
    _STARTED_SUFFIX,
    ".lineage.retired",
    ".tokens.jsonl",
    ".tokens.state.json",
    ".tokens.intents",
    ".tokens.incomplete",
)


class FileLineageStore(IncrementalLineageStore):
    """Resolve lineage from the token JSONL committed by ``TokenCaptureStore``.

    The reference ``IncrementalLineageStore`` backend: cursor = (inode, offset),
    ref = byte offset, reads under the store's shared flock so a committed
    ``put`` is immediately visible.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_rollouts: int = 65536,
        max_cached_tokens: int = 8_000_000,
    ) -> None:
        from nemo_gym.models.token_capture.store import TokenCaptureStore

        super().__init__(max_cached_rollouts=max_cached_rollouts, max_cached_tokens=max_cached_tokens)
        self._store = TokenCaptureStore(root)
        # The capture-ledger rows live beside the token JSONL. Each worker
        # caches parsed rows through its last byte offset; locked appends
        # provide read-after-write visibility across workers.
        self._ledger_root = Path(root)
        self._ledger_root.mkdir(parents=True, exist_ok=True)
        self._ledger_cache: dict[str, tuple[int, int, list[dict]]] = {}

    def _read_locked(self, rollout_id: str):
        return self._store._locked(rollout_id, shared=True)

    def _fetch_new_entries(self, rollout_id: str, cursor: Any) -> tuple[list[tuple[TokenEntry, Any]], Any]:
        path = self._store.path_for(rollout_id)
        if not path.exists():
            if cursor is not None:
                raise IncrementalLineageStore.CursorReset
            return [], None
        file_stat = path.stat()
        inode, offset = cursor if cursor is not None else (file_stat.st_ino, 0)
        if inode != file_stat.st_ino or offset < 0 or offset > file_stat.st_size:
            raise IncrementalLineageStore.CursorReset
        items: list[tuple[TokenEntry, Any]] = []
        if offset < file_stat.st_size:
            with path.open("rb") as handle:
                handle.seek(offset)
                while True:
                    line_offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    payload = line.strip()
                    if not payload:
                        continue
                    items.append((TokenEntry.model_validate(orjson.loads(payload)), line_offset))
                offset = handle.tell()
        return items, (inode, offset)

    def _load_entry(self, rollout_id: str, ref: Any) -> TokenEntry:
        with self._store.path_for(rollout_id).open("rb") as handle:
            handle.seek(ref)
            return TokenEntry.model_validate(orjson.loads(handle.readline()))

    def _load_entries(self, rollout_id: str, refs: list[Any]) -> list[TokenEntry]:
        entries = []
        with self._store.path_for(rollout_id).open("rb") as handle:
            for ref in refs:
                handle.seek(ref)
                entries.append(TokenEntry.model_validate(orjson.loads(handle.readline())))
        return entries

    # --- CaptureLedger surface -------------------------------------------
    # External staging commits token-free custody rows through ``record``
    # instead of TokenEntry JSONL, so resolution falls back to those rows
    # when the incremental entry index has no match.

    def _ledger_path(self, rollout_id: str) -> Path:
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}{_LEDGER_SUFFIX}"

    def _retired_path(self, rollout_id: str) -> Path:
        # Present while the rollout is retired: its writes are discarded. ``delete`` removes it.
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}.lineage.retired"

    def _started_path(self, rollout_id: str) -> Path:
        # Present once a restored attempt has started on any server sharing this ledger.
        # Removed with the ledger, by retire and delete alike.
        from nemo_gym.models.token_capture.store import validate_rollout_id

        return self._ledger_root / f"{validate_rollout_id(rollout_id)}{_STARTED_SUFFIX}"

    def _is_retired(self, rollout_id: str) -> bool:
        # Call with the rollout's lock held, only when its ledger is empty or missing, or when the calling
        # lineage scope has no row in it. ``retire`` writes every marker before it removes any ledger, so a rollout
        # whose ledger still has rows was not retired when the ledger was read, or its retire is partway.
        # Skipping the check otherwise saves a metadata lookup on every captured call.
        return self._retired_path(rollout_id).exists()

    def _locked(self, rollout_id: str):
        # Ledger rows share the token store's per-rollout lock file. The two
        # record families are never both written for one rollout, so one lock
        # discipline covers both and no second lock file is minted.
        return self._store._locked(rollout_id)

    def _ledger_cache_pop(self, rollout_id: str) -> None:
        # Forget a rollout's cached rows and every lineage scope's cached lineage. Every removal goes through here, so
        # that a cache that also tracks its size (NVIDIA-NeMo/Gym#4268) stays consistent. Different rollouts are
        # removed concurrently from worker threads, so the dictionaries need the guard.
        with self._cache_guard:
            self._ledger_cache.pop(rollout_id, None)
            self._cache.pop(rollout_id, None)
            materialized = self._materialized.pop(rollout_id, None)
            if materialized is not None:
                self._materialized_tokens -= len(materialized[1])

    def _read(self, rollout_id: str) -> list[dict]:
        path = self._ledger_path(rollout_id)
        if not path.exists():
            self._ledger_cache.pop(rollout_id, None)
            return []
        file_stat = path.stat()
        inode, offset, cached = self._ledger_cache.get(rollout_id, (file_stat.st_ino, 0, []))
        if inode != file_stat.st_ino or offset < 0 or offset > file_stat.st_size:
            inode, offset, cached = file_stat.st_ino, 0, []
        if offset == file_stat.st_size:
            return cached

        records = list(cached)
        with path.open("rb") as handle:
            handle.seek(offset)
            for line in handle:
                payload = line.strip()
                if not payload:
                    continue
                record = json.loads(payload)
                if not isinstance(record, dict):
                    raise ValueError(f"lineage record for {rollout_id} is not an object")
                records.append(record)
            offset = handle.tell()
        self._ledger_cache[rollout_id] = (inode, offset, records)
        return records

    def _fsync_ledger_root(self) -> None:
        directory_fd = os.open(self._ledger_root, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _append(self, rollout_id: str, record: dict, records: list[dict]) -> None:
        path = self._ledger_path(rollout_id)
        created = not path.exists()
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        with path.open("ab") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            offset = handle.tell()
            inode = os.fstat(handle.fileno()).st_ino
        if created:
            self._fsync_ledger_root()
        records.append(record)
        self._ledger_cache[rollout_id] = (inode, offset, records)

    def _resolve(
        self, rollout_id: str, request_items: list[dict], scope: LineageScopeKey, rebase_on_output_match: bool = False
    ) -> LineageResolution:
        no_match = (ParentResolutionStatus.UNRESOLVED, "no_match")
        resolution, scope_has_entries = self._resolve_entries(rollout_id, request_items, scope)
        if (resolution.status, resolution.reason) != no_match and not (
            rebase_on_output_match and resolution.status == ParentResolutionStatus.ROOT
        ):
            return resolution
        resolution, scope_has_rows = self._resolve_row(rollout_id, request_items, scope, rebase_on_output_match)
        if (resolution.status, resolution.reason) != no_match or scope_has_entries or scope_has_rows:
            return resolution
        # A dispatched call leaves an intent in the token store, so a lineage scope with one has called before,
        # even when that call's entry was lost.
        intents = self._store._call_lines(self._store.intents_path_for(rollout_id))
        if any(row_lineage_scope(intent) == scope for intent in intents):
            return resolution
        # Nothing records a call of this lineage scope, so the model turns in the request are input.
        return LineageResolution(ParentResolutionStatus.ROOT, reason=FIRST_CALL_REASON)

    def _resolve_row(
        self, rollout_id: str, request_items: list[dict], scope: LineageScopeKey, rebase_on_output_match: bool = False
    ) -> tuple[LineageResolution, bool]:
        """Apply the shared matcher to versioned, token-free custody metadata.

        Also return whether the lineage scope may have called before: it has a ledger row, or the capture key
        is retired, in which case its rows and entries are gone and their absence shows nothing.

        Older ledgers lack ``tool_call_turn_fingerprint`` and remain strict-only:
        custody rows have no output items from which to reconstruct a safe key.
        ``_read`` refreshes appended rows, including their new optional column.

        With ``rebase_on_output_match`` the context-rewrite pass (rules A, B and C of the module
        docs) runs over the same rows, in commit order, which is rule B's recency order. Rows that
        predate ``context_digest_relaxed`` / ``output_rewrite_key`` never match rules A / C.
        """
        with self._locked(rollout_id):
            rows = self._read(rollout_id)
            records = {
                str(record["model_call_id"]): record
                for record in rows
                if record.get("fingerprint") and record.get("fingerprint_version") == FINGERPRINT_VERSION
            }
            scope_has_rows = (
                bool(_rows_of_lineage_scope(rows, scope))
                or self._is_retired(rollout_id)
                or bool(self._store._read_state(rollout_id).get("retired", False))
            )
        # Every model server of an episode writes this one ledger, so match only the request's own lineage scope.
        lineages: dict[LineageScopeKey, RolloutLineage] = {}
        for call_id, record in records.items():
            lineage = lineages.setdefault(row_lineage_scope(record), RolloutLineage())
            node = LineageNode(
                call_id=call_id,
                cum_tokens=None,
                cum_len=int(record.get("cum_len") or len(record.get("cumulative_token_ids") or ())),
                digest=str(record["digest"]),
                context_len=int(record["context_len"]),
                parent_call_id=record.get("parent_call_id"),
                boundary_parent_call_id=record.get("boundary_parent_call_id"),
                summary_key=record.get("summary_key", ""),
                mini_swe_summary_key=record.get("mini_swe_summary_key", ""),
                retained_tools_key=record.get("retained_tools_key", ""),
                context_digest=str(record["context_digest"]),
                alias_lookup_fingerprint=str(record.get("alias_lookup_fingerprint") or ""),
                alias_lookup_context_digest=str(record.get("alias_lookup_context_digest") or ""),
                output_fingerprint=str(record.get("output_fingerprint") or ""),
                context_digest_relaxed=str(record.get("context_digest_relaxed") or ""),
                output_rewrite_key=str(record.get("output_rewrite_key") or ""),
            )
            lineage.by_call_id[call_id] = node
            lineage._index_fingerprints(node, record["fingerprint"])
            if key := record.get("tool_call_turn_fingerprint"):
                lineage.by_tool_call_turn.setdefault(key, []).append(call_id)
            if output_fingerprint := record.get("output_fingerprint"):
                lineage.by_output_fingerprint.setdefault(output_fingerprint, []).append(call_id)
        status, node, reason = resolve_within_lineage_scope(
            lineages, scope, request_items, rebase_on_output_match=rebase_on_output_match
        )
        if status == ParentResolutionStatus.REBASED:
            return node.rebased(reason), True
        if status != ParentResolutionStatus.RESOLVED:
            return LineageResolution(status, reason=reason), scope_has_rows
        record = records[node.call_id]
        resolution = LineageResolution(
            status,
            reason=reason,
            match=LineageMatch(
                model_call_id=node.call_id,
                # Token-free custody rows omit the column; legacy rows keep it.
                cumulative_token_ids=tuple(int(token) for token in record.get("cumulative_token_ids") or ()),
                digest=node.digest,
                staging_chain=tuple(record.get("staging_chain") or []),
                prev_len=node.cum_len,
                chain_hash=str(record.get("chain_hash") or ""),
            ),
        )
        return resolution, True

    async def begin_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Register one unique call before dispatch; independent calls may overlap."""
        await asyncio.to_thread(self._begin_call, rollout_id, model_call_id, identity)

    def _begin_call(self, rollout_id: str, model_call_id: str, identity: CallIdentity | None = None) -> None:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            _validate_call_intent(rows, model_call_id)
            self._append(rollout_id, _intent_row(model_call_id, identity), rows)

    async def refuse_call(self, rollout_id: str, model_call_id: str, *, identity: CallIdentity | None = None) -> None:
        """Settle a worker-acknowledged refusal under the admission lock."""
        await asyncio.to_thread(self._refuse_call, rollout_id, model_call_id, identity)

    def _refuse_call(self, rollout_id: str, model_call_id: str, identity: CallIdentity | None = None) -> None:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            row = _refusal_row(rows, model_call_id, identity)
            if row is not None:
                self._append(rollout_id, row, rows)

    async def close_admissions(self, rollout_id: str) -> dict:
        """Close new admissions atomically with begin_call and return a snapshot."""
        return await asyncio.to_thread(self._close_admissions, rollout_id)

    def _close_admissions(self, rollout_id: str) -> dict:
        with self._locked(rollout_id):
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            rows = self._read(rollout_id)
            if not any(row.get("admissions_closed") for row in rows):
                self._append(rollout_id, {"admissions_closed": True}, rows)
            return _manifest_from_rows(rollout_id, rows)

    async def record(self, commit: CaptureLedgerCommit) -> None:
        await asyncio.to_thread(self._record, commit)

    def _record(self, commit: CaptureLedgerCommit) -> None:
        request_items = list(commit.request_items)
        model_call_id = commit.record.model_call_id
        # Custody rows are token-free: the chained ``chain_hash`` covers
        # continuity and the whole-sequence ``cumulative_hash`` is the row
        # digest, so no cumulative token array is stored.
        record = {
            "model_call_id": model_call_id,
            "fingerprint": assistant_fingerprint(request_items + list(commit.response_items)),
            "tool_call_turn_fingerprint": tool_call_turn_fingerprint(list(commit.response_items)),
            "context_len": len(request_items),
            "context_digest": conversation_digest(request_items),
            # Lineage-only columns for rules A and C of the context-rewrite pass; not custody columns.
            "context_digest_relaxed": conversation_digest_without_tool_results(request_items),
            "output_rewrite_key": tool_call_rewrite_key(list(commit.response_items)),
            "digest": commit.record.cumulative_hash,
            **_custody_columns(commit.record, commit.staging_chain),
        }
        if tools := retained_tools_key(list(commit.response_items)):
            record["retained_tools_key"] = tools
        if key := summary_key(request_items, commit.response_items):
            record["summary_key"] = key
        if key := mini_swe_summary_key(request_items, commit.response_items):
            record["mini_swe_summary_key"] = key
        if commit.alias_lookup_fingerprint:
            record["alias_lookup_fingerprint"] = commit.alias_lookup_fingerprint
            record["alias_lookup_context_digest"] = commit.alias_lookup_context_digest
        with self._locked(commit.capture_key):
            records = self._read(commit.capture_key)
            if not records and self._is_retired(commit.capture_key):
                _log_late_write_dropped(commit.capture_key, model_call_id, commit.record.staging_key)
                return
            matches = [
                existing
                for existing in records
                if existing.get("model_call_id") == model_call_id and not existing.get("intent")
            ]
            if matches:
                # A replay of a pre-column row remains a no-op. Without the original
                # output in that row, a reader cannot safely backfill its fallback key.
                existing = matches[0]
                comparable = {
                    key: value
                    for key, value in record.items()
                    if key in existing or key not in _LATER_LINEAGE_ONLY_COLUMNS
                }
                if existing != comparable:
                    raise ValueError(f"conflicting lineage record for model call {model_call_id}")
                return
            self._append(commit.capture_key, record, records)

    async def record_failure(
        self, capture_key: str, model_call_id: str, reason: str, *, identity: CallIdentity | None = None
    ) -> None:
        await asyncio.to_thread(self._record_failure, capture_key, model_call_id, reason, identity)

    def _record_failure(
        self, capture_key: str, model_call_id: str, reason: str, identity: CallIdentity | None = None
    ) -> None:
        # No fingerprint: ``_resolve_row`` filters on it, so a failure row can
        # never be returned as a parent. Idempotent for the identical reason.
        record = _failure_row(model_call_id, reason, identity)
        with self._locked(capture_key):
            records = self._read(capture_key)
            if not records and self._is_retired(capture_key):
                _log_late_write_dropped(capture_key, model_call_id)
                return
            if any(existing == record for existing in records):
                return
            self._append(capture_key, record, records)

    async def manifest(self, capture_key: str) -> dict:
        return await asyncio.to_thread(self._manifest, capture_key)

    def _manifest(self, capture_key: str) -> dict:
        # Do not mint a lock just to measure an unused rollout. An existing lock
        # may belong to a writer before its first row, so still wait for it below.
        if not self._ledger_path(capture_key).exists() and not self._store.lock_path_for(capture_key).exists():
            if self._is_retired(capture_key):
                raise RolloutRetiredError(f"rollout {capture_key} is retired")
            return _manifest_from_rows(capture_key, [])
        with self._locked(capture_key):
            rows = list(self._read(capture_key))
            if not rows and self._is_retired(capture_key):
                raise RolloutRetiredError(f"rollout {capture_key} is retired")
        return _manifest_from_rows(capture_key, rows)

    async def has_rows(self, rollout_id: str, *, identity: CallIdentity) -> bool:
        return await asyncio.to_thread(self._has_rows, rollout_id, lineage_scope_key(identity))

    def _has_rows(self, rollout_id: str, scope: LineageScopeKey) -> bool:
        with self._locked(rollout_id):
            if _rows_of_lineage_scope(self._read(rollout_id), scope):
                return True
            # ``retire`` writes the marker before it removes the ledger, so another lineage scope's rows may still be
            # here: a first call of this lineage scope must not be admitted onto a retired capture key.
            if self._is_retired(rollout_id):
                raise RolloutRetiredError(f"rollout {rollout_id} is retired")
            return False

    async def retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        return await asyncio.to_thread(self._retire, capture_keys)

    def _retire(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        capture_keys = validate_capture_keys(capture_keys)
        for capture_key in capture_keys:
            with self._locked(capture_key):
                fence = self._retired_path(capture_key)
                if not fence.exists():
                    fence.touch()
        # Make every fence durable before deleting any ledger, and before returning, so a crash leaves a fence.
        # That includes fences that already existed: an overlapping or crashed retire may have created them
        # without syncing. A retried batch writes nothing, but still syncs once.
        if capture_keys:
            self._fsync_ledger_root()
        return self._remove(capture_keys)

    async def delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        return await asyncio.to_thread(self._delete, capture_keys)

    def _delete(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return self._remove(validate_capture_keys(capture_keys), unretire=True)

    def mark_started(self, rollout_id: str) -> None:
        """Record, for every server sharing this ledger, that a restored attempt has started.

        A policy server marks a restored attempt before the attempt's first call there can write a row or be held,
        so ``delete_unstarted`` on another server leaves the attempt's ledger alone.
        A retired attempt is not marked: its calls are refused, and the marker would outlive its ledger.
        """
        with self._locked(rollout_id):
            if self._retired_path(rollout_id).exists():
                return
            # Not synced: other servers need the marker visible, which O_EXCL creation gives.
            # After a crash the next step is a restore,
            # which deletes started markers with the other stale capture files.
            # A change that keeps markers across a crash must sync the directory here again.
            try:
                os.close(os.open(self._started_path(rollout_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                return

    async def delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        """Delete, as ``delete`` does, the rollouts that no server has marked started.

        The check and the removal hold the rollout's lock, so a concurrent ``mark_started`` either comes first,
        and the ledger stays, or comes after the ledger is gone.
        """
        return await asyncio.to_thread(self._delete_unstarted, capture_keys)

    def _delete_unstarted(self, capture_keys: Sequence[str]) -> RolloutRemovalPayload:
        from nemo_gym.models.token_capture.store import validate_capture_keys

        return self._remove(validate_capture_keys(capture_keys), unretire=True, unless_started=True)

    def _remove(
        self, capture_keys: list[str], *, unretire: bool = False, unless_started: bool = False
    ) -> RolloutRemovalPayload:
        removed, absent = [], []
        changed = False
        for rollout_id in capture_keys:
            with self._locked(rollout_id):
                if not unretire and not self._retired_path(rollout_id).exists():
                    # A delete cleared the fence after this retire wrote it, and the rollout ID may already be
                    # in use again: its ledger now belongs to the new attempt, so leave it.
                    absent.append(rollout_id)
                    continue
                if unless_started and self._started_path(rollout_id).exists():
                    absent.append(rollout_id)
                    continue
                try:
                    self._started_path(rollout_id).unlink()
                    changed = True
                except FileNotFoundError:
                    pass
                try:
                    self._ledger_path(rollout_id).unlink()
                    removed.append(rollout_id)
                    changed = True
                except FileNotFoundError:
                    absent.append(rollout_id)
                if unretire:
                    try:
                        self._retired_path(rollout_id).unlink()
                        changed = True
                    except FileNotFoundError:
                        pass
                self._ledger_cache_pop(rollout_id)
        # A retire with nothing left to remove has already synced its fences. A delete always syncs a non-empty
        # batch: an overlapping delete may have removed the files without syncing yet, and a caller that reuses
        # the rollout ID must not see the old fence or ledger come back after a crash.
        if changed or (unretire and capture_keys):
            self._fsync_ledger_root()
        return {"removed": removed, "absent": absent}

    def export_rows(self, rollout_id: str) -> list[dict]:
        """Return every ledger row of ``rollout_id`` in commit order, for a checkpoint."""
        with self._locked(rollout_id):
            return list(self._read(rollout_id))

    def delete_calls(self, rollout_id: str, model_call_ids: Sequence[str]) -> int:
        """Delete every row of these calls from a live ledger and return how many rows were deleted.

        Any row with one of these call IDs goes: intent, failure or committed. A checkpoint uses this for calls
        that ended while admission was closed, before their response started; they leave an intent row and
        sometimes a failure row (``UNCOMMITTED_CALL_REASON``). The file is rewritten atomically under the rollout's
        lock; other rows keep their order.
        """
        drop = set(model_call_ids)
        with self._locked(rollout_id):
            rows = list(self._read(rollout_id))
            kept = [row for row in rows if row.get("model_call_id") not in drop]
            if len(kept) == len(rows):
                return 0
            path = self._ledger_path(rollout_id)
            payload = b"".join(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in kept)
            temporary = path.with_name(f".{path.name}.delete-calls")
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            self._ledger_cache_pop(rollout_id)
            return len(rows) - len(kept)

    def import_rows(self, rollout_id: str, rows: list[dict]) -> None:
        """Install checkpointed rows as the complete ledger of ``rollout_id``; see ``import_rows_many``."""
        self.import_rows_many({rollout_id: rows})

    def import_rows_many(self, ledgers: Mapping[str, list[dict]]) -> None:
        """Install several rollouts' ledgers from a checkpoint, then sync the directory once.

        Restore runs on a freshly started model server, so capture files already present for a target attempt,
        or for a later attempt of the same rollout,
        belong to executions that died after an earlier restore of the checkpoint.
        They are deleted first, retire fences included:
        a stale ledger would mix a dead execution's calls into the replacement's lineage,
        and a fence would silently discard the replacement's rows once the episode reached that attempt again.

        The ledgers are not synced one by one: the checkpoint they come from is the durable copy,
        and a crash during or after the import only means importing again.
        A later append to a ledger syncs its file.
        """
        present = {entry.name for entry in os.scandir(self._ledger_root)} if self._ledger_root.exists() else set()
        # Parsed once, so finding each restored rollout's later attempts costs a lookup, not a scan of the root.
        attempts = _attempts_by_rollout(present)
        stale = sorted({key for rollout_id in ledgers for key in [rollout_id, *_later_attempts(rollout_id, attempts)]})
        if stale:
            self._remove(stale, unretire=True)
            self._store.delete_now(stale)
            with self._cache_guard:
                for key in stale:
                    self._cache.pop(key, None)
                    materialized = self._materialized.pop(key, None)
                    if materialized is not None:
                        self._materialized_tokens -= len(materialized[1])
        for rollout_id, rows in ledgers.items():
            with self._locked(rollout_id):
                path = self._ledger_path(rollout_id)
                payload = b"".join(
                    json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n" for row in rows
                )
                temporary = path.with_name(f".{path.name}.import")
                with temporary.open("wb") as handle:
                    handle.write(payload)
                os.replace(temporary, path)
                self._ledger_cache_pop(rollout_id)
        if ledgers:
            self._fsync_ledger_root()


def _attempts_by_rollout(names: set[str]) -> dict[str, set[EpisodeId]]:
    """The episode attempts with capture files among ``names``, grouped by rollout."""
    attempts: dict[str, set[EpisodeId]] = {}
    for name in names:
        suffix = next((suffix for suffix in _CAPTURE_FILE_SUFFIXES if name.endswith(suffix)), None)
        if suffix is None:
            continue
        try:
            episode = EpisodeId.from_capture_key(name.removesuffix(suffix))
        except ValueError:
            continue
        attempts.setdefault(episode.rollout_id, set()).add(episode)
    return attempts


def _later_attempts(capture_key: str, attempts: dict[str, set[EpisodeId]]) -> list[str]:
    """Capture keys with files of the same rollout as ``capture_key`` and a later attempt."""
    episode = EpisodeId.from_capture_key(capture_key)
    return sorted(
        other.capture_key for other in attempts.get(episode.rollout_id, ()) if other.attempt > episode.attempt
    )
