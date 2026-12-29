# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adversarial receipt verification and metadata-only terminal-chain rebuild tests."""

from typing import Any

import pytest

from nemo_gym.models.token_capture.staging.digest import (
    EXTRAS_DIGEST_VERSION,
    STAGING_DIGEST_VERSION,
    STAGING_SCHEMA_VERSION,
    compute_chain_hash,
    compute_extras_digest,
    compute_staging_digest,
    hash_token_ids,
)
from nemo_gym.models.token_capture.staging.rebuild import (
    ReceiptVerificationError,
    verify_and_linearize,
)
from nemo_gym.models.token_capture.staging.records import (
    CallRecord,
    CaptureAdmission,
    RolloutReceipt,
    StagedCallBaseSnapshot,
)


def _snapshot(
    model_call_id: str,
    *,
    parent_call_id: str | None = None,
    prev_len: int = 0,
    token_ids: list[int],
    masks: list[float],
    logprobs: list[float],
    weight_version: int = 7,
    extras: dict[str, Any] | None = None,
    parent: StagedCallBaseSnapshot | None = None,
    prefix_token_ids: list[int] | None = None,
    chain_hash: str | None = None,
    cumulative_hash: str | None = None,
    rollout_id: str = "rollout-1",
) -> StagedCallBaseSnapshot:
    """Build a snapshot whose chain digests extend ``parent`` unless overridden.

    ``prefix_token_ids`` are the linearized tokens preceding this delta; they
    default to the parent's own delta (a two-level chain).
    """
    mode = "text" if parent_call_id is None else "token_in"
    if prefix_token_ids is None:
        prefix_token_ids = list(parent.token_ids_delta) if parent is not None else []
    if chain_hash is None:
        chain_hash = compute_chain_hash(parent.chain_hash if parent is not None else None, token_ids)
    if cumulative_hash is None:
        cumulative_hash = hash_token_ids(prefix_token_ids + token_ids)
    extras_digest = compute_extras_digest(extras)
    delta_len = len(token_ids)
    cum_len = prev_len + delta_len
    digest = compute_staging_digest(
        schema_version=STAGING_SCHEMA_VERSION,
        digest_version=STAGING_DIGEST_VERSION,
        extras_digest_version=EXTRAS_DIGEST_VERSION,
        capture_key=rollout_id,
        model_call_id=model_call_id,
        parent_call_id=parent_call_id,
        mode=mode,
        prev_len=prev_len,
        delta_len=delta_len,
        cum_len=cum_len,
        weight_version=weight_version,
        token_ids_delta=token_ids,
        token_mask_delta=masks,
        generation_log_probs_delta=logprobs,
        extras_digest=extras_digest,
        chain_hash=chain_hash,
        cumulative_hash=cumulative_hash,
    )
    return StagedCallBaseSnapshot(
        capture_key=rollout_id,
        model_call_id=model_call_id,
        parent_call_id=parent_call_id,
        mode=mode,
        prev_len=prev_len,
        delta_len=delta_len,
        cum_len=cum_len,
        weight_version=weight_version,
        digest=digest,
        token_ids_delta=token_ids,
        token_mask_delta=masks,
        generation_log_probs_delta=logprobs,
        extras_digest=extras_digest,
        chain_hash=chain_hash,
        cumulative_hash=cumulative_hash,
    )


def _manifest_row(
    snapshot: StagedCallBaseSnapshot,
    *,
    staging_key: str | None = None,
    source_capture_key: str | None = None,
) -> CallRecord:
    return CallRecord(
        source_capture_key=source_capture_key,
        model_call_id=snapshot.model_call_id,
        parent_call_id=snapshot.parent_call_id,
        prev_len=snapshot.prev_len,
        delta_len=snapshot.delta_len,
        cum_len=snapshot.cum_len,
        weight_version=snapshot.weight_version,
        digest=snapshot.digest,
        extras_digest=snapshot.extras_digest,
        staging_key=staging_key or f"row/{snapshot.model_call_id}",
        mode=snapshot.mode,
        chain_hash=snapshot.chain_hash,
        cumulative_hash=snapshot.cumulative_hash,
        response_id=f"chatcmpl-{snapshot.model_call_id}",
    )


def _receipt(
    snapshots: list[StagedCallBaseSnapshot],
    *,
    terminal: str,
    poisoned: bool = False,
) -> RolloutReceipt:
    return RolloutReceipt(
        capture_key="rollout-1",
        terminal_model_call_id=terminal,
        manifest=[_manifest_row(snapshot) for snapshot in snapshots],
        capture_poisoned=poisoned,
        terminal_selection="declared",
    )


def _branched() -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot]]:
    root = _snapshot(
        "root",
        token_ids=[10, 11, 12],
        masks=[0.0, 0.0, 1.0],
        logprobs=[0.0, 0.0, -0.1],
        weight_version=3,
    )
    main = _snapshot(
        "main",
        parent_call_id="root",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        weight_version=4,
        parent=root,
    )
    sibling = _snapshot(
        "sibling",
        parent_call_id="root",
        prev_len=3,
        token_ids=[30, 31, 32],
        masks=[0.0, 1.0, 1.0],
        logprobs=[0.0, -0.3, -0.4],
        weight_version=99,
        parent=root,
    )
    snapshots = [root, sibling, main]
    return _receipt(snapshots, terminal="main"), snapshots


def test_verify_and_linearize_selects_only_terminal_ancestry() -> None:
    receipt, snapshots = _branched()
    row = verify_and_linearize(receipt, snapshots)
    assert row.model_call_ids == ["root", "main"]
    assert row.token_ids == [10, 11, 12, 20, 21]
    assert row.token_mask == [0.0, 0.0, 1.0, 0.0, 1.0]
    assert row.logprobs == [0.0, 0.0, -0.1, 0.0, -0.2]
    assert row.prompt_len == 2
    assert row.weight_versions == [3, 4]
    assert row.link_spans == [("root", 2, 1), ("main", 1, 1)]
    assert [(span.start, span.end) for span in row.weight_version_spans] == [(0, 3), (3, 5)]


def test_verification_is_retry_safe_and_deterministic() -> None:
    receipt, snapshots = _branched()
    assert verify_and_linearize(receipt, snapshots) == verify_and_linearize(receipt, snapshots)


def test_the_linearized_row_reports_the_terminal_finish_reason() -> None:
    # Only the terminal row decides the rebuilt response's verdict: the root's ``length`` stop did
    # not end the chain, because the terminal call extended it. A manifest written before the
    # column existed reports no reason.
    receipt, snapshots = _branched()
    rows = {row.model_call_id: row for row in receipt.manifest}

    def with_reasons(root: str | None, main: str | None) -> RolloutReceipt:
        manifest = [
            rows["root"].model_copy(update={"finish_reason": root}),
            rows["sibling"],
            rows["main"].model_copy(update={"finish_reason": main}),
        ]
        return receipt.model_copy(update={"manifest": manifest})

    complete = verify_and_linearize(with_reasons("length", "stop"), snapshots)
    assert (complete.terminal_finish_reason, complete.incomplete_reason) == ("stop", None)
    cut = verify_and_linearize(with_reasons("stop", "length"), snapshots)
    assert (cut.terminal_finish_reason, cut.incomplete_reason) == ("length", "max_output_tokens")
    filtered = verify_and_linearize(with_reasons("stop", "content_filter"), snapshots)
    assert (filtered.terminal_finish_reason, filtered.incomplete_reason) == ("content_filter", "content_filter")
    unstated = verify_and_linearize(receipt, snapshots)
    assert (unstated.terminal_finish_reason, unstated.incomplete_reason) == (None, None)


def test_extras_commitments_cover_the_selected_chain_in_order() -> None:
    receipt, snapshots = _branched()
    row = verify_and_linearize(receipt, snapshots)
    assert [commitment.model_call_id for commitment in row.extras_commitments] == ["root", "main"]
    committed = {record.model_call_id: record for record in receipt.manifest}
    for commitment in row.extras_commitments:
        assert commitment.extras_digest == committed[commitment.model_call_id].extras_digest
        assert commitment.extras_digest_version == EXTRAS_DIGEST_VERSION


def test_committed_extras_verify_and_corrupt_extras_fail_at_point_of_use() -> None:
    """The verifier never reads extras; consumers verify them via commitments."""
    extras = {"routed_experts": [[[1, 2]], [[3, 4]], [[5, 6]]], "note": "x"}
    root = _snapshot(
        "root",
        token_ids=[10, 11, 12],
        masks=[0.0, 0.0, 1.0],
        logprobs=[0.0, 0.0, -0.1],
        extras=extras,
    )
    receipt = _receipt([root], terminal="root")
    row = verify_and_linearize(receipt, [root])
    (commitment,) = row.extras_commitments
    assert compute_extras_digest(extras) == commitment.extras_digest
    corrupted = {**extras, "routed_experts": [[[9, 9]]] * 3}
    assert compute_extras_digest(corrupted) != commitment.extras_digest


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("token_ids_delta", [999, 11, 12], "corrupt_digest"),
        ("token_mask_delta", [0.0, 1.0, 1.0], "corrupt_digest"),
        ("generation_log_probs_delta", [0.0, 0.0, -9.0], "corrupt_digest"),
        ("weight_version", 8, "wrong_weight_version"),
        ("parent_call_id", "other", "wrong_parent_call_id"),
        ("prev_len", 1, "wrong_prev_len"),
        ("cum_len", 99, "wrong_cum_len"),
        ("mode", "token_in", "wrong_mode"),
        ("capture_key", "rollout-2", "wrong_rollout"),
        ("model_call_id", "other", "snapshot_identity_mismatch"),
        ("digest", "0" * 64, "wrong_digest"),
        ("extras_digest", "0" * 64, "wrong_extras_digest"),
        ("chain_hash", "0" * 64, "wrong_chain_hash"),
        ("cumulative_hash", "0" * 64, "wrong_cumulative_hash"),
        ("schema_version", 999, "wrong_schema_version"),
        ("digest_version", 999, "wrong_digest_version"),
        ("extras_digest_version", 999, "wrong_extras_digest_version"),
    ],
)
def test_snapshot_mutation_is_rejected(field: str, value: Any, code: str) -> None:
    receipt, snapshots = _branched()
    snapshots = [snapshots[0].model_copy(update={field: value}), *snapshots[1:]]
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(receipt, snapshots)
    assert error.value.code == code


@pytest.mark.parametrize(
    ("snapshots_transform", "code"),
    [
        (lambda rows: rows[:-1], "row_count_mismatch"),
        (lambda rows: rows + [rows[0]], "row_count_mismatch"),
        (lambda rows: [rows[0], rows[0], rows[2]], "duplicate_snapshot"),
    ],
)
def test_missing_extra_and_duplicate_rows_are_rejected(snapshots_transform: Any, code: str) -> None:
    receipt, snapshots = _branched()
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(receipt, snapshots_transform(snapshots))
    assert error.value.code == code


def test_snapshot_order_binds_manifest_keys_to_identities() -> None:
    receipt, snapshots = _branched()
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(receipt, list(reversed(snapshots)))
    assert error.value.code == "snapshot_order_mismatch"


def test_non_base_snapshot_values_are_rejected() -> None:
    receipt, snapshots = _branched()
    with pytest.raises(TypeError):
        verify_and_linearize(receipt, [snapshots[0].model_dump(), *snapshots[1:]])  # type: ignore[list-item]


def test_poisoned_failed_and_unsupported_receipts_are_rejected() -> None:
    receipt, snapshots = _branched()
    poisoned = receipt.model_copy(update={"capture_poisoned": True})
    failed = receipt.model_copy(update={"failure_reason": "stage failed"})
    unsupported = receipt.model_copy(update={"schema_version": 999})
    bad_digest_version = receipt.model_copy(update={"digest_version": 999})
    bad_extras_version = receipt.model_copy(update={"extras_digest_version": 999})
    for candidate, code in (
        (poisoned, "capture_poisoned"),
        (failed, "rollout_failed"),
        (unsupported, "unsupported_schema"),
        (bad_digest_version, "unsupported_digest"),
        (bad_extras_version, "unsupported_extras_digest"),
    ):
        with pytest.raises(ReceiptVerificationError) as error:
            verify_and_linearize(candidate, snapshots)
        assert error.value.code == code


def test_missing_terminal_and_wrong_parent_length_are_rejected() -> None:
    receipt, snapshots = _branched()
    no_terminal = receipt.model_copy(update={"terminal_model_call_id": None})
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(no_terminal, snapshots)
    assert error.value.code == "missing_terminal"

    bad_snapshot = _snapshot(
        "main",
        parent_call_id="root",
        prev_len=2,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        weight_version=4,
        parent=snapshots[0],
    )
    bad_main = _manifest_row(
        bad_snapshot,
        staging_key=receipt.manifest[2].staging_key,
    )
    wrong_length = receipt.model_copy(update={"manifest": [receipt.manifest[0], receipt.manifest[1], bad_main]})
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(wrong_length, [snapshots[0], snapshots[1], bad_snapshot])
    assert error.value.code == "parent_length_mismatch"


def test_missing_parent_and_empty_generation_are_rejected() -> None:
    orphan = _snapshot("orphan", parent_call_id="ghost", prev_len=3, token_ids=[40], masks=[1.0], logprobs=[-0.5])
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(_receipt([orphan], terminal="orphan"), [orphan])
    assert error.value.code == "missing_parent"

    allcarry = _snapshot("root", token_ids=[10, 11], masks=[0.0, 0.0], logprobs=[0.0, 0.0])
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(_receipt([allcarry], terminal="root"), [allcarry])
    assert error.value.code == "empty_generation"


def test_out_of_order_mask_is_rejected() -> None:
    shuffled = _snapshot("root", token_ids=[10, 11, 12], masks=[1.0, 0.0, 1.0], logprobs=[-0.1, 0.0, -0.2])
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(_receipt([shuffled], terminal="root"), [shuffled])
    assert error.value.code == "invalid_mask_order"


def _chained_pair() -> tuple[StagedCallBaseSnapshot, StagedCallBaseSnapshot]:
    root = _snapshot(
        "root",
        token_ids=[10, 11, 12],
        masks=[0.0, 0.0, 1.0],
        logprobs=[0.0, 0.0, -0.1],
    )
    child = _snapshot(
        "child",
        parent_call_id="root",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        parent=root,
    )
    assert root.chain_hash == compute_chain_hash(None, [10, 11, 12])
    assert child.chain_hash == compute_chain_hash(root.chain_hash, [20, 21])
    assert child.cumulative_hash == hash_token_ids([10, 11, 12, 20, 21])
    return root, child


def test_chained_receipt_verifies_and_linearizes() -> None:
    root, child = _chained_pair()
    row = verify_and_linearize(_receipt([root, child], terminal="child"), [root, child])
    assert row.token_ids == [10, 11, 12, 20, 21]


def test_broken_chain_link_is_rejected() -> None:
    root, child = _chained_pair()
    # A child whose declared chain hash does not extend the actual root delta.
    wrong_chain = compute_chain_hash(compute_chain_hash(None, [99]), [20, 21])
    bad_child = _snapshot(
        "child",
        parent_call_id="root",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        chain_hash=wrong_chain,
        cumulative_hash=child.cumulative_hash,
    )
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(_receipt([root, bad_child], terminal="child"), [root, bad_child])
    assert error.value.code == "chain_hash_mismatch"


def test_terminal_cumulative_hash_mismatch_is_rejected() -> None:
    root, child = _chained_pair()
    bad_child = _snapshot(
        "child",
        parent_call_id="root",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        chain_hash=child.chain_hash,
        cumulative_hash=hash_token_ids([10, 11, 12, 20, 99]),
    )
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize(_receipt([root, bad_child], terminal="child"), [root, bad_child])
    assert error.value.code == "cumulative_hash_mismatch"


def test_chain_digests_are_required_on_staged_rows() -> None:
    root = _snapshot("root", token_ids=[10, 11], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    for field in ("chain_hash", "cumulative_hash"):
        with pytest.raises(ValueError):
            StagedCallBaseSnapshot(**{**root.model_dump(), field: None})
        with pytest.raises(ValueError):
            CallRecord(**{**_manifest_row(root).model_dump(), field: None})


def test_base_snapshot_validates_strictly_without_extras_bytes() -> None:
    snapshot = _snapshot("root", token_ids=[10, 11], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    assert snapshot.staging_key == "rollout-1/root"
    # The base model forbids extras entirely; payload bytes never reach it.
    with pytest.raises(ValueError):
        StagedCallBaseSnapshot(**{**snapshot.model_dump(), "extras": {"routed_experts": []}})
    # A tampered token column fails digest recomputation at construction.
    with pytest.raises(ValueError):
        StagedCallBaseSnapshot(**{**snapshot.model_dump(), "token_ids_delta": [99, 11]})


def _restored_pair(source_capture_key: str | None) -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot]]:
    """A restored attempt whose root call was staged before the checkpoint, under attempt 0's key."""
    root = _snapshot(
        "root",
        token_ids=[10, 11, 12],
        masks=[0.0, 0.0, 1.0],
        logprobs=[0.0, 0.0, -0.1],
        rollout_id="rollout-1",
    )
    child = _snapshot(
        "child",
        parent_call_id="root",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.2],
        parent=root,
        rollout_id="rollout-1-a1",
    )
    receipt = RolloutReceipt(
        capture_key="rollout-1-a1",
        terminal_model_call_id="child",
        manifest=[_manifest_row(root, source_capture_key=source_capture_key), _manifest_row(child)],
        terminal_selection="declared",
    )
    return receipt, [root, child]


def test_restored_receipt_verifies_calls_staged_by_an_earlier_attempt() -> None:
    receipt, snapshots = _restored_pair(source_capture_key="rollout-1")

    row = verify_and_linearize(receipt, snapshots)

    assert row.rollout_id == "rollout-1-a1"
    assert row.token_ids == [10, 11, 12, 20, 21]


def test_a_carried_over_call_without_its_capture_key_is_rejected() -> None:
    receipt, snapshots = _restored_pair(source_capture_key=None)

    with pytest.raises(ReceiptVerificationError) as raised:
        verify_and_linearize(receipt, snapshots)
    assert raised.value.code == "wrong_rollout"


@pytest.mark.parametrize("source_capture_key", ["rollout-2", "rollout-1-a2"])
def test_a_capture_key_outside_the_restore_lineage_is_rejected(source_capture_key: str) -> None:
    """Only an earlier attempt of the same rollout may contribute calls to a receipt."""
    receipt, snapshots = _restored_pair(source_capture_key=source_capture_key)

    with pytest.raises(ReceiptVerificationError) as raised:
        verify_and_linearize(receipt, snapshots)
    assert raised.value.code == "foreign_capture_key"


def test_a_finish_reason_disagreement_in_the_attribution_trail_withholds_the_verdict() -> None:
    """Identical retries are one delivered chain but can record different finish reasons.

    When attribution could not single one of them out, it names the smallest call id and appends
    ``finish_reason_disagreement`` to the trail; the rebuild must then give no verdict instead of
    one that flips with the naming, as the local capture path does.
    """
    root = _snapshot("root", token_ids=[10, 11, 12], masks=[0.0, 0.0, 1.0], logprobs=[0.0, 0.0, -0.1])
    twins = {
        name: _snapshot(
            name,
            parent_call_id="root",
            prev_len=3,
            token_ids=[20, 21],
            masks=[0.0, 1.0],
            logprobs=[0.0, -0.2],
            parent=root,
        )
        for name in ("main", "twin")
    }
    snapshots = [root, twins["main"], twins["twin"]]
    finish_reasons = {"main": "length", "twin": "stop"}

    def receipt_for(terminal: str, trail: str | None) -> RolloutReceipt:
        receipt = _receipt(snapshots, terminal=terminal)
        manifest = [
            row.model_copy(update={"finish_reason": finish_reasons.get(row.model_call_id)}) for row in receipt.manifest
        ]
        return receipt.model_copy(
            update={"manifest": manifest, "terminal_selection": "content", "terminal_attribution_reason": trail}
        )

    # Without the token the named row decides, so the verdict follows the call-id order.
    assert verify_and_linearize(receipt_for("main", "corroborated_by=content"), snapshots).incomplete_reason == (
        "max_output_tokens"
    )
    assert verify_and_linearize(receipt_for("twin", "corroborated_by=content"), snapshots).incomplete_reason is None
    # With it the verdict is withheld whichever twin the receipt names; the recorded reason stays reported.
    for terminal in ("main", "twin"):
        row = verify_and_linearize(
            receipt_for(terminal, "corroborated_by=content,finish_reason_disagreement"), snapshots
        )
        assert row.finish_reason_resolved is False
        assert row.terminal_finish_reason == finish_reasons[terminal]
        assert row.incomplete_reason is None
    # A receipt without a trail, from a framework that records none, resolves as before.
    assert verify_and_linearize(receipt_for("main", None), snapshots).finish_reason_resolved is True


# ---------------------------------------------------------------------------
# Forest linearization: one row per chain (compaction segments, subagents).
# ---------------------------------------------------------------------------

from dataclasses import replace  # noqa: E402

from nemo_gym.models.token_capture.staging import rebuild as rebuild_module  # noqa: E402
from nemo_gym.models.token_capture.staging.rebuild import (  # noqa: E402
    LinearizedRollout,
    SkippedChain,
    verify_and_linearize_all,
)


def _forest_receipt(
    snapshots: list[StagedCallBaseSnapshot],
    *,
    terminal: str,
    boundaries: dict[str, str] | None = None,
    admitted_at: dict[str, float] | None = None,
    summary_tails: dict[str, str | None] | None = None,
) -> RolloutReceipt:
    """Receipt over a multi-root manifest with optional rewrite boundaries and admission stamps."""
    boundaries = boundaries or {}
    admitted_at = admitted_at or {}
    manifest = []
    for snapshot in snapshots:
        base = _manifest_row(snapshot).model_dump()
        base["boundary_parent_call_id"] = boundaries.get(snapshot.model_call_id)
        base["admitted_at"] = admitted_at.get(snapshot.model_call_id)
        if summary_tails and snapshot.model_call_id in summary_tails:
            base["root_reason"] = "summary_rebase"
            base["retained_tail_call_id"] = summary_tails[snapshot.model_call_id]
        manifest.append(CallRecord(**base))
    return RolloutReceipt(
        capture_key="rollout-1",
        terminal_model_call_id=terminal,
        manifest=manifest,
        terminal_selection="heuristic",
    )


def _chain_snapshots(prefix: str, deltas: list[tuple[list[int], list[float]]]) -> list[StagedCallBaseSnapshot]:
    """Build a linear chain ``<prefix>0 -> <prefix>1 -> ...`` with correct chain/cumulative digests."""
    rows: list[StagedCallBaseSnapshot] = []
    seen: list[int] = []
    parent: StagedCallBaseSnapshot | None = None
    for index, (token_ids, masks) in enumerate(deltas):
        rows.append(
            _snapshot(
                f"{prefix}{index}",
                parent_call_id=parent.model_call_id if parent is not None else None,
                prev_len=len(seen),
                token_ids=token_ids,
                masks=masks,
                logprobs=[-0.01 * (i + 1) if m else 0.0 for i, m in enumerate(masks)],
                weight_version=10 + index,
                parent=parent,
                prefix_token_ids=list(seen),
            )
        )
        seen.extend(token_ids)
        parent = rows[-1]
    return rows


def _placement_free(row) -> Any:
    """Drop the forest-placement fields so a chain row compares to its single-chain rebuild."""
    return replace(row, chain_index=0, chain_kind="terminal", segment_index=0)


def _single_chain(snapshots: list[StagedCallBaseSnapshot], receipt: RolloutReceipt):
    """``verify_and_linearize`` over just this chain's manifest rows (boundary kept)."""
    ids = {snapshot.model_call_id for snapshot in snapshots}
    manifest = [record for record in receipt.manifest if record.model_call_id in ids]
    sub = RolloutReceipt(
        capture_key="rollout-1",
        terminal_model_call_id=snapshots[-1].model_call_id,
        manifest=manifest,
        terminal_selection="declared",
    )
    return verify_and_linearize(sub, snapshots)


def _two_segment_compaction() -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot], list, list]:
    """R0 -> A -> S1 (summary), then R1[boundary=S1] -> B -> T (terminal)."""
    first = _chain_snapshots("r", [([10, 11, 12], [0.0, 0.0, 1.0]), ([20, 21], [0.0, 1.0]), ([30, 31], [0.0, 1.0])])
    second = _chain_snapshots("s", [([40, 41, 42], [0.0, 0.0, 1.0]), ([50, 51], [0.0, 1.0]), ([60, 61], [0.0, 1.0])])
    snapshots = first + second
    receipt = _forest_receipt(
        snapshots,
        terminal="s2",
        boundaries={"s0": "r2"},
        admitted_at={"r0": 100.0, "r1": 101.0, "r2": 102.0, "s0": 103.0, "s1": 104.0, "s2": 105.0},
    )
    return receipt, snapshots, first, second


def test_all_two_segment_compaction_yields_segment_and_terminal_rows() -> None:
    receipt, snapshots, first, second = _two_segment_compaction()
    result = verify_and_linearize_all(receipt, snapshots)
    assert isinstance(result, LinearizedRollout)
    assert result.skipped == []
    assert result.num_roots == 2
    assert result.num_boundary_roots == 1
    assert [row.chain_kind for row in result.rows] == ["terminal", "compaction_segment"]
    assert [row.chain_index for row in result.rows] == [0, 1]
    assert [row.segment_index for row in result.rows] == [1, 0]
    assert [row.terminal_model_call_id for row in result.rows] == ["s2", "r2"]
    assert [row.boundary_parent_call_id for row in result.rows] == ["r2", None]
    assert result.terminal is result.rows[0]

    terminal_row, segment_row = result.rows
    assert terminal_row.model_call_ids == ["s0", "s1", "s2"]
    assert segment_row.model_call_ids == ["r0", "r1", "r2"]
    # Each chain row is byte-for-byte the single-chain linearization of that chain.
    assert _placement_free(terminal_row) == _single_chain(second, receipt)
    assert _placement_free(segment_row) == _single_chain(first, receipt)
    assert segment_row.token_ids == [10, 11, 12, 20, 21, 30, 31]
    assert segment_row.token_mask == [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    assert segment_row.prompt_len == 2
    assert segment_row.link_spans == [("r0", 2, 1), ("r1", 1, 1), ("r2", 1, 1)]
    assert terminal_row.token_ids == [40, 41, 42, 50, 51, 60, 61]
    assert terminal_row.prompt_len == 2
    # The terminal row is what verify_and_linearize returns for the whole receipt.
    assert _placement_free(terminal_row) == verify_and_linearize(receipt, snapshots)


def test_all_is_deterministic_and_verifies_every_chain() -> None:
    receipt, snapshots, _, _ = _two_segment_compaction()
    assert verify_and_linearize_all(receipt, snapshots) == verify_and_linearize_all(receipt, snapshots)
    # A broken link on the *non-terminal* segment skips that segment with its code; the canonical row survives.
    bad_r1 = _snapshot(
        "r1",
        parent_call_id="r0",
        prev_len=3,
        token_ids=[20, 21],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.02],
        weight_version=11,
        chain_hash=compute_chain_hash(compute_chain_hash(None, [99]), [20, 21]),
        cumulative_hash=snapshots[1].cumulative_hash,
    )
    corrupted = [snapshots[0], bad_r1, *snapshots[2:]]
    bad_receipt = receipt.model_copy(
        update={
            "manifest": [
                CallRecord(**{**record.model_dump(), "chain_hash": bad_r1.chain_hash, "digest": bad_r1.digest})
                if record.model_call_id == "r1"
                else record
                for record in receipt.manifest
            ]
        }
    )
    # The terminal chain alone still verifies ...
    assert verify_and_linearize(bad_receipt, corrupted).model_call_ids == ["s0", "s1", "s2"]
    # ... and the forest walk keeps it while reporting the inconsistent segment.
    result = verify_and_linearize_all(bad_receipt, corrupted)
    assert [row.terminal_model_call_id for row in result.rows] == ["s2"]
    assert result.skipped == [SkippedChain(root_call_id="r0", reason="chain_hash_mismatch")]
    # The same break on the *terminal* chain stays fatal.
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(bad_receipt.model_copy(update={"terminal_model_call_id": "r2"}), corrupted)
    assert error.value.code == "chain_hash_mismatch"


def test_all_subagent_root_is_a_subagent_row() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([20, 21], [0.0, 1.0])])
    sub = _chain_snapshots("u", [([70, 71, 72], [0.0, 0.0, 1.0]), ([80], [1.0])])
    snapshots = main + sub
    receipt = _forest_receipt(
        snapshots,
        terminal="m1",
        admitted_at={"m0": 100.0, "u0": 100.5, "u1": 100.7, "m1": 101.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == []
    assert result.num_roots == 2
    assert result.num_boundary_roots == 0
    assert [(row.chain_kind, row.segment_index, row.boundary_parent_call_id) for row in result.rows] == [
        ("terminal", 0, None),
        ("subagent", 0, None),
    ]
    assert result.rows[1].model_call_ids == ["u0", "u1"]
    assert result.rows[1].token_ids == [70, 71, 72, 80]
    assert result.rows[1].token_mask == [0.0, 0.0, 1.0, 1.0]
    assert result.rows[1].prompt_len == 2
    assert _placement_free(result.rows[1]) == _single_chain(sub, receipt)


def test_all_ambiguous_secondary_fork_is_skipped_and_terminal_still_delivered() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([20, 21], [0.0, 1.0])])
    fork_root = _snapshot("u0", token_ids=[70, 71], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    fork_a = _snapshot(
        "u1a", parent_call_id="u0", prev_len=2, token_ids=[80], masks=[1.0], logprobs=[-0.2], parent=fork_root
    )
    fork_b = _snapshot(
        "u1b", parent_call_id="u0", prev_len=2, token_ids=[81], masks=[1.0], logprobs=[-0.3], parent=fork_root
    )
    snapshots = main + [fork_root, fork_a, fork_b]
    receipt = _forest_receipt(snapshots, terminal="m1", admitted_at={"m0": 100.0, "u0": 100.5})
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == [SkippedChain(root_call_id="u0", reason="ambiguous_leaf")]
    assert len(result.rows) == 1
    assert result.rows[0].chain_kind == "terminal"
    assert result.rows[0].model_call_ids == ["m0", "m1"]
    assert result.num_roots == 2


def test_all_abandoned_retry_beside_a_boundary_named_leaf_is_eliminated() -> None:
    """A retry sibling of the summary call is childless; the summary is 'extended' via the boundary."""
    first = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([20, 21], [0.0, 1.0])])
    retry = _snapshot(
        "r1-retry",
        parent_call_id="r0",
        prev_len=2,
        token_ids=[22, 23],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.5],
        parent=first[0],
    )
    second = _chain_snapshots("s", [([40, 41], [0.0, 1.0]), ([50], [1.0])])
    snapshots = first + [retry] + second
    receipt = _forest_receipt(
        snapshots,
        terminal="s1",
        boundaries={"s0": "r1"},
        admitted_at={"r0": 100.0, "r1": 101.0, "r1-retry": 101.5, "s0": 102.0, "s1": 103.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == []
    assert [row.model_call_ids for row in result.rows] == [["s0", "s1"], ["r0", "r1"]]
    assert [row.chain_kind for row in result.rows] == ["terminal", "compaction_segment"]


def test_all_three_segments_are_numbered_along_the_boundary_sequence() -> None:
    seg0 = _chain_snapshots("a", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    seg1 = _chain_snapshots("b", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    seg2 = _chain_snapshots("c", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    snapshots = seg0 + seg1 + seg2
    receipt = _forest_receipt(
        snapshots,
        terminal="c1",
        boundaries={"b0": "a1", "c0": "b1"},
        admitted_at={"a0": 1.0, "a1": 2.0, "b0": 3.0, "b1": 4.0, "c0": 5.0, "c1": 6.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == []
    assert result.num_roots == 3
    assert result.num_boundary_roots == 2
    assert [row.terminal_model_call_id for row in result.rows] == ["c1", "a1", "b1"]
    assert [row.chain_kind for row in result.rows] == ["terminal", "compaction_segment", "compaction_segment"]
    assert [row.segment_index for row in result.rows] == [2, 0, 1]
    assert [row.chain_index for row in result.rows] == [0, 1, 2]
    assert [row.boundary_parent_call_id for row in result.rows] == ["b1", None, "a1"]
    for row, chain in zip(result.rows, (seg2, seg0, seg1)):
        assert _placement_free(row) == _single_chain(chain, receipt)


def test_all_secondary_rows_follow_admission_order_with_unstamped_roots_last() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0])])
    late = _chain_snapshots("x", [([20, 21], [0.0, 1.0])])
    early = _chain_snapshots("y", [([30, 31], [0.0, 1.0])])
    unstamped = _chain_snapshots("z", [([40, 41], [0.0, 1.0])])
    snapshots = main + unstamped + late + early
    receipt = _forest_receipt(snapshots, terminal="m0", admitted_at={"m0": 50.0, "x0": 300.0, "y0": 200.0})
    result = verify_and_linearize_all(receipt, snapshots)
    assert [row.terminal_model_call_id for row in result.rows] == ["m0", "y0", "x0", "z0"]
    assert [row.chain_index for row in result.rows] == [0, 1, 2, 3]
    assert {row.chain_kind for row in result.rows[1:]} == {"subagent"}


def test_all_on_a_single_chain_matches_verify_and_linearize_exactly() -> None:
    receipt, snapshots = _branched()  # one root; the dead sibling is a branch, not a root
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == []
    assert result.num_roots == 1
    assert result.num_boundary_roots == 0
    assert len(result.rows) == 1
    assert result.rows[0] == verify_and_linearize(receipt, snapshots)
    single = result.rows[0]
    assert (single.terminal_model_call_id, single.chain_index, single.chain_kind, single.segment_index) == (
        "main",
        0,
        "terminal",
        0,
    )
    assert single.boundary_parent_call_id is None


def test_all_reports_receipt_level_failures_like_verify_and_linearize() -> None:
    receipt, snapshots = _branched()
    for candidate, code in (
        (receipt.model_copy(update={"capture_poisoned": True}), "capture_poisoned"),
        (receipt.model_copy(update={"terminal_model_call_id": None}), "missing_terminal"),
    ):
        with pytest.raises(ReceiptVerificationError) as error:
            verify_and_linearize_all(candidate, snapshots)
        assert error.value.code == code
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(receipt, snapshots[:-1])
    assert error.value.code == "row_count_mismatch"


def test_all_skips_a_secondary_chain_without_generated_tokens_but_fails_the_terminal(monkeypatch) -> None:
    """``empty_training_row`` is only reachable past the per-call carry check; stub that check."""
    original = rebuild_module._carry_boundary

    def lenient(snapshot):
        if not any(snapshot.token_mask_delta):
            return len(snapshot.token_mask_delta)
        return original(snapshot)

    monkeypatch.setattr(rebuild_module, "_carry_boundary", lenient)
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0])])
    silent = _chain_snapshots("u", [([20, 21], [0.0, 0.0])])
    snapshots = main + silent
    receipt = _forest_receipt(snapshots, terminal="m0", admitted_at={"m0": 1.0, "u0": 2.0})
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == [SkippedChain(root_call_id="u0", reason="empty_training_row")]
    assert [row.terminal_model_call_id for row in result.rows] == ["m0"]

    # The terminal chain keeps today's hard error.
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(_forest_receipt(snapshots, terminal="u0"), snapshots)
    assert error.value.code == "empty_training_row"


def test_verify_and_linearize_row_carries_default_placement_fields() -> None:
    receipt, snapshots, _, _ = _two_segment_compaction()
    row = verify_and_linearize(receipt, snapshots)
    assert row.terminal_model_call_id == "s2"
    assert row.chain_index == 0
    assert row.chain_kind == "terminal"
    assert row.segment_index == 0
    assert row.boundary_parent_call_id == "r2"
    assert row.call_ids == row.model_call_ids


# ---------------------------------------------------------------------------
# Forest shapes: three roots per compaction, elimination, kinds and ordering.
# ---------------------------------------------------------------------------

from nemo_gym.models.token_capture.staging.rebuild import (  # noqa: E402
    CHAIN_KIND_COMPACTION_SEGMENT,
    CHAIN_KIND_COMPACTION_SUMMARY,
    CHAIN_KIND_SUBAGENT,
    CHAIN_KIND_TERMINAL,
    CHAIN_KINDS,
    SKIP_ABANDONED_ROOT,
    SKIP_AMBIGUOUS_LEAF,
)
from nemo_gym.models.token_capture.staging.terminal import TerminalSelection, select_terminal_call  # noqa: E402


SEGMENT = CHAIN_KIND_COMPACTION_SEGMENT
SUMMARY = CHAIN_KIND_COMPACTION_SUMMARY
SUBAGENT = CHAIN_KIND_SUBAGENT
TERMINAL = CHAIN_KIND_TERMINAL


def _rows(result: LinearizedRollout) -> list[tuple]:
    """``(terminal call, kind, segment_index, boundary parent, chain_index)`` per row."""
    return [
        (row.terminal_model_call_id, row.chain_kind, row.segment_index, row.boundary_parent_call_id, row.chain_index)
        for row in result.rows
    ]


def _assert_rows_equal_single(result: LinearizedRollout, chains: list[list[StagedCallBaseSnapshot]], receipt) -> None:
    """Every secondary row equals the single-chain rebuild of its (root-to-leaf ordered) chain."""
    by_leaf = {chain[-1].model_call_id: chain for chain in chains}
    for row in result.rows[1:]:
        chain = by_leaf[row.terminal_model_call_id]
        assert _placement_free(row) == _single_chain(chain, receipt), row.terminal_model_call_id
        assert row.chain_kind in CHAIN_KINDS


def _three_root_compaction(
    *, tail_calls: int = 0, post_calls: int = 2
) -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot], list, list, list]:
    """Stock OpenCode compaction as the lineage admits it.

    chain0 ``r0 -> r1 -> r2`` (+ ``tail_calls`` retained-tail calls), the summary
    call ``s0`` as its own root rebased onto the last head call ``r2``, and the
    post-compaction chain ``t0[boundary=s0] -> ...`` (``post_calls`` == 0 is the
    cap case: the summary call is the terminal).
    """
    head = [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13], [1.0])]
    tail = [([14 + offset], [1.0]) for offset in range(tail_calls)]
    chain0 = _chain_snapshots("r", head + tail)
    summary = _chain_snapshots("s", [([20, 21, 22], [0.0, 0.0, 1.0])])
    post_deltas = [([30, 31], [0.0, 1.0])] + [([32 + offset], [1.0]) for offset in range(post_calls - 1)]
    post = _chain_snapshots("t", post_deltas)
    post = post if post_calls else []
    snapshots = chain0 + summary + post
    boundaries = {"s0": "r2"}
    terminal = "s0"
    if post:
        boundaries["t0"] = "s0"
        terminal = post[-1].model_call_id
    receipt = _forest_receipt(
        snapshots, terminal=terminal, boundaries=boundaries, admitted_at={"r0": 100.0, "s0": 110.0, "t0": 120.0}
    )
    return receipt, snapshots, chain0, summary, post


def test_three_root_compaction_yields_segment_summary_and_terminal_rows() -> None:
    receipt, snapshots, chain0, summary, post = _three_root_compaction()
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("t1", TERMINAL, 2, "s0", 0), ("r2", SEGMENT, 0, None, 1), ("s0", SUMMARY, 1, "r2", 2)]
    assert result.skipped == []
    assert (result.num_roots, result.num_boundary_roots) == (3, 2)
    summary_row = result.rows[2]
    assert summary_row.model_call_ids == ["s0"]
    assert summary_row.token_mask == [0.0, 0.0, 1.0]  # the summary's generation is trained in its own row
    assert summary_row.link_spans == [("s0", 2, 1)]
    _assert_rows_equal_single(result, [chain0, summary, post], receipt)
    assert _placement_free(result.rows[0]) == verify_and_linearize(receipt, snapshots)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")


def test_three_root_compaction_with_a_retained_tail_keeps_the_tail_in_segment_zero() -> None:
    # Stock OpenCode keeps a tail of recent turns out of the summary input: the
    # summary is rebased onto r2 while chain0 continues r2 -> r3 -> r4.
    receipt, snapshots, chain0, summary, post = _three_root_compaction(tail_calls=2)
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("t1", TERMINAL, 2, "s0", 0), ("r4", SEGMENT, 0, None, 1), ("s0", SUMMARY, 1, "r2", 2)]
    assert result.rows[1].model_call_ids == ["r0", "r1", "r2", "r3", "r4"]
    assert result.skipped == []
    _assert_rows_equal_single(result, [chain0, summary, post], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")


def test_two_compactions_number_five_roots_along_the_terminal_sequence() -> None:
    a = _chain_snapshots("a", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    b = _chain_snapshots("b", [([20, 21], [0.0, 1.0])])  # summary 1
    c = _chain_snapshots("c", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    d = _chain_snapshots("d", [([40, 41], [0.0, 1.0])])  # summary 2
    e = _chain_snapshots("e", [([50, 51], [0.0, 1.0]), ([52], [1.0])])
    snapshots = a + b + c + d + e
    receipt = _forest_receipt(
        snapshots,
        terminal="e1",
        boundaries={"b0": "a1", "c0": "b0", "d0": "c1", "e0": "d0"},
        admitted_at={"a0": 100.0, "b0": 110.0, "c0": 120.0, "d0": 130.0, "e0": 140.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("e1", TERMINAL, 4, "d0", 0),
        ("a1", SEGMENT, 0, None, 1),
        ("b0", SUMMARY, 1, "a1", 2),
        ("c1", SEGMENT, 2, "b0", 3),
        ("d0", SUMMARY, 3, "c1", 4),
    ]
    assert result.skipped == []
    assert (result.num_roots, result.num_boundary_roots) == (5, 4)
    _assert_rows_equal_single(result, [a, b, c, d], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("e1", "selected")


def test_compaction_plus_subagent_orders_the_sequence_before_the_subagent() -> None:
    receipt, snapshots, chain0, summary, post = _three_root_compaction()
    sub = _chain_snapshots("u", [([70, 71], [0.0, 1.0]), ([72], [1.0])])
    snapshots = snapshots + sub
    receipt = _forest_receipt(
        snapshots,
        terminal="t1",
        boundaries={"s0": "r2", "t0": "s0"},
        admitted_at={"r0": 100.0, "u0": 105.0, "s0": 110.0, "t0": 120.0},  # subagent admitted before the summary
    )
    result = verify_and_linearize_all(receipt, snapshots)
    # Terminal, then the terminal's own sequence in segment order, then other roots: a cap keeps the segments.
    assert _rows(result) == [
        ("t1", TERMINAL, 2, "s0", 0),
        ("r2", SEGMENT, 0, None, 1),
        ("s0", SUMMARY, 1, "r2", 2),
        ("u1", SUBAGENT, 0, None, 3),
    ]
    _assert_rows_equal_single(result, [chain0, summary, post, sub], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")


def test_subagent_that_compacted_is_subagent_on_every_half() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    sub0 = _chain_snapshots("u", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    sub_summary = _chain_snapshots("w", [([40, 41], [0.0, 1.0])])
    sub1 = _chain_snapshots("v", [([50, 51], [0.0, 1.0]), ([52], [1.0])])
    snapshots = main + sub0 + sub_summary + sub1
    receipt = _forest_receipt(
        snapshots,
        terminal="m1",
        boundaries={"w0": "u1", "v0": "w0"},
        admitted_at={"m0": 100.0, "u0": 101.0, "w0": 105.0, "v0": 106.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("m1", TERMINAL, 0, None, 0),
        ("u1", SUBAGENT, 0, None, 1),
        ("w0", SUBAGENT, 0, "u1", 2),
        ("v1", SUBAGENT, 0, "w0", 3),
    ]
    assert result.skipped == []
    assert (result.num_roots, result.num_boundary_roots) == (4, 2)
    _assert_rows_equal_single(result, [sub0, sub_summary, sub1], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("m1", "selected")


def test_main_and_subagent_both_compacted_keep_kinds_apart() -> None:
    main0 = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13, 14], [0.0, 1.0])])  # r2 = summary
    main1 = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])  # s0[boundary=r2] -> s1 terminal
    sub0 = _chain_snapshots("u", [([30, 31], [0.0, 1.0]), ([32], [1.0])])  # u1 = subagent summary
    sub1 = _chain_snapshots("v", [([40, 41], [0.0, 1.0]), ([42], [1.0])])  # v0[boundary=u1]
    snapshots = main0 + main1 + sub0 + sub1
    receipt = _forest_receipt(
        snapshots,
        terminal="s1",
        boundaries={"s0": "r2", "v0": "u1"},
        admitted_at={"r0": 100.0, "u0": 101.0, "v0": 105.0, "s0": 110.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("s1", TERMINAL, 1, "r2", 0),
        ("r2", SEGMENT, 0, None, 1),
        ("u1", SUBAGENT, 0, None, 2),
        ("v1", SUBAGENT, 0, "u1", 3),
    ]
    _assert_rows_equal_single(result, [main0, sub0, sub1], receipt)
    assert (result.num_roots, result.num_boundary_roots) == (4, 2)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("s1", "selected")


def test_dead_rebased_retry_under_the_same_boundary_is_abandoned() -> None:
    receipt, snapshots, chain0, summary, post = _three_root_compaction()
    dead = _chain_snapshots("d", [([30, 31], [0.0, 1.0])])  # d0[boundary=s0], childless: retried after commit
    snapshots = chain0 + summary + dead + post
    receipt = _forest_receipt(
        snapshots,
        terminal="t1",
        boundaries={"s0": "r2", "d0": "s0", "t0": "s0"},
        admitted_at={"r0": 100.0, "s0": 110.0, "d0": 115.0, "t0": 120.0},
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("t1", TERMINAL, 2, "s0", 0), ("r2", SEGMENT, 0, None, 1), ("s0", SUMMARY, 1, "r2", 2)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]
    assert result.num_roots == 4


def test_dead_rebased_retry_is_abandoned_in_the_two_root_shape_too() -> None:
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])  # r1 = summary (token child)
    dead = _chain_snapshots("d", [([20, 21], [0.0, 1.0])])
    live = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    snapshots = main + dead + live
    receipt = _forest_receipt(
        snapshots,
        terminal="s1",
        boundaries={"d0": "r1", "s0": "r1"},
        admitted_at={"r0": 100.0, "d0": 105.0, "s0": 106.0},
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection("s1", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s1", TERMINAL, 1, "r1", 0), ("r1", SEGMENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]
    # Same when the live attempt is a single call that a witness declared terminal (heuristic: ambiguous).
    live_single = _chain_snapshots("s", [([20, 21], [0.0, 1.0])])
    snapshots = main + dead + live_single
    receipt = _forest_receipt(
        snapshots,
        terminal="s0",
        boundaries={"d0": "r1", "s0": "r1"},
        admitted_at={"r0": 100.0, "d0": 105.0, "s0": 106.0},
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection(None, "ambiguous_terminal")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s0", TERMINAL, 1, "r1", 0), ("r1", SEGMENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]


def test_abandoned_first_call_retry_is_not_published() -> None:
    dead = _chain_snapshots("d", [([10, 11], [0.0, 1.0])])
    live = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    snapshots = dead + live
    receipt = _forest_receipt(snapshots, terminal="r1", admitted_at={"d0": 50.0, "r0": 100.0})
    assert select_terminal_call(receipt.manifest) == TerminalSelection("r1", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]


def test_identical_retry_of_a_published_chain_is_collapsed() -> None:
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    d = _chain_snapshots("d", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    s = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])  # byte-identical to d
    snapshots = main + d + s
    receipt = _forest_receipt(
        snapshots,
        terminal="s1",
        boundaries={"d0": "r1", "s0": "r1"},
        admitted_at={"r0": 100.0, "d0": 105.0, "s0": 106.0},
    )
    # Both extended: the token-free heuristic is ambiguous; the content witness names one of them.
    assert select_terminal_call(receipt.manifest) == TerminalSelection(None, "ambiguous_terminal")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s1", TERMINAL, 1, "r1", 0), ("r1", SEGMENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]  # the same tokens are not trained twice


def test_retry_fork_at_the_rebased_summary_call_keeps_the_continued_attempt() -> None:
    chain0 = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    first = _chain_snapshots("s", [([20, 21], [0.0, 1.0])])  # summary attempt the client never saw
    second = _chain_snapshots("x", [([20, 23], [0.0, 1.0])])  # retried summary, continued by the session
    post = _chain_snapshots("t", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    snapshots = chain0 + first + second + post
    receipt = _forest_receipt(
        snapshots,
        terminal="t1",
        boundaries={"s0": "r1", "x0": "r1", "t0": "x0"},
        admitted_at={"r0": 100.0, "s0": 110.0, "x0": 111.0, "t0": 120.0},
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("t1", TERMINAL, 2, "x0", 0), ("r1", SEGMENT, 0, None, 1), ("x0", SUMMARY, 1, "r1", 2)]
    assert result.skipped == [SkippedChain("s0", SKIP_ABANDONED_ROOT)]
    # Without any continuation (cap case after a retried summary) the heuristic cannot pick: both childless.
    capped = _forest_receipt(
        chain0 + first + second,
        terminal="x0",
        boundaries={"s0": "r1", "x0": "r1"},
        admitted_at={"r0": 100.0, "s0": 110.0, "x0": 111.0},
    )
    assert select_terminal_call(capped.manifest) == TerminalSelection(None, "ambiguous_terminal")
    result = verify_and_linearize_all(capped, chain0 + first + second)  # a witness named x0
    assert _rows(result) == [("x0", TERMINAL, 1, "r1", 0), ("r1", SEGMENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("s0", SKIP_ABANDONED_ROOT)]


def test_retry_fork_at_the_token_child_summary_call() -> None:
    main0 = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13, 14], [0.0, 1.0])])
    retry = _snapshot(
        "r2x",
        parent_call_id="r1",
        prev_len=3,
        token_ids=[15, 16],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.5],
        parent=main0[1],
        prefix_token_ids=[10, 11, 12],
    )
    main1 = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    snapshots = main0 + [retry] + main1
    receipt = _forest_receipt(
        snapshots, terminal="s1", boundaries={"s0": "r2"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s1", TERMINAL, 1, "r2", 0), ("r2", SEGMENT, 0, None, 1)]
    assert result.skipped == []
    # The boundary naming the retry instead makes r2x the live summary and r2 the dead sibling.
    receipt2 = _forest_receipt(
        snapshots, terminal="s1", boundaries={"s0": "r2x"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    assert _rows(verify_and_linearize_all(receipt2, snapshots)) == [
        ("s1", TERMINAL, 1, "r2x", 0),
        ("r2x", SEGMENT, 0, None, 1),
    ]
    # No boundary at all (no rebase) with a witnessed terminal r2: one row; the heuristic alone is ambiguous.
    receipt3 = _forest_receipt(main0 + [retry], terminal="r2", admitted_at={"r0": 100.0})
    assert _rows(verify_and_linearize_all(receipt3, main0 + [retry])) == [("r2", TERMINAL, 0, None, 0)]
    assert select_terminal_call(receipt3.manifest) == TerminalSelection(None, "ambiguous_terminal")


def test_retry_fork_at_the_terminal_main_versus_secondary() -> None:
    main0 = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    main1 = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    fork = _snapshot(
        "s1x", parent_call_id="s0", prev_len=2, token_ids=[23], masks=[1.0], logprobs=[-0.9], parent=main1[0]
    )
    snapshots = main0 + main1 + [fork]
    receipt = _forest_receipt(
        snapshots, terminal="s1", boundaries={"s0": "r1"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    # A declared terminal makes the fork irrelevant to the terminal chain ...
    assert _rows(verify_and_linearize_all(receipt, snapshots)) == [
        ("s1", TERMINAL, 1, "r1", 0),
        ("r1", SEGMENT, 0, None, 1),
    ]
    # ... while the token-free heuristic stays ambiguous.
    assert select_terminal_call(receipt.manifest) == TerminalSelection(None, "ambiguous_terminal")
    # The same fork on a secondary (subagent) chain skips that chain only.
    sub = _chain_snapshots("u", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    sub_fork = _snapshot(
        "u1x", parent_call_id="u0", prev_len=2, token_ids=[33], masks=[1.0], logprobs=[-0.9], parent=sub[0]
    )
    snapshots2 = main0 + sub + [sub_fork]
    receipt2 = _forest_receipt(snapshots2, terminal="r1", admitted_at={"r0": 100.0, "u0": 105.0})
    result = verify_and_linearize_all(receipt2, snapshots2)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("u0", SKIP_AMBIGUOUS_LEAF)]


def test_rebased_root_whose_boundary_parent_is_on_a_skipped_tree_is_a_subagent_row() -> None:
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    u0 = _snapshot("u0", token_ids=[30, 31], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    u1a = _snapshot("u1a", parent_call_id="u0", prev_len=2, token_ids=[32], masks=[1.0], logprobs=[-0.1], parent=u0)
    u1b = _snapshot("u1b", parent_call_id="u0", prev_len=2, token_ids=[33], masks=[1.0], logprobs=[-0.1], parent=u0)
    u2a = _snapshot(
        "u2a",
        parent_call_id="u1a",
        prev_len=3,
        token_ids=[34],
        masks=[1.0],
        logprobs=[-0.1],
        parent=u1a,
        prefix_token_ids=[30, 31, 32],
    )
    u2b = _snapshot(
        "u2b",
        parent_call_id="u1b",
        prev_len=3,
        token_ids=[35],
        masks=[1.0],
        logprobs=[-0.1],
        parent=u1b,
        prefix_token_ids=[30, 31, 33],
    )
    v = _chain_snapshots("v", [([40, 41], [0.0, 1.0]), ([42], [1.0])])
    snapshots = main + [u0, u1a, u1b, u2a, u2b] + v
    receipt = _forest_receipt(
        snapshots, terminal="r1", boundaries={"v0": "u2a"}, admitted_at={"r0": 100.0, "u0": 101.0, "v0": 105.0}
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == [SkippedChain("u0", SKIP_AMBIGUOUS_LEAF)]
    # Off the terminal's sequence: a subagent row (segment numbering is only kept along the terminal's sequence).
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0), ("v1", SUBAGENT, 0, "u2a", 1)]


def test_three_old_shape_compactions_with_an_interleaved_subagent_order_segments_first() -> None:
    a = _chain_snapshots("a", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    u = _chain_snapshots("u", [([50, 51], [0.0, 1.0]), ([52], [1.0])])
    b = _chain_snapshots("b", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    c = _chain_snapshots("c", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    d = _chain_snapshots("d", [([40, 41], [0.0, 1.0]), ([42], [1.0])])
    snapshots = a + u + b + c + d
    receipt = _forest_receipt(
        snapshots,
        terminal="d1",
        boundaries={"b0": "a1", "c0": "b1", "d0": "c1"},
        admitted_at={"a0": 100.0, "u0": 101.0, "b0": 110.0, "c0": 120.0, "d0": 130.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("d1", TERMINAL, 3, "c1", 0),
        ("a1", SEGMENT, 0, None, 1),
        ("b1", SEGMENT, 1, "a1", 2),
        ("c1", SEGMENT, 2, "b1", 3),
        ("u1", SUBAGENT, 0, None, 4),
    ]
    _assert_rows_equal_single(result, [a, u, b, c], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("d1", "selected")
    # A consumer cap of 1 + 3 extras keeps every segment of the terminal's sequence and drops the subagent.
    assert [row.terminal_model_call_id for row in result.rows[:4]] == ["d1", "a1", "b1", "c1"]


def test_cap_case_terminal_is_the_summary_call() -> None:
    # Three-root shape, the proxy refused the next rewrite: the summary call is the last call and the terminal.
    receipt, snapshots, chain0, summary, _ = _three_root_compaction(post_calls=0)
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s0", TERMINAL, 1, "r2", 0), ("r2", SEGMENT, 0, None, 1)]
    assert result.rows[0].model_call_ids == ["s0"]
    assert result.rows[0].token_mask == [0.0, 0.0, 1.0]  # the summary's generation is trained as the terminal row
    assert result.skipped == []
    _assert_rows_equal_single(result, [chain0], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("s0", "selected")
    # With a retained tail the summary still wins the walk: the rewrite supersedes the tail.
    receipt, snapshots, chain0, summary, _ = _three_root_compaction(post_calls=0, tail_calls=2)
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("s0", TERMINAL, 1, "r2", 0), ("r4", SEGMENT, 0, None, 1)]
    assert select_terminal_call(receipt.manifest) == TerminalSelection("s0", "selected")
    # Old (token-child) shape: the summary call is the leaf of the only chain.
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13, 14], [0.0, 1.0])])
    receipt = _forest_receipt(main, terminal="r2", admitted_at={"r0": 100.0})
    result = verify_and_linearize_all(receipt, main)
    assert _rows(result) == [("r2", TERMINAL, 0, None, 0)]
    assert result.rows[0].token_mask == [0.0, 1.0, 1.0, 0.0, 1.0]
    assert result.rows[0].link_spans[-1] == ("r2", 1, 1)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("r2", "selected")


def test_token_child_summary_beside_a_retained_tail_is_the_segment_leaf() -> None:
    # Short tool outputs: the summary request verifies as a plain continuation of the last head call c1,
    # so the summary is a token child of c1 next to the retained tail c2. The rewrite supersedes the tail.
    chain = _chain_snapshots("c", [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13], [1.0])])
    summary = _snapshot(
        "sm",
        parent_call_id="c1",
        prev_len=3,
        token_ids=[40, 41],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.1],
        parent=chain[1],
        prefix_token_ids=[10, 11, 12],
    )
    post = _chain_snapshots("t", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    snapshots = chain + [summary] + post
    receipt = _forest_receipt(
        snapshots, terminal="t1", boundaries={"t0": "sm"}, admitted_at={"c0": 100.0, "sm": 110.0, "t0": 120.0}
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("t1", TERMINAL, 1, "sm", 0), ("sm", SEGMENT, 0, None, 1)]
    assert result.rows[1].model_call_ids == ["c0", "c1", "sm"]  # the tail call c2 is a dead branch
    assert result.skipped == []
    _assert_rows_equal_single(result, [chain[:2] + [summary]], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")


def _summary_forks() -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot]]:
    """Two summaries fork from a shared prefix. The next request carries both the summary and the tail."""
    first = _chain_snapshots("a", [([1, 2], [0.0, 1.0]), ([11, 12], [0.0, 1.0]), ([13, 14], [0.0, 1.0])])
    middle = _chain_snapshots("b", [([52, 12, 14, 22], [0.0, 0.0, 0.0, 1.0]), ([31, 32], [0.0, 1.0])])
    last = _chain_snapshots("c", [([62, 32, 42], [0.0, 0.0, 1.0])])
    snapshots = []
    for index, chain in enumerate([first, middle]):
        snapshots.extend(chain)
        head = chain[0]
        snapshots.append(
            _snapshot(
                f"summary{index}",
                parent_call_id=head.model_call_id,
                parent=head,
                prev_len=head.cum_len,
                token_ids=[51 + 10 * index, 52 + 10 * index],
                masks=[0.0, 1.0],
                logprobs=[0.0, -0.25],
            )
        )
    snapshots.extend(last)
    receipt = _forest_receipt(
        snapshots,
        terminal="c0",
        boundaries={"b0": "summary0", "c0": "summary1"},
        summary_tails={"b0": "a2", "c0": "b1"},
    )
    return receipt, snapshots


def test_summary_forks_train_every_call_once_in_its_sampled_context() -> None:
    receipt, snapshots = _summary_forks()
    assert select_terminal_call(receipt.manifest) == TerminalSelection("c0", "selected")
    result = verify_and_linearize_all(RolloutReceipt.model_validate_json(receipt.model_dump_json()), snapshots)
    assert not result.skipped
    assert (result.num_roots, result.num_boundary_roots) == (3, 2)
    assert _rows(result) == [
        ("c0", TERMINAL, 2, "summary1", 0),
        ("summary0", SEGMENT, 0, None, 1),
        ("a2", "compaction_tail", 0, None, 2),
        ("summary1", SEGMENT, 1, "summary0", 3),
        ("b1", "compaction_tail", 1, "summary0", 4),
    ]
    assert [row.summary_call_id for row in result.rows] == [None, "summary0", None, "summary1", None]
    assert [row.loss_excluded_call_ids for row in result.rows] == [(), (), ("a0",), (), ("b0",)]
    assert [row.token_ids for row in result.rows] == [
        [62, 32, 42],
        [1, 2, 51, 52],
        [1, 2, 11, 12, 13, 14],
        [52, 12, 14, 22, 61, 62],
        [52, 12, 14, 22, 31, 32],
    ]
    assert [row.token_mask for row in result.rows] == [
        [0, 0, 1],
        [0, 1, 0, 1],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 0, 0, 1],
    ]
    assert result.rows[1].logprobs[-1] == -0.25
    assert result.rows[2].link_spans == [("a0", 1, 1), ("a1", 1, 1), ("a2", 1, 1)]
    trained = [
        span.model_call_id
        for row in result.rows
        for span in row.weight_version_spans
        if any(row.token_mask[span.start : span.end])
    ]
    assert sorted(trained) == sorted(snapshot.model_call_id for snapshot in snapshots)


def test_authenticated_summary_retry_does_not_duplicate_the_retained_branch() -> None:
    receipt, snapshots = _summary_forks()
    retry = _snapshot("retry", token_ids=[52, 12, 14, 99], masks=[0.0, 0.0, 0.0, 1.0], logprobs=[0.0] * 4)
    snapshots.insert(4, retry)
    receipt.manifest.insert(
        4,
        _manifest_row(retry).model_copy(
            update={
                "root_reason": "summary_rebase",
                "boundary_parent_call_id": "summary0",
                "retained_tail_call_id": "a2",
            }
        ),
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection("c0", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    assert result.skipped == [SkippedChain("retry", SKIP_ABANDONED_ROOT)]
    assert [row.terminal_model_call_id for row in result.rows] == ["c0", "summary0", "a2", "summary1", "b1"]


@pytest.mark.parametrize("tail", ["a1", None])
def test_retained_turn_already_on_prior_segment_is_not_repeated(tail: str | None) -> None:
    receipt, snapshots = _restored_compaction_forest()
    receipt.manifest[3] = receipt.manifest[3].model_copy(
        update={
            "root_reason": "summary_rebase",
            "retained_tail_call_id": tail,
        }
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert [row.model_call_ids for row in result.rows] == [["b0", "b1"], ["a0", "a1"], ["m0"]]
    assert result.rows[2].summary_call_id == "m0"
    assert result.rows[2].chain_kind == SUMMARY


@pytest.mark.parametrize(
    ("call_id", "update", "error"),
    [
        ("c0", {"retained_tail_call_id": "a2"}, "invalid_retained_tail"),
        ("b0", {"retained_tail_call_id": "a0"}, "invalid_retained_tail"),
        ("b0", {"retained_tail_call_id": "missing"}, "invalid_retained_tail"),
        ("b0", {"retained_tail_call_id": "b1"}, "invalid_retained_tail"),
        ("b0", {"boundary_parent_call_id": "missing"}, "missing_boundary_parent"),
        ("b0", {"boundary_parent_call_id": "c0"}, "boundary_cycle"),
        ("b0", {"boundary_parent_call_id": "a0"}, "missing_summary"),
        ("summary1", {"agent_instance": "other.1"}, "foreign_summary_call"),
        ("a2", {"agent_instance": "other.1"}, "foreign_summary_call"),
    ],
)
def test_broken_summary_ancestry_rejects_whole_rollout(call_id: str, update: dict, error: str) -> None:
    receipt, snapshots = _summary_forks()
    for index, record in enumerate(receipt.manifest):
        if record.model_call_id == call_id:
            receipt.manifest[index] = record.model_copy(update=update)
    with pytest.raises(ReceiptVerificationError, match=error):
        verify_and_linearize_all(receipt, snapshots)


def test_summary_wire_fields_require_a_root_bound_to_a_distinct_summary() -> None:
    root = CaptureAdmission(capture_key="rollout-1", model_call_id="post", mode="text")
    snapshot = _snapshot("post", token_ids=[1, 2], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    for record in (root, _manifest_row(snapshot)):
        plain = record.model_dump()
        assert "retained_tail_call_id" not in plain and "boundary_parent_call_id" not in plain
        with pytest.raises(ValueError, match="requires a boundary_parent_call_id"):
            type(record)(**{**plain, "root_reason": "summary_rebase"})
        with pytest.raises(ValueError, match="requires a summary_rebase"):
            type(record)(**plain, retained_tail_call_id="tail")
        carrier = {**plain, "root_reason": "summary_rebase", "boundary_parent_call_id": "summary"}
        with pytest.raises(ValueError, match="different call"):
            type(record)(**carrier, retained_tail_call_id="summary")
        valid = type(record)(**carrier, retained_tail_call_id="tail")
        assert type(record).model_validate_json(valid.model_dump_json()) == valid


def test_witness_terminal_at_the_summary_makes_the_rebased_chain_a_subagent_row() -> None:
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    post = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    snapshots = main + post
    receipt = _forest_receipt(
        snapshots, terminal="r1", boundaries={"s0": "r1"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    result = verify_and_linearize_all(receipt, snapshots)
    # The declared terminal's sequence is just its own root; the chain rebased past it is off that sequence.
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0), ("s1", SUBAGENT, 0, "r1", 1)]


def test_corrupt_secondary_chains_are_skipped_with_their_code_and_the_rollout_survives() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    # Subagent leaf with generation-then-carry mask order (digest valid, custody check fails).
    u0 = _snapshot("u0", token_ids=[30, 31], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    u1 = _snapshot(
        "u1", parent_call_id="u0", prev_len=2, token_ids=[32, 33], masks=[1.0, 0.0], logprobs=[-0.1, 0.0], parent=u0
    )
    snapshots = main + [u0, u1]
    receipt = _forest_receipt(snapshots, terminal="m1", admitted_at={"m0": 1.0, "u0": 2.0})
    assert verify_and_linearize(receipt, snapshots).model_call_ids == ["m0", "m1"]
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("m1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("u0", "invalid_mask_order")]
    # A secondary chain whose root has no generated token (extended, so it is not an abandoned root).
    silent = _chain_snapshots("w", [([20, 21], [0.0, 0.0]), ([22], [1.0])])
    receipt = _forest_receipt(main + silent, terminal="m1", admitted_at={"m0": 1.0, "w0": 2.0})
    result = verify_and_linearize_all(receipt, main + silent)
    assert _rows(result) == [("m1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("w0", "empty_generation")]
    # The same defects on the terminal chain stay fatal.
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(
            _forest_receipt(snapshots, terminal="u1", admitted_at={"m0": 1.0, "u0": 2.0}), snapshots
        )
    assert error.value.code == "invalid_mask_order"
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(_forest_receipt(main + silent, terminal="w0"), main + silent)
    assert error.value.code == "empty_generation"


def test_weight_version_spans_and_chain_hashes_restart_per_chain() -> None:
    main = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    post = _chain_snapshots("s", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    snapshots = main + post
    receipt = _forest_receipt(
        snapshots, terminal="s1", boundaries={"s0": "r1"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    result = verify_and_linearize_all(receipt, snapshots)
    for row in result.rows:
        assert row.weight_version_spans[0].start == 0
        assert row.weight_version_spans[-1].end == len(row.token_ids)
        assert row.prompt_len == 1
    # A rebased root whose chain hash chains onto the summary instead of restarting fails the terminal chain.
    bad_root = _snapshot(
        "s0", token_ids=[20, 21], masks=[0.0, 1.0], logprobs=[0.0, -0.01], chain_hash=main[-1].chain_hash
    )
    snapshots2 = main + [bad_root]
    receipt2 = _forest_receipt(
        snapshots2, terminal="s0", boundaries={"s0": "r1"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    with pytest.raises(ReceiptVerificationError) as error:
        verify_and_linearize_all(receipt2, snapshots2)
    assert error.value.code == "chain_hash_mismatch"
    # ... and is skipped with its code when the chain is a secondary (extended) root.
    bad_child = _snapshot(
        "s1", parent_call_id="s0", prev_len=2, token_ids=[22], masks=[1.0], logprobs=[-0.1], parent=bad_root
    )
    snapshots3 = main + [bad_root, bad_child]
    receipt3 = _forest_receipt(
        snapshots3, terminal="r1", boundaries={"s0": "r1"}, admitted_at={"r0": 100.0, "s0": 110.0}
    )
    result = verify_and_linearize_all(receipt3, snapshots3)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("s0", "chain_hash_mismatch")]


def test_two_extended_rebased_roots_under_one_boundary_publish_the_witnessed_one_as_sequence() -> None:
    chain0 = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    left = _chain_snapshots("a", [([20, 21], [0.0, 1.0]), ([22], [1.0])])
    right = _chain_snapshots("b", [([30, 31], [0.0, 1.0]), ([32], [1.0])])
    snapshots = chain0 + left + right
    receipt = _forest_receipt(
        snapshots,
        terminal="b1",
        boundaries={"a0": "r1", "b0": "r1"},
        admitted_at={"r0": 100.0, "a0": 105.0, "b0": 106.0},
    )
    assert select_terminal_call(receipt.manifest) == TerminalSelection(None, "ambiguous_terminal")
    result = verify_and_linearize_all(receipt, snapshots)
    # Both survive the elimination rule (both extended); the one off the witnessed
    # terminal's sequence is a subagent row.
    assert _rows(result) == [("b1", TERMINAL, 1, "r1", 0), ("r1", SEGMENT, 0, None, 1), ("a1", SUBAGENT, 0, "r1", 2)]
    assert result.skipped == []


# ---------------------------------------------------------------------------
# Publication of childless roots: only dead retries are abandoned.
# ---------------------------------------------------------------------------


def test_single_call_subagent_beside_an_extended_main_chain_is_published() -> None:
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    sub = _chain_snapshots("u", [([70, 71, 72], [0.0, 0.0, 1.0])])  # a `task` subagent that answered in one call
    snapshots = main + sub
    receipt = _forest_receipt(snapshots, terminal="m1", admitted_at={"m0": 100.0, "u0": 100.5})
    # The heuristic still prefers the extended root ...
    assert select_terminal_call(receipt.manifest) == TerminalSelection("m1", "selected")
    result = verify_and_linearize_all(receipt, snapshots)
    # ... and the single-call session is published, not dropped as an abandoned root.
    assert _rows(result) == [("m1", TERMINAL, 0, None, 0), ("u0", SUBAGENT, 0, None, 1)]
    assert result.rows[1].model_call_ids == ["u0"]
    assert result.rows[1].token_mask == [0.0, 0.0, 1.0]
    assert result.skipped == []
    _assert_rows_equal_single(result, [sub], receipt)


def test_single_call_subagent_in_a_compacted_rollout_follows_the_sequence() -> None:
    receipt, snapshots, chain0, summary, post = _three_root_compaction()
    sub = _chain_snapshots("u", [([70, 71], [0.0, 1.0])])
    snapshots = snapshots + sub
    receipt = _forest_receipt(
        snapshots,
        terminal="t1",
        boundaries={"s0": "r2", "t0": "s0"},
        admitted_at={"r0": 100.0, "u0": 105.0, "s0": 110.0, "t0": 120.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("t1", TERMINAL, 2, "s0", 0),
        ("r2", SEGMENT, 0, None, 1),
        ("s0", SUMMARY, 1, "r2", 2),
        ("u0", SUBAGENT, 0, None, 3),
    ]
    assert result.skipped == []
    _assert_rows_equal_single(result, [chain0, summary, post, sub], receipt)
    assert select_terminal_call(receipt.manifest) == TerminalSelection("t1", "selected")


def test_dead_first_call_retry_is_identified_by_its_prompt_tokens() -> None:
    live = _chain_snapshots("r", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    # Same prompt tokens, different generation: a first attempt the client never saw.
    dead = _chain_snapshots("d", [([10, 99], [0.0, 1.0])])
    receipt = _forest_receipt(dead + live, terminal="r1", admitted_at={"d0": 50.0, "r0": 100.0})
    assert select_terminal_call(receipt.manifest) == TerminalSelection("r1", "selected")
    result = verify_and_linearize_all(receipt, dead + live)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]
    # A different prompt is a different session: published although childless and admitted first.
    other = _chain_snapshots("d", [([20, 99], [0.0, 1.0])])
    receipt = _forest_receipt(other + live, terminal="r1", admitted_at={"d0": 50.0, "r0": 100.0})
    assert select_terminal_call(receipt.manifest) == TerminalSelection("r1", "selected")
    result = verify_and_linearize_all(receipt, other + live)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0), ("d0", SUBAGENT, 0, None, 1)]
    assert result.skipped == []
    # The whole carry span is compared, not just its first token.
    longer_live = _chain_snapshots("r", [([10, 11, 12], [0.0, 0.0, 1.0]), ([13], [1.0])])
    near_miss = _chain_snapshots("d", [([10, 12, 99], [0.0, 0.0, 1.0])])
    receipt = _forest_receipt(near_miss + longer_live, terminal="r1", admitted_at={"d0": 50.0, "r0": 100.0})
    result = verify_and_linearize_all(receipt, near_miss + longer_live)
    assert _rows(result) == [("r1", TERMINAL, 0, None, 0), ("d0", SUBAGENT, 0, None, 1)]
    same_prompt = _chain_snapshots("d", [([10, 11, 99], [0.0, 0.0, 1.0])])
    receipt = _forest_receipt(same_prompt + longer_live, terminal="r1", admitted_at={"d0": 50.0, "r0": 100.0})
    result = verify_and_linearize_all(receipt, same_prompt + longer_live)
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]


def test_dead_retry_of_a_single_call_terminal_is_abandoned() -> None:
    """The declared terminal counts as extended: a same-prompt sibling the witness did not name is dead."""
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    first = _chain_snapshots("d", [([20, 21], [0.0, 1.0])])
    retry = _chain_snapshots("x", [([20, 22], [0.0, 1.0])])  # same prompt, the session ended here
    snapshots = main + first + retry
    receipt = _forest_receipt(snapshots, terminal="x0", admitted_at={"m0": 100.0, "d0": 105.0, "x0": 106.0})
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("x0", TERMINAL, 0, None, 0), ("m1", SUBAGENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]
    # Same under a shared boundary (the rebased single-call retry pair of the cap case).
    receipt = _forest_receipt(
        main + first + retry,
        terminal="x0",
        boundaries={"d0": "m1", "x0": "m1"},
        admitted_at={"m0": 100.0, "d0": 105.0, "x0": 106.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("x0", TERMINAL, 1, "m1", 0), ("m1", SEGMENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("d0", SKIP_ABANDONED_ROOT)]


def test_two_single_call_sessions_with_the_same_prompt_and_no_continuation_are_both_kept() -> None:
    """Neither was extended and neither is the terminal: nothing marks one as the retry, so the survivors rule
    keeps the whole pool; a byte-identical pair is still collapsed by cumulative hash."""
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    a = _chain_snapshots("a", [([70, 71], [0.0, 1.0])])
    b = _chain_snapshots("b", [([70, 72], [0.0, 1.0])])  # same prompt, different answer
    receipt = _forest_receipt(main + a + b, terminal="m1", admitted_at={"m0": 100.0, "a0": 101.0, "b0": 102.0})
    result = verify_and_linearize_all(receipt, main + a + b)
    assert _rows(result) == [
        ("m1", TERMINAL, 0, None, 0),
        ("a0", SUBAGENT, 0, None, 1),
        ("b0", SUBAGENT, 0, None, 2),
    ]
    assert result.skipped == []
    identical = _chain_snapshots("b", [([70, 71], [0.0, 1.0])])
    receipt = _forest_receipt(main + a + identical, terminal="m1", admitted_at={"m0": 100.0, "a0": 101.0, "b0": 102.0})
    result = verify_and_linearize_all(receipt, main + a + identical)
    assert _rows(result) == [("m1", TERMINAL, 0, None, 0), ("a0", SUBAGENT, 0, None, 1)]
    assert result.skipped == [SkippedChain("b0", SKIP_ABANDONED_ROOT)]


def test_dangling_summary_root_with_its_own_prompt_is_published_not_dropped() -> None:
    """A summary call nothing was rebased onto (the session went on from a tail call instead, e.g. after an
    edited summary) is a real model output on its own prompt: off the witnessed terminal's sequence it is a
    subagent row, not an abandoned root."""
    chain0 = _chain_snapshots("c", [([10, 11], [0.0, 1.0]), ([12], [1.0]), ([13], [1.0])])
    summary = _chain_snapshots("s", [([20, 21, 22], [0.0, 0.0, 1.0])])  # rebased onto the last head call c1
    post = _chain_snapshots("e", [([30, 31], [0.0, 1.0]), ([32], [1.0])])  # rebased onto the tail call c2
    snapshots = chain0 + summary + post
    receipt = _forest_receipt(
        snapshots,
        terminal="e1",
        boundaries={"s0": "c1", "e0": "c2"},
        admitted_at={"c0": 100.0, "s0": 110.0, "e0": 120.0},
    )
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("e1", TERMINAL, 1, "c2", 0), ("c2", SEGMENT, 0, None, 1), ("s0", SUBAGENT, 0, "c1", 2)]
    assert result.rows[2].token_mask == [0.0, 0.0, 1.0]
    assert result.skipped == []
    _assert_rows_equal_single(result, [chain0, summary], receipt)


def test_childless_root_with_an_unreadable_prompt_is_skipped_with_its_code() -> None:
    """A root whose delta is not carry-then-generation joins no retry pool and is skipped when linearized."""
    main = _chain_snapshots("m", [([10, 11], [0.0, 1.0]), ([12], [1.0])])
    bad = _snapshot("u0", token_ids=[10, 11], masks=[1.0, 0.0], logprobs=[-0.1, 0.0])  # same tokens as m0
    snapshots = main + [bad]
    receipt = _forest_receipt(snapshots, terminal="m1", admitted_at={"m0": 1.0, "u0": 2.0})
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [("m1", TERMINAL, 0, None, 0)]
    assert result.skipped == [SkippedChain("u0", "invalid_mask_order")]
    # A root with no prompt token at all is never grouped as a retry of anything.
    bare_a = _chain_snapshots("a", [([70], [1.0])])
    bare_b = _chain_snapshots("b", [([71], [1.0])])
    snapshots = main + bare_a + bare_b
    receipt = _forest_receipt(snapshots, terminal="m1", admitted_at={"m0": 1.0, "a0": 2.0, "b0": 3.0})
    result = verify_and_linearize_all(receipt, snapshots)
    assert _rows(result) == [
        ("m1", TERMINAL, 0, None, 0),
        ("a0", SUBAGENT, 0, None, 1),
        ("b0", SUBAGENT, 0, None, 2),
    ]
    assert result.skipped == []


# ---------------------------------------------------------------------------
# Restored attempts: calls a checkpoint restore carried over, on every chain.
# ---------------------------------------------------------------------------


def _restored_compaction_forest(
    carried_capture_key: str | None = "rollout-1",
) -> tuple[RolloutReceipt, list[StagedCallBaseSnapshot]]:
    """Attempt 0 staged ``a0 -> a1`` and the summary root ``m0`` (boundary ``a1``) before the checkpoint;
    the restored attempt 1 staged the post-compaction chain ``b0`` (boundary ``m0``) ``-> b1``."""
    a0 = _snapshot("a0", token_ids=[10, 11], masks=[0.0, 1.0], logprobs=[0.0, -0.1])
    a1 = _snapshot(
        "a1", parent_call_id="a0", prev_len=2, token_ids=[12, 13], masks=[0.0, 1.0], logprobs=[0.0, -0.2], parent=a0
    )
    m0 = _snapshot("m0", token_ids=[20, 21, 22], masks=[0.0, 0.0, 1.0], logprobs=[0.0, 0.0, -0.3])
    b0 = _snapshot("b0", token_ids=[30, 31], masks=[0.0, 1.0], logprobs=[0.0, -0.4], rollout_id="rollout-1-a1")
    b1 = _snapshot(
        "b1",
        parent_call_id="b0",
        prev_len=2,
        token_ids=[32, 33],
        masks=[0.0, 1.0],
        logprobs=[0.0, -0.5],
        parent=b0,
        rollout_id="rollout-1-a1",
    )
    snapshots = [a0, a1, m0, b0, b1]
    boundaries = {"m0": "a1", "b0": "m0"}
    manifest = []
    for position, snapshot in enumerate(snapshots):
        carried = snapshot.capture_key == "rollout-1"
        base = _manifest_row(snapshot, source_capture_key=carried_capture_key if carried else None).model_dump()
        base["boundary_parent_call_id"] = boundaries.get(snapshot.model_call_id)
        base["admitted_at"] = float(position)
        manifest.append(CallRecord(**base))
    receipt = RolloutReceipt(
        capture_key="rollout-1-a1", terminal_model_call_id="b1", manifest=manifest, terminal_selection="heuristic"
    )
    return receipt, snapshots


def test_all_accepts_calls_a_restore_carried_over_on_every_chain() -> None:
    """Rows staged under an earlier attempt verify on secondary chains exactly as on the terminal chain."""
    receipt, snapshots = _restored_compaction_forest()

    result = verify_and_linearize_all(receipt, snapshots)

    assert _rows(result) == [("b1", TERMINAL, 2, "m0", 0), ("a1", SEGMENT, 0, None, 1), ("m0", SUMMARY, 1, "a1", 2)]
    assert [row.model_call_ids for row in result.rows] == [["b0", "b1"], ["a0", "a1"], ["m0"]]
    assert result.skipped == []
    assert (result.num_roots, result.num_boundary_roots) == (3, 2)
    assert {row.rollout_id for row in result.rows} == {"rollout-1-a1"}
    for row in result.rows:
        declared = receipt.model_copy(update={"terminal_model_call_id": row.terminal_model_call_id})
        assert _placement_free(row) == verify_and_linearize(declared, snapshots)


@pytest.mark.parametrize(
    ("capture_key", "code"),
    [(None, "wrong_rollout"), ("rollout-2", "foreign_capture_key"), ("rollout-1-a2", "foreign_capture_key")],
)
def test_all_applies_the_staging_owner_check_to_secondary_chains(capture_key: str | None, code: str) -> None:
    """A carried-over row on a secondary chain with a missing or foreign owner fails the whole receipt, as it does in
    ``verify_and_linearize``: it is a receipt custody failure, not a per-chain rebuild error to skip."""
    receipt, snapshots = _restored_compaction_forest(carried_capture_key=capture_key)
    for verify in (verify_and_linearize, verify_and_linearize_all):
        with pytest.raises(ReceiptVerificationError) as raised:
            verify(receipt, snapshots)
        assert raised.value.code == code
