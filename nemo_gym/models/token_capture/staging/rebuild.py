# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify a rollout receipt and rebuild its selected token sequence(s).

The verifier reads token columns from :class:`StagedCallBaseSnapshot`.
It does not fetch or decode optional extras.
For each selected call, it returns an :class:`ExtrasCommitment`.
Consumers fetch the extras and compare their digest before use.

Two entry points share one verification pass:

* :func:`verify_and_linearize` returns the receipt's declared terminal chain
  as a single :class:`LinearizedRow` (the historical contract).
* :func:`verify_and_linearize_all` additionally linearizes every other
  surviving root of the manifest forest -- pre-rewrite (compaction) segments,
  summary calls and subagent sessions -- one row per chain, terminal chain
  first, then the terminal's own rewrite sequence in segment order, then the
  remaining roots in admission order.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

from nemo_gym.core.episode_types import EpisodeId
from nemo_gym.models.token_capture.records import (
    FINISH_REASON_DISAGREEMENT_REASON,
    incomplete_reason_for_finish_reason,
)
from nemo_gym.models.token_capture.staging.digest import (
    EXTRAS_DIGEST_VERSION,
    STAGING_DIGEST_VERSION,
    STAGING_SCHEMA_VERSION,
    compute_chain_hash,
    compute_staging_digest,
    hash_token_ids,
)
from nemo_gym.models.token_capture.staging.records import (
    CallRecord,
    RolloutReceipt,
    StagedCallBaseSnapshot,
)
from nemo_gym.models.token_capture.staging.terminal import (
    children_by_parent,
    descend_to_leaf,
    root_order_key,
    roots_by_boundary,
)


class ReceiptVerificationError(ValueError):
    """A receipt or staged snapshot failed a custody invariant."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(f"{code}: {detail}")


class RebuildError(ReceiptVerificationError):
    """A verified manifest cannot form the declared terminal ancestry."""


# Chain kinds carried on ``LinearizedRow.chain_kind``.
CHAIN_KIND_TERMINAL = "terminal"
CHAIN_KIND_COMPACTION_SEGMENT = "compaction_segment"
CHAIN_KIND_COMPACTION_SUMMARY = "compaction_summary"
CHAIN_KIND_COMPACTION_TAIL = "compaction_tail"
CHAIN_KIND_SUBAGENT = "subagent"
CHAIN_KINDS = (
    CHAIN_KIND_TERMINAL,
    CHAIN_KIND_COMPACTION_SEGMENT,
    CHAIN_KIND_COMPACTION_SUMMARY,
    CHAIN_KIND_COMPACTION_TAIL,
    CHAIN_KIND_SUBAGENT,
)

# Reasons carried on ``SkippedChain.reason`` for structural skips. A
# non-terminal chain that fails a per-chain custody check is skipped with the
# :class:`RebuildError` code instead (``chain_hash_mismatch``,
# ``invalid_mask_order``, ``empty_generation``, ``cumulative_hash_mismatch``,
# ``empty_training_row``).
SKIP_AMBIGUOUS_LEAF = "ambiguous_leaf"
SKIP_ABANDONED_ROOT = "abandoned_root"
SKIP_EMPTY_TRAINING_ROW = "empty_training_row"
SKIP_LEAF_ON_TERMINAL_CHAIN = "leaf_on_terminal_chain"


@dataclass(frozen=True)
class WeightVersionSpan:
    """Policy version covering one call's newly contributed token span."""

    model_call_id: str
    start: int
    end: int
    weight_version: int


@dataclass(frozen=True)
class ExtrasCommitment:
    """The receipt-bound extras digest for one selected call.

    A commitment proves what the extras payload must hash to — not that the
    payload was fetched or valid. Consumers verify deferred extras bytes
    against it with ``compute_extras_digest`` at their own point of use.
    """

    model_call_id: str
    extras_digest_version: int
    extras_digest: str


@dataclass(frozen=True)
class LinearizedRow:
    """One verified root-to-leaf chain ready for framework publication.

    This is a proof that the base training row was verified. It carries no
    extras payloads; ``extras_commitments`` lists the selected calls'
    receipt-bound digests root-to-leaf for point-of-use verification.

    Chain placement fields (defaults describe the receipt's terminal chain):

    * ``terminal_model_call_id`` -- the leaf this row was linearized to.
    * ``chain_index`` -- position in ``LinearizedRollout.rows``; 0 is always
      the receipt's terminal chain.
    * ``chain_kind`` -- ``terminal``; ``compaction_segment`` (a chain on the
      terminal's context-rewrite sequence); ``compaction_summary`` (a
      single-call rebased root on that sequence whose call another root was
      rebased onto, i.e. the summary call of a compaction); ``compaction_tail``
      (a retained branch sampled on the same prefix as a summary); or ``subagent``
      (any root off the terminal's sequence, including the halves of a
      subagent session that compacted).
    * ``segment_index`` -- position along the terminal's rewrite sequence
      (pre-compaction chain 0, summary call 1, post-compaction chain 2, ...);
      0 for chains off that sequence.
    * ``boundary_parent_call_id`` -- the committed call this chain's root was
      rebased onto, when the root followed a context rewrite.
    * ``summary_call_id`` -- the verified summary carried into the next segment.
    * ``loss_excluded_call_ids`` -- prefix calls already assigned to another row.
      Their original tokens and link spans are preserved, with zero token mask.
    """

    rollout_id: str
    token_ids: list[int]
    token_mask: list[float]
    logprobs: list[float]
    model_call_ids: list[str]
    prompt_len: int
    weight_versions: list[int]
    weight_version_spans: list[WeightVersionSpan]
    link_spans: list[tuple[str, int, int]] = field(default_factory=list)
    extras_commitments: list[ExtrasCommitment] = field(default_factory=list)
    # The leaf call's finish reason as its ledger row recorded it; ``None`` when the served
    # payload stated none or the row predates the column.
    terminal_finish_reason: str | None = None
    # Whether ``terminal_finish_reason`` is the kept serving's. ``False`` when the receipt's
    # attribution trail carries ``finish_reason_disagreement``: the terminal was chosen among
    # token-identical calls that recorded different finish reasons, so the reason reported here
    # depends on which of them the receipt names. The trail is about the receipt's terminal
    # call only, so a row of another chain (``chain_index`` > 0) is always resolved.
    finish_reason_resolved: bool = True
    terminal_model_call_id: str = ""
    chain_index: int = 0
    chain_kind: str = CHAIN_KIND_TERMINAL
    segment_index: int = 0
    boundary_parent_call_id: str | None = None
    summary_call_id: str | None = None
    loss_excluded_call_ids: tuple[str, ...] = ()

    @property
    def call_ids(self) -> list[str]:
        """Compatibility spelling for existing framework consumers."""
        return self.model_call_ids

    @property
    def incomplete_reason(self) -> str | None:
        """The ``incomplete_details.reason`` the rebuilt response reports, or ``None`` for a complete ending.

        Only the terminal call decides: an earlier ``length`` stop did not end the chain, because a
        later call extended it. The mapping is the one the local capture path applies, and so is
        the abstention: an unresolved finish reason (``finish_reason_resolved`` is ``False``) gives
        no verdict rather than one that follows the call-id order of identical retries.

        A framework consumer puts this verdict on the harness response with
        ``nemo_gym.models.token_capture.apply_capture_incomplete_verdict``, the precedence rule the
        local delivery applies as well: a harness that reported ``incomplete`` or ``failed``
        itself keeps its own verdict, and only a response that reported ``completed`` or no
        status takes this one.
        """
        if not self.finish_reason_resolved:
            return None
        return incomplete_reason_for_finish_reason(self.terminal_finish_reason)


@dataclass(frozen=True)
class SkippedChain:
    """A non-terminal root that verified but produced no publishable row."""

    root_call_id: str
    reason: str


@dataclass(frozen=True)
class LinearizedRollout:
    """Every publishable chain of one rollout, terminal chain first."""

    rows: list[LinearizedRow]
    skipped: list[SkippedChain] = field(default_factory=list)
    num_roots: int = 0
    num_boundary_roots: int = 0

    @property
    def terminal(self) -> LinearizedRow:
        """The receipt's declared terminal chain (always ``rows[0]``)."""
        return self.rows[0]


def _fail(code: str, detail: str) -> ReceiptVerificationError:
    return ReceiptVerificationError(code, detail)


def _attribution_reasons(receipt: RolloutReceipt) -> set[str]:
    """Return the reason tokens of the receipt's attribution trail.

    ``resolve_terminal`` joins its abstention, corroboration, and disagreement tokens with commas,
    and the framework copies the string onto ``terminal_attribution_reason``; a receipt from a
    framework that records no trail has none.
    """
    return {token for token in (receipt.terminal_attribution_reason or "").split(",") if token}


def _verify_versions(receipt: RolloutReceipt) -> None:
    if receipt.schema_version != STAGING_SCHEMA_VERSION:
        raise _fail("unsupported_schema", f"receipt schema {receipt.schema_version}")
    if receipt.digest_version != STAGING_DIGEST_VERSION:
        raise _fail("unsupported_digest", f"receipt digest {receipt.digest_version}")
    if receipt.extras_digest_version != EXTRAS_DIGEST_VERSION:
        raise _fail(
            "unsupported_extras_digest",
            f"receipt extras digest {receipt.extras_digest_version}",
        )


def _staging_owner(receipt: RolloutReceipt, record: CallRecord) -> str:
    """Return the capture key ``record`` was staged under.

    A restored episode keeps the calls made before its checkpoint, staged under an earlier attempt of the same rollout.
    Any other owner would splice a foreign rollout's tokens into this receipt.
    """
    if record.source_capture_key is None:
        return receipt.capture_key
    try:
        owner = EpisodeId.from_capture_key(record.source_capture_key)
        current = EpisodeId.from_capture_key(receipt.capture_key)
    except ValueError as error:
        raise _fail("foreign_capture_key", f"call {record.model_call_id}: {error}") from error
    if owner.rollout_id != current.rollout_id or owner.attempt > current.attempt:
        raise _fail(
            "foreign_capture_key",
            f"call {record.model_call_id} is staged under {record.source_capture_key}, "
            f"which is not an earlier attempt of {receipt.capture_key}",
        )
    return record.source_capture_key


def _compare_manifest_fields(
    receipt: RolloutReceipt,
    record: CallRecord,
    snapshot: StagedCallBaseSnapshot,
) -> None:
    call_id = record.model_call_id
    if snapshot.capture_key != _staging_owner(receipt, record):
        raise _fail("wrong_rollout", f"snapshot {call_id} belongs to {snapshot.capture_key}")
    comparisons = {
        "model_call_id": snapshot.model_call_id,
        "parent_call_id": snapshot.parent_call_id,
        "mode": snapshot.mode,
        "prev_len": snapshot.prev_len,
        "delta_len": snapshot.delta_len,
        "cum_len": snapshot.cum_len,
        "weight_version": snapshot.weight_version,
        "digest": snapshot.digest,
        "extras_digest": snapshot.extras_digest,
        "chain_hash": snapshot.chain_hash,
        "cumulative_hash": snapshot.cumulative_hash,
    }
    for field_name, actual in comparisons.items():
        expected = getattr(record, field_name)
        if actual != expected:
            raise _fail(
                f"wrong_{field_name}",
                f"call {call_id}: snapshot {actual!r}, manifest {expected!r}",
            )
    for field_name in ("schema_version", "digest_version", "extras_digest_version"):
        actual = getattr(snapshot, field_name)
        expected = getattr(record, field_name)
        if actual != expected or actual != getattr(receipt, field_name):
            raise _fail(
                f"wrong_{field_name}",
                f"call {call_id}: snapshot={actual}, manifest={expected}, receipt={getattr(receipt, field_name)}",
            )


def _recompute_integrity(snapshot: StagedCallBaseSnapshot) -> None:
    # Recomputed from the *committed* extras digest: the base row's
    # authenticity never depends on extras bytes being present.
    call_id = snapshot.model_call_id
    try:
        digest = compute_staging_digest(
            schema_version=snapshot.schema_version,
            digest_version=snapshot.digest_version,
            extras_digest_version=snapshot.extras_digest_version,
            capture_key=snapshot.capture_key,
            model_call_id=call_id,
            parent_call_id=snapshot.parent_call_id,
            mode=snapshot.mode,
            prev_len=snapshot.prev_len,
            delta_len=snapshot.delta_len,
            cum_len=snapshot.cum_len,
            weight_version=snapshot.weight_version,
            token_ids_delta=snapshot.token_ids_delta,
            token_mask_delta=snapshot.token_mask_delta,
            generation_log_probs_delta=snapshot.generation_log_probs_delta,
            extras_digest=snapshot.extras_digest,
            chain_hash=snapshot.chain_hash,
            cumulative_hash=snapshot.cumulative_hash,
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise _fail("invalid_snapshot", f"call {call_id}: {error}") from error
    if digest != snapshot.digest:
        raise _fail("corrupt_digest", f"call {call_id}: staged digest mismatch")


def _validate_manifest_graph(records: dict[str, CallRecord]) -> None:
    for call_id, record in records.items():
        if record.parent_call_id is not None:
            parent = records.get(record.parent_call_id)
            if parent is None:
                raise RebuildError(
                    "missing_parent",
                    f"call {call_id} names absent parent {record.parent_call_id}",
                )
            if parent.cum_len != record.prev_len:
                raise RebuildError(
                    "parent_length_mismatch",
                    f"call {call_id} starts at {record.prev_len}, parent ends at {parent.cum_len}",
                )
        visited: set[str] = set()
        cursor: CallRecord | None = record
        while cursor is not None:
            if cursor.model_call_id in visited:
                raise RebuildError("lineage_cycle", f"cycle reaches call {cursor.model_call_id}")
            visited.add(cursor.model_call_id)
            cursor = records.get(cursor.parent_call_id) if cursor.parent_call_id is not None else None


def _ancestry(records: dict[str, CallRecord], leaf_id: str) -> list[CallRecord]:
    """Root-to-leaf records of the chain ending at ``leaf_id`` (graph already validated)."""
    chain: list[CallRecord] = []
    cursor = records.get(leaf_id)
    while cursor is not None:
        chain.append(cursor)
        cursor = records.get(cursor.parent_call_id) if cursor.parent_call_id is not None else None
    chain.reverse()
    return chain


def _terminal_chain(
    receipt: RolloutReceipt,
    records: dict[str, CallRecord],
) -> list[CallRecord]:
    terminal = receipt.terminal_model_call_id
    if terminal is None:
        raise RebuildError("missing_terminal", "successful receipt has no terminal call")
    if terminal not in records:
        raise RebuildError("missing_terminal", f"terminal call {terminal} is absent")
    return _ancestry(records, terminal)


def _carry_boundary(snapshot: StagedCallBaseSnapshot) -> int:
    boundary = 0
    for mask in snapshot.token_mask_delta:
        if mask != 0.0:
            break
        boundary += 1
    if any(mask != 1.0 for mask in snapshot.token_mask_delta[boundary:]):
        raise RebuildError(
            "invalid_mask_order",
            f"call {snapshot.model_call_id} mask is not carry-then-generation",
        )
    if boundary == len(snapshot.token_mask_delta):
        raise RebuildError(
            "empty_generation",
            f"call {snapshot.model_call_id} contains no policy-generated token",
        )
    return boundary


def _verify_receipt_and_snapshots(
    receipt: RolloutReceipt,
    snapshots: Sequence[StagedCallBaseSnapshot],
) -> tuple[dict[str, CallRecord], dict[str, StagedCallBaseSnapshot]]:
    """Receipt-level checks plus per-row binding and integrity for every manifest row.

    Shared by both linearization entry points; runs once per rollout and
    covers rows on every chain, whether or not they are delivered.
    """
    if not isinstance(receipt, RolloutReceipt):
        raise TypeError("receipt must be a RolloutReceipt")
    _verify_versions(receipt)
    if receipt.failure_reason is not None:
        raise _fail("rollout_failed", receipt.failure_reason)
    if receipt.capture_poisoned:
        raise _fail("capture_poisoned", "receipt marks token capture as poisoned")
    if not receipt.manifest:
        raise _fail("empty_manifest", "successful receipt has no committed calls")

    records_by_id: dict[str, CallRecord] = {}
    staging_keys: set[str] = set()
    for record in receipt.manifest:
        if record.model_call_id in records_by_id:
            raise _fail("duplicate_manifest_row", "model_call_id values are not unique")
        if record.staging_key in staging_keys:
            raise _fail("duplicate_staging_key", "staging keys are not unique")
        records_by_id[record.model_call_id] = record
        staging_keys.add(record.staging_key)

    if len(snapshots) != len(receipt.manifest):
        raise _fail(
            "row_count_mismatch",
            f"{len(snapshots)} snapshots for {len(receipt.manifest)} manifest rows",
        )

    # One indexed pass binds each manifest row to its snapshot and validates it.
    snapshots_by_id: dict[str, StagedCallBaseSnapshot] = {}
    for record, snapshot in zip(receipt.manifest, snapshots):
        if not isinstance(snapshot, StagedCallBaseSnapshot):
            raise TypeError("snapshots must contain StagedCallBaseSnapshot values")
        if snapshot.model_call_id in snapshots_by_id:
            raise _fail("duplicate_snapshot", "model_call_id values are not unique")
        if snapshot.model_call_id not in records_by_id:
            raise _fail("snapshot_identity_mismatch", f"snapshot {snapshot.model_call_id} is not in the manifest")
        if snapshot.model_call_id != record.model_call_id:
            raise _fail(
                "snapshot_order_mismatch",
                f"key {record.staging_key} expected {record.model_call_id}, received {snapshot.model_call_id}",
            )
        snapshots_by_id[snapshot.model_call_id] = snapshot
        _compare_manifest_fields(receipt, record, snapshot)
        _recompute_integrity(snapshot)
    _validate_manifest_graph(records_by_id)
    return records_by_id, snapshots_by_id


def _linearize_chain(
    receipt: RolloutReceipt,
    records_by_id: dict[str, CallRecord],
    snapshots_by_id: dict[str, StagedCallBaseSnapshot],
    terminal_id: str,
    *,
    chain_index: int = 0,
    chain_kind: str = CHAIN_KIND_TERMINAL,
    segment_index: int = 0,
    boundary_parent_call_id: str | None = None,
    loss_excluded_call_ids: tuple[str, ...] = (),
) -> LinearizedRow:
    """Verify and concatenate the root-to-``terminal_id`` chain into one row.

    Checks chain-hash continuity link by link, the carry-then-generation mask
    order of every delta, that the chain trains at least one token, and the
    leaf's cumulative hash over the concatenated tokens. Raises
    :class:`RebuildError` on any failure; callers decide whether a failure on
    a non-terminal chain is fatal.
    """
    chain = _ancestry(records_by_id, terminal_id)
    if not chain:
        raise RebuildError("missing_terminal", f"terminal call {terminal_id} is absent")
    if loss_excluded_call_ids:
        shared = len(loss_excluded_call_ids)
        if len(chain) <= shared or tuple(call.model_call_id for call in chain[:shared]) != loss_excluded_call_ids:
            raise RebuildError("invalid_retained_tail", f"call {terminal_id} does not extend the summary's prefix")

    token_ids: list[int] = []
    token_mask: list[float] = []
    logprobs: list[float] = []
    model_call_ids: list[str] = []
    weight_versions: list[int] = []
    weight_version_spans: list[WeightVersionSpan] = []
    link_spans: list[tuple[str, int, int]] = []
    prompt_len = 0
    running_chain_hash: str | None = None
    for index, record in enumerate(chain):
        snapshot = snapshots_by_id[record.model_call_id]
        # Chained-digest verification: each staged delta must extend its
        # parent's chain hash.
        running_chain_hash = compute_chain_hash(running_chain_hash, snapshot.token_ids_delta)
        if record.chain_hash != running_chain_hash:
            raise RebuildError(
                "chain_hash_mismatch",
                f"call {record.model_call_id} does not extend its parent's staged chain",
            )
        boundary = _carry_boundary(snapshot)
        start = len(token_ids)
        token_ids.extend(snapshot.token_ids_delta)
        if index < len(loss_excluded_call_ids):
            token_mask.extend([0.0] * record.delta_len)
        else:
            token_mask.extend(snapshot.token_mask_delta)
        logprobs.extend(snapshot.generation_log_probs_delta)
        end = len(token_ids)
        if index == 0:
            prompt_len = boundary
        model_call_ids.append(record.model_call_id)
        weight_versions.append(record.weight_version)
        weight_version_spans.append(
            WeightVersionSpan(
                model_call_id=record.model_call_id,
                start=start,
                end=end,
                weight_version=record.weight_version,
            )
        )
        link_spans.append((record.model_call_id, boundary, record.delta_len - boundary))
    if not any(token_mask):
        raise RebuildError(
            "empty_training_row",
            f"chain ending at {terminal_id} has no generated tokens",
        )
    # Leaf-only whole-sequence anchor; per-record cumulative checks would
    # rehash O(n^2) tokens for no additional coverage over the chain hashes.
    if chain[-1].cumulative_hash != hash_token_ids(token_ids):
        raise RebuildError(
            "cumulative_hash_mismatch",
            f"leaf call {chain[-1].model_call_id} cumulative hash does not cover the linearized tokens",
        )

    extras_commitments = [
        ExtrasCommitment(
            model_call_id=record.model_call_id,
            extras_digest_version=record.extras_digest_version,
            extras_digest=record.extras_digest,
        )
        for record in chain
    ]
    return LinearizedRow(
        rollout_id=receipt.capture_key,
        token_ids=token_ids,
        token_mask=token_mask,
        logprobs=logprobs,
        model_call_ids=model_call_ids,
        prompt_len=prompt_len,
        weight_versions=weight_versions,
        weight_version_spans=weight_version_spans,
        link_spans=link_spans,
        extras_commitments=extras_commitments,
        terminal_finish_reason=chain[-1].finish_reason,
        finish_reason_resolved=(
            chain_kind != CHAIN_KIND_TERMINAL or FINISH_REASON_DISAGREEMENT_REASON not in _attribution_reasons(receipt)
        ),
        terminal_model_call_id=terminal_id,
        chain_index=chain_index,
        chain_kind=chain_kind,
        segment_index=segment_index,
        boundary_parent_call_id=boundary_parent_call_id,
        loss_excluded_call_ids=loss_excluded_call_ids,
    )


def verify_and_linearize(
    receipt: RolloutReceipt,
    snapshots: Sequence[StagedCallBaseSnapshot],
) -> LinearizedRow:
    """Verify an untrusted staged base set and linearize the declared terminal chain.

    Metadata-only: extras payloads are never read. The returned row's
    ``extras_commitments`` carry the selected calls' receipt-bound digests for
    consumers to verify fetched extras against at their own point of use.
    """
    records_by_id, snapshots_by_id = _verify_receipt_and_snapshots(receipt, snapshots)
    chain = _terminal_chain(receipt, records_by_id)
    return _linearize_chain(
        receipt,
        records_by_id,
        snapshots_by_id,
        chain[-1].model_call_id,
        boundary_parent_call_id=chain[0].boundary_parent_call_id,
    )


def _root_of(records_by_id: dict[str, CallRecord]) -> dict[str, str]:
    """Map every call to the root of its token-linked tree (graph already acyclic)."""
    root_of: dict[str, str] = {}
    for call_id in records_by_id:
        path: list[str] = []
        cursor: str | None = call_id
        while cursor is not None and cursor not in root_of:
            path.append(cursor)
            cursor = records_by_id[cursor].parent_call_id
        root_id = root_of[cursor] if cursor is not None else path[-1]
        for visited in path:
            root_of[visited] = root_id
    return root_of


def _previous_roots(roots: Sequence[CallRecord], root_of: dict[str, str]) -> dict[str, str | None]:
    """Root -> root of the tree its boundary parent belongs to (``None`` for a sequence start).

    A missing boundary would silently discard the previous segment.
    """
    previous: dict[str, str | None] = {}
    for root in roots:
        boundary = root.boundary_parent_call_id
        target = root_of.get(boundary) if boundary is not None else None
        if boundary is not None and target is None:
            raise RebuildError("missing_boundary_parent", f"root {root.model_call_id} names absent call {boundary}")
        previous[root.model_call_id] = target
    return previous


def _terminal_sequence(terminal_root_id: str, previous_root: dict[str, str | None]) -> list[str]:
    """Roots of the terminal's rewrite sequence, first segment first, terminal root last.

    Follows boundary links backwards from the terminal's root.
    """
    sequence = [terminal_root_id]
    seen = {terminal_root_id}
    cursor = previous_root.get(terminal_root_id)
    while cursor is not None:
        if cursor in seen:
            raise RebuildError("boundary_cycle", f"cycle reaches root {cursor}")
        sequence.append(cursor)
        seen.add(cursor)
        cursor = previous_root.get(cursor)
    sequence.reverse()
    return sequence


def _root_prompts(
    roots: Sequence[CallRecord],
    snapshots_by_id: Mapping[str, StagedCallBaseSnapshot],
) -> dict[str, tuple[int, ...]]:
    """Root -> the prompt tokens of its first request (the carry span of the root call's delta).

    Two roots whose first requests carried the same prompt tokens were started
    by the same request; the one the session did not go on with is a retry of
    the other. A root whose delta is not carry-then-generation has no readable
    prompt and joins no retry pool (its chain is skipped with the custody error
    code when it is linearized), nor does a root that carried no prompt token.
    """
    prompts: dict[str, tuple[int, ...]] = {}
    for root in roots:
        snapshot = snapshots_by_id[root.model_call_id]
        try:
            boundary = _carry_boundary(snapshot)
        except RebuildError:
            continue
        if boundary:
            prompts[root.model_call_id] = tuple(snapshot.token_ids_delta[:boundary])
    return prompts


def _abandoned_roots(
    roots: Sequence[CallRecord],
    children: Mapping[str, Sequence[CallRecord]],
    boundary_roots: Mapping[str, Sequence[CallRecord]],
    prompts: Mapping[str, tuple[int, ...]],
    terminal_root_id: str,
) -> set[str]:
    """Roots that are dead retries of another root.

    A retry pool is the set of roots rebased onto one boundary (a retried first
    post-rewrite call beside the attempt the session went on with) or the set
    of roots whose first request carried identical prompt tokens (a retried
    first call beside the attempt that was continued). Inside a pool the
    terminal heuristic's ``survivors`` rule applies: an unextended member (no
    token child, no root rebased onto it) is eliminated only when another
    member was extended, and the receipt's terminal root counts as extended
    because the session ended there. A childless root with a distinct prompt
    and no shared boundary is a genuine single-call session (a subagent that
    answered in one call) and is kept; byte-identical duplicates are collapsed
    later by cumulative hash.
    """

    def extended(record: CallRecord) -> bool:
        call_id = record.model_call_id
        return call_id == terminal_root_id or bool(children.get(call_id) or boundary_roots.get(call_id))

    by_prompt: dict[tuple[int, ...], list[CallRecord]] = {}
    for root in roots:
        prompt = prompts.get(root.model_call_id)
        if prompt is not None:
            by_prompt.setdefault(prompt, []).append(root)
    pools = [*boundary_roots.values(), *(group for group in by_prompt.values() if len(group) > 1)]
    abandoned: set[str] = set()
    for pool in pools:
        if any(extended(record) for record in pool):
            abandoned.update(record.model_call_id for record in pool if not extended(record))
    return abandoned


def _include_summary_forks(
    receipt: RolloutReceipt,
    records: dict[str, CallRecord],
    snapshots: dict[str, StagedCallBaseSnapshot],
    sequence: list[str],
    abandoned: set[str],
    rows: list[LinearizedRow],
    *,
    summary_think_end_token_id: int | None,
    summary_tool_call_token_id: int | None,
) -> list[LinearizedRow]:
    """Bind each authenticated summary to its preceding segment and account for its retained branch.

    A summary can be a sibling of the last tool call. The summary and the tool
    call then have different inputs after the shared prefix. Keep that prefix
    as context on both rows but train it only on the summary's row. A summary
    that instead started a text root leaves the tail on the preceding row.
    """
    carriers = [record for record in records.values() if record.root_reason == "summary_rebase"]
    if not carriers:
        return rows
    by_root = {row.model_call_ids[0]: row for row in rows}
    if not set(sequence).issubset(by_root):
        raise RebuildError("missing_compaction_segment", "a segment of the summary sequence was skipped")
    # Only a retried carrier of the same summary can be abandoned. A summary
    # continuing some other branch cannot be credited to the selected session.
    continued = {
        (record.boundary_parent_call_id, record.retained_tail_call_id)
        for record in carriers
        if record.model_call_id in sequence
    }
    for carrier in carriers:
        if carrier.model_call_id not in sequence and (
            carrier.model_call_id not in abandoned
            or (carrier.boundary_parent_call_id, carrier.retained_tail_call_id) not in continued
        ):
            raise RebuildError("ambiguous_summary", f"carrier {carrier.model_call_id} is off the terminal sequence")

    next_root = {left: records[right] for left, right in zip(sequence, sequence[1:])}
    committed = {call_id: index for index, call_id in enumerate(records)}
    result: list[LinearizedRow] = []
    for row in rows:
        row = replace(row, chain_index=len(result))
        carrier = next_root.get(row.model_call_ids[0])
        if carrier is None or carrier.root_reason != "summary_rebase":
            result.append(row)
            continue
        summary = records[row.terminal_model_call_id]
        if (
            summary.model_call_id != carrier.boundary_parent_call_id
            or committed[summary.model_call_id] >= committed[carrier.model_call_id]
        ):
            raise RebuildError("missing_summary", f"segment does not end with {carrier.boundary_parent_call_id}")
        if not _carry_boundary(snapshots[carrier.model_call_id]):
            raise RebuildError("missing_summary_context", f"carrier {carrier.model_call_id} has no prompt")
        # A tool call can follow an exactly matching visible summary. Inspect
        # only the verified final generation, never the prompt or retained tail.
        generated = row.token_ids[-row.link_spans[-1][2] :]
        if summary.finish_reason == "tool_calls" or (
            summary_tool_call_token_id is not None and summary_tool_call_token_id in generated
        ):
            raise RebuildError("summary_tool_call", f"summary {summary.model_call_id} generated a tool call")
        if summary_think_end_token_id is not None and generated.count(summary_think_end_token_id) > 1:
            raise RebuildError("duplicate_summary_think_end", f"summary {summary.model_call_id} repeated </think>")
        result.append(replace(row, summary_call_id=summary.model_call_id))
        tail_id = carrier.retained_tail_call_id
        if tail_id is not None:
            if tail_id not in committed or committed[tail_id] >= committed[summary.model_call_id]:
                raise RebuildError("invalid_retained_tail", f"call {tail_id} was not committed before the summary")
            if summary.parent_call_id is None:
                previous = by_root[sequence[row.segment_index - 1]] if row.segment_index else None
                if (
                    previous is None
                    or previous.terminal_model_call_id != tail_id
                    or summary.boundary_parent_call_id not in previous.model_call_ids
                ):
                    raise RebuildError("invalid_retained_tail", f"call {tail_id} is absent from the prior segment")
            else:
                tail = _linearize_chain(
                    receipt,
                    records,
                    snapshots,
                    tail_id,
                    chain_index=len(result),
                    chain_kind=CHAIN_KIND_COMPACTION_TAIL,
                    segment_index=row.segment_index,
                    boundary_parent_call_id=row.boundary_parent_call_id,
                    loss_excluded_call_ids=tuple(row.model_call_ids[:-1]),
                )
                result.append(tail)

    # A token-free boundary may not splice another agent's or model's history
    # into the selected session, even if that history has valid staged tokens.
    terminal = records[sequence[-1]]
    for row in result:
        if row.model_call_ids[0] in sequence:
            for call_id in row.model_call_ids:
                call = records[call_id]
                if call.agent_instance != terminal.agent_instance or call.model_ref != terminal.model_ref:
                    raise RebuildError("foreign_summary_call", f"call {call_id} has a different agent or model")
    return result


def verify_and_linearize_all(
    receipt: RolloutReceipt,
    snapshots: Sequence[StagedCallBaseSnapshot],
    *,
    summary_think_end_token_id: int | None = None,
    summary_tool_call_token_id: int | None = None,
) -> LinearizedRollout:
    """Verify once and linearize every publishable chain of the manifest forest.

    ``rows[0]`` is the receipt's declared terminal chain, built exactly as
    :func:`verify_and_linearize` builds it (and subject to the same errors).
    Every other root is first checked for being a dead retry (an unextended
    root beside an extended one under the same rewrite boundary or with the
    same prompt tokens is ``abandoned_root``; a childless root with a prompt
    of its own is a genuine single-call session and is published), then
    descended to its leaf (a surviving fork is ``ambiguous_leaf``),
    de-duplicated by the leaf's cumulative hash (an identical retry is
    ``abandoned_root``) and linearized root-to-leaf with the same per-chain
    checks. A per-chain custody failure
    on a non-terminal chain skips that chain with the error code; the
    terminal chain's failures raise.

    Every manifest row, on every chain, first passes the same receipt-level
    checks as in :func:`verify_and_linearize`, including the staging-owner
    check: a row a checkpoint restore carried over from an earlier attempt of
    the rollout (``CallRecord.source_capture_key``) is verified against the snapshot
    staged under that attempt, and a missing or foreign owner fails the whole
    receipt rather than one chain.

    Placement: the terminal's rewrite sequence (its root, the roots it was
    rebased onto, transitively) is numbered ``segment_index`` 0.. from the
    first segment; its chains are ``compaction_segment`` except a single-call
    rebased root that another root was rebased onto (``compaction_summary``).
    Every root off that sequence is a ``subagent`` with ``segment_index`` 0.
    Rows follow the terminal, then the sequence in segment order, then the
    other roots by admission time (unstamped last) and manifest position.
    A verified summary fork also emits the retained branch immediately after
    its segment, with shared loss masked. Missing segments or broken summary
    links fail the entire reconstruction. When the policy vocabulary has
    dedicated control tokens, supply their IDs to reject malformed Claude
    summaries even when only their visible text reached the next request.
    """
    records_by_id, snapshots_by_id = _verify_receipt_and_snapshots(receipt, snapshots)
    terminal_chain = _terminal_chain(receipt, records_by_id)
    terminal_root_id = terminal_chain[0].model_call_id
    terminal_call_ids = {record.model_call_id for record in terminal_chain}

    manifest = list(receipt.manifest)
    roots = [record for record in manifest if record.parent_call_id is None]
    children = children_by_parent(manifest)
    boundary_roots = roots_by_boundary(manifest)
    root_of = _root_of(records_by_id)
    sequence = _terminal_sequence(terminal_root_id, _previous_roots(roots, root_of))
    sequence_position = {root_id: position for position, root_id in enumerate(sequence)}
    abandoned = _abandoned_roots(
        roots, children, boundary_roots, _root_prompts(roots, snapshots_by_id), terminal_root_id
    )
    order_key = root_order_key(manifest)
    others = sorted((root for root in roots if root.model_call_id not in sequence_position), key=order_key)
    ordered_roots = [records_by_id[root_id] for root_id in sequence[:-1]] + others

    rows: list[LinearizedRow] = [
        _linearize_chain(
            receipt,
            records_by_id,
            snapshots_by_id,
            terminal_chain[-1].model_call_id,
            chain_index=0,
            chain_kind=CHAIN_KIND_TERMINAL,
            segment_index=sequence_position[terminal_root_id],
            boundary_parent_call_id=terminal_chain[0].boundary_parent_call_id,
        )
    ]
    skipped: list[SkippedChain] = []
    published_hashes = {terminal_chain[-1].cumulative_hash}
    for root in ordered_roots:
        root_id = root.model_call_id
        if root_id in abandoned:
            skipped.append(SkippedChain(root_id, SKIP_ABANDONED_ROOT))
            continue
        leaf_id = descend_to_leaf(root_id, children, boundary_roots)
        if leaf_id is None:
            skipped.append(SkippedChain(root_id, SKIP_AMBIGUOUS_LEAF))
            continue
        if leaf_id in terminal_call_ids:
            # Distinct roots own disjoint trees; this only guards a caller
            # that hands in a terminal chain rooted elsewhere.
            skipped.append(SkippedChain(root_id, SKIP_LEAF_ON_TERMINAL_CHAIN))
            continue
        leaf_hash = records_by_id[leaf_id].cumulative_hash
        if leaf_hash in published_hashes:
            # Byte-identical retry of a published chain: training it twice
            # would double-count the same tokens.
            skipped.append(SkippedChain(root_id, SKIP_ABANDONED_ROOT))
            continue
        position = sequence_position.get(root_id)
        if position is None:
            kind = CHAIN_KIND_SUBAGENT
            segment_index = 0
        elif leaf_id == root_id and root.boundary_parent_call_id is not None and boundary_roots.get(root_id):
            kind = CHAIN_KIND_COMPACTION_SUMMARY
            segment_index = position
        else:
            kind = CHAIN_KIND_COMPACTION_SEGMENT
            segment_index = position
        try:
            row = _linearize_chain(
                receipt,
                records_by_id,
                snapshots_by_id,
                leaf_id,
                chain_index=len(rows),
                chain_kind=kind,
                segment_index=segment_index,
                boundary_parent_call_id=root.boundary_parent_call_id,
            )
        except RebuildError as error:
            # The terminal chain was verified on its own above; a corrupt
            # secondary chain says nothing about the canonical row.
            skipped.append(SkippedChain(root_id, error.code))
            continue
        published_hashes.add(leaf_hash)
        rows.append(row)

    return LinearizedRollout(
        rows=_include_summary_forks(
            receipt,
            records_by_id,
            snapshots_by_id,
            sequence,
            abandoned,
            rows,
            summary_think_end_token_id=summary_think_end_token_id,
            summary_tool_call_token_id=summary_tool_call_token_id,
        ),
        skipped=skipped,
        num_roots=len(roots),
        num_boundary_roots=sum(1 for root in roots if root.boundary_parent_call_id is not None),
    )


def linearize(
    rollout_id: str,
    snapshots: list[StagedCallBaseSnapshot],
    manifest: list[CallRecord],
    *,
    terminal_hint: str | None = None,
) -> LinearizedRow:
    """Compatibility wrapper that still executes the production verifier."""
    if terminal_hint is None:
        # ``RolloutReceipt`` rejects an unpoisoned receipt without a terminal;
        # surface the same rebuild failure the verifier reports for that case.
        raise _fail("missing_terminal", "successful receipt has no terminal call")
    receipt = RolloutReceipt(
        capture_key=rollout_id,
        terminal_model_call_id=terminal_hint,
        manifest=manifest,
        terminal_selection="declared",
    )
    return verify_and_linearize(receipt, snapshots)
