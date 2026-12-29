# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select a terminal call when the harness did not identify one.

The selector follows ``parent_call_id`` links in the manifest.
It ignores an abandoned leaf when a sibling has descendants.
It returns no result when more than one terminal call remains possible.

A context rewrite (OpenCode compaction) starts a new ``text`` root whose
``boundary_parent_call_id`` names the committed call it was rebased onto. That
link carries no tokens, but it does continue the *session*: once the walk
reaches a call that some root is rebased onto, it resumes from that root, so
the heuristic terminal of a compacted session is the leaf of its last segment.
A rewrite may be rebased onto a call in the middle of a chain (stock OpenCode
keeps a tail of recent turns out of the summary input; the summary call is
then rebased onto the last call of the head) and the sequence may take several
hops (pre-compaction chain -> summary call -> post-compaction chain -> ...).

This function does not inspect token data.
``verify_and_linearize`` validates the selected chain before training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from nemo_gym.models.token_capture.staging.records import (
    TERMINAL_AMBIGUOUS,
    TERMINAL_DUPLICATE_CALL_ID,
    TERMINAL_NO_RECORDS,
    TERMINAL_NO_ROOT,
    TERMINAL_ORPHANED_ROW,
    TERMINAL_SELECTED,
    CallRecord,
)


# Local aliases: the selection vocabulary lives with the wire schemas.
SELECTED = TERMINAL_SELECTED
NO_RECORDS = TERMINAL_NO_RECORDS
DUPLICATE_CALL_ID = TERMINAL_DUPLICATE_CALL_ID
ORPHANED_ROW = TERMINAL_ORPHANED_ROW
NO_ROOT = TERMINAL_NO_ROOT
AMBIGUOUS_TERMINAL = TERMINAL_AMBIGUOUS


@dataclass(frozen=True)
class TerminalSelection:
    """The inferred terminal call, or the reason none could be chosen."""

    terminal_model_call_id: str | None
    reason: str


def root_order_key(records: Sequence[CallRecord]) -> Callable[[CallRecord], tuple]:
    """Order candidate roots by admission time, unstamped rows last.

    ``admitted_at`` is absent on rows written before the column existed and on
    any path that fails to thread it; those rows sort after every stamped row.
    Manifest position breaks exact-timestamp ties (ledger append order is the
    commit order), which also makes the all-unstamped case deterministic.
    """
    index_by_id = {record.model_call_id: position for position, record in enumerate(records)}

    def key(record: CallRecord) -> tuple:
        return (
            record.admitted_at is None,
            record.admitted_at if record.admitted_at is not None else 0.0,
            index_by_id[record.model_call_id],
        )

    return key


# Historical private spelling, kept for in-tree callers.
_root_order_key = root_order_key


def children_by_parent(records: Sequence[CallRecord]) -> dict[str, list[CallRecord]]:
    """Map each call to its token-linked children, in manifest order."""
    children: dict[str, list[CallRecord]] = {}
    for record in records:
        if record.parent_call_id is not None:
            children.setdefault(record.parent_call_id, []).append(record)
    return children


def roots_by_boundary(records: Sequence[CallRecord]) -> dict[str, list[CallRecord]]:
    """Map each call named as a context-rewrite boundary to the roots rebased onto it.

    Only parentless rows can carry ``boundary_parent_call_id`` (the record
    validator enforces it). Lists keep manifest order; a retry of the first
    post-rewrite call yields two roots under the same boundary.
    """
    by_boundary: dict[str, list[CallRecord]] = {}
    for record in records:
        if record.parent_call_id is None and record.boundary_parent_call_id is not None:
            by_boundary.setdefault(record.boundary_parent_call_id, []).append(record)
    return by_boundary


def survivors(
    candidates: Sequence[CallRecord],
    children: Mapping[str, Sequence[CallRecord]],
    boundary_roots: Mapping[str, Sequence[CallRecord]] | None = None,
) -> list[CallRecord]:
    """Keep the candidates that were extended; fall back to all of them.

    A call is extended when it has token-linked children or when some root was
    rebased onto its output (a rewrite boundary continues the session even
    though it shares no tokens). An abandoned sibling is only eliminated when
    another candidate was extended.
    """
    boundary_roots = boundary_roots or {}
    extended = [
        record
        for record in candidates
        if children.get(record.model_call_id) or boundary_roots.get(record.model_call_id)
    ]
    return extended or list(candidates)


def prefer_rebased(
    pool: Sequence[CallRecord],
    boundary_roots: Mapping[str, Sequence[CallRecord]] | None = None,
) -> list[CallRecord]:
    """Among several surviving siblings, keep the single one a rewrite continues.

    When a context rewrite is rebased onto one sibling (a summary call that was
    itself a token child) while another sibling only has token descendants
    (the retained tail of the old context), the session went through the
    rewrite: the rebased sibling is the path, the tail is a dead branch. With
    zero or several rebased siblings the pool is returned unchanged.
    """
    boundary_roots = boundary_roots or {}
    if len(pool) <= 1:
        return list(pool)
    rebased = [record for record in pool if boundary_roots.get(record.model_call_id)]
    return rebased if len(rebased) == 1 else list(pool)


def descend_to_leaf(
    root_id: str,
    children: Mapping[str, Sequence[CallRecord]],
    boundary_roots: Mapping[str, Sequence[CallRecord]] | None = None,
) -> str | None:
    """Walk token links from ``root_id`` to a unique leaf; ``None`` when ambiguous.

    At each level children with descendants (or a rebased continuation) are
    preferred over childless siblings, and a single sibling carrying a rebased
    continuation is preferred over siblings with only token descendants; more
    than one surviving child is ambiguous. Boundary links are consulted only
    to rank siblings, never followed: the walk stays inside one token-linked
    chain (the rebuild linearizes one chain per root).
    """
    node_id = root_id
    while True:
        candidates = children.get(node_id) or []
        if not candidates:
            return node_id
        pool = prefer_rebased(survivors(candidates, children, boundary_roots), boundary_roots)
        if len(pool) > 1:
            return None
        node_id = pool[0].model_call_id


def select_terminal_call(records: Sequence[CallRecord]) -> TerminalSelection:
    """Select a terminal call from parent links when the harness did not provide one.

    Records may contain multiple roots and branches.
    A root with children is preferred over roots without children.
    Remaining roots are ordered by admission time and then manifest position.
    At each subsequent level, children with descendants are preferred over childless siblings.
    Selection continues when exactly one preferred child remains.
    If multiple preferred children remain, no terminal call is returned.
    When the walk reaches a call that a later root was rebased onto (a context
    rewrite), it resumes from that root -- before any token child of that call,
    because the rewrite was issued after every continuation of the old context
    and those children are the tail the rewrite replaced. The terminal of a
    compacted session is therefore the leaf of its last segment, however many
    rewrites it went through. Two rebased roots under the same boundary are
    ranked like siblings and are ambiguous when both survive.
    """
    if not records:
        return TerminalSelection(None, NO_RECORDS)

    by_id = {record.model_call_id: record for record in records}
    if len(by_id) != len(records):
        return TerminalSelection(None, DUPLICATE_CALL_ID)
    for record in records:
        if record.parent_call_id is not None and record.parent_call_id not in by_id:
            return TerminalSelection(None, ORPHANED_ROW)

    children = children_by_parent(records)
    roots = [record for record in records if record.parent_call_id is None]
    if not roots:
        # Every row names a present parent: the graph is cyclic.
        return TerminalSelection(None, NO_ROOT)
    boundary_roots = roots_by_boundary(records)

    key = root_order_key(records)
    node_id = min(survivors(roots, children, boundary_roots), key=key).model_call_id
    visited_roots = {node_id}
    while True:
        # A root rebased onto this call continues the session past the rewrite
        # and supersedes the call's token children (the tail of the old context).
        continuations = [
            record for record in boundary_roots.get(node_id, []) if record.model_call_id not in visited_roots
        ]
        if continuations:
            pool = survivors(continuations, children, boundary_roots)
            if len(pool) > 1:
                return TerminalSelection(None, AMBIGUOUS_TERMINAL)
            node_id = pool[0].model_call_id
            visited_roots.add(node_id)
            continue
        candidates = children.get(node_id) or []
        if not candidates:
            return TerminalSelection(node_id, SELECTED)
        pool = prefer_rebased(survivors(candidates, children, boundary_roots), boundary_roots)
        if len(pool) > 1:
            return TerminalSelection(None, AMBIGUOUS_TERMINAL)
        node_id = pool[0].model_call_id
