# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Heuristic terminal-call selection over token-free manifest rows."""

from __future__ import annotations

from nemo_gym.models.token_capture.staging.digest import EMPTY_EXTRAS_DIGEST
from nemo_gym.models.token_capture.staging.records import CallRecord
from nemo_gym.models.token_capture.staging.terminal import TerminalSelection, select_terminal_call


DIGEST = "b" * 64


def _row(
    model_call_id: str,
    *,
    parent_call_id: str | None = None,
    prev_len: int = 0,
    admitted_at: float | None = None,
) -> CallRecord:
    return CallRecord(
        model_call_id=model_call_id,
        parent_call_id=parent_call_id,
        prev_len=prev_len,
        delta_len=10,
        cum_len=prev_len + 10,
        weight_version=1,
        digest=DIGEST,
        extras_digest=EMPTY_EXTRAS_DIGEST,
        staging_key=f"r1/{model_call_id}",
        mode="text" if parent_call_id is None else "token_in",
        chain_hash=DIGEST,
        cumulative_hash=DIGEST,
        response_id=f"chatcmpl-{model_call_id}",
        admitted_at=admitted_at,
    )


def _chain(*call_ids: str, start_at: float = 100.0) -> list[CallRecord]:
    rows = []
    parent = None
    prev_len = 0
    for offset, call_id in enumerate(call_ids):
        rows.append(_row(call_id, parent_call_id=parent, prev_len=prev_len, admitted_at=start_at + offset))
        parent = call_id
        prev_len += 10
    return rows


def test_empty_manifest_selects_nothing():
    assert select_terminal_call([]) == TerminalSelection(None, "no_records")


def test_single_linear_chain_selects_the_leaf():
    rows = _chain("c1", "c2", "c3")
    assert select_terminal_call(rows) == TerminalSelection("c3", "selected")


def test_abandoned_mid_rollout_retry_is_eliminated():
    rows = _chain("c1", "c2", "c3")
    # A retry sibling of c2 that the harness abandoned: same parent, no child.
    rows.append(_row("c2-retry", parent_call_id="c1", prev_len=10, admitted_at=101.5))
    assert select_terminal_call(rows) == TerminalSelection("c3", "selected")


def test_retry_of_the_final_call_is_ambiguous():
    rows = [
        _row("c1", admitted_at=100.0),
        _row("c2", parent_call_id="c1", prev_len=10, admitted_at=101.0),
        _row("c2-retry", parent_call_id="c1", prev_len=10, admitted_at=101.5),
    ]
    assert select_terminal_call(rows) == TerminalSelection(None, "ambiguous_terminal")


def test_two_abandoned_siblings_under_the_last_fork_are_ambiguous():
    rows = _chain("c1", "c2", "c3")
    rows.append(_row("c4-a", parent_call_id="c3", prev_len=30, admitted_at=104.0))
    rows.append(_row("c4-b", parent_call_id="c3", prev_len=30, admitted_at=105.0))
    assert select_terminal_call(rows) == TerminalSelection(None, "ambiguous_terminal")


def test_two_roots_earliest_admission_wins():
    main = _chain("m1", "m2", start_at=100.0)
    aux = _chain("a1", "a2", start_at=200.0)
    assert select_terminal_call(main + aux) == TerminalSelection("m2", "selected")
    # Order in the manifest does not matter; the timestamps do.
    assert select_terminal_call(aux + main) == TerminalSelection("m2", "selected")


def test_extended_root_beats_an_abandoned_earlier_root():
    abandoned_root = [_row("r0", admitted_at=50.0)]
    main = _chain("m1", "m2", start_at=100.0)
    assert select_terminal_call(abandoned_root + main) == TerminalSelection("m2", "selected")


def test_root_timestamp_tie_breaks_by_manifest_order():
    first = _chain("m1", "m2", start_at=100.0)
    second = _chain("n1", "n2", start_at=100.0)
    assert select_terminal_call(first + second) == TerminalSelection("m2", "selected")
    assert select_terminal_call(second + first) == TerminalSelection("n2", "selected")


def test_all_unstamped_rows_fall_back_to_manifest_order():
    main = [_row("m1"), _row("m2", parent_call_id="m1", prev_len=10)]
    aux = [_row("a1"), _row("a2", parent_call_id="a1", prev_len=10)]
    assert select_terminal_call(main + aux) == TerminalSelection("m2", "selected")


def test_mixed_stamped_and_unstamped_roots_prefer_the_stamped_root():
    unstamped = [_row("u1")]
    stamped = _chain("s1", start_at=999.0)
    # The unstamped root sorts last even though it appears first.
    assert select_terminal_call(unstamped + stamped) == TerminalSelection("s1", "selected")


def test_deep_chain_with_dead_side_branch_selects_the_main_leaf():
    rows = _chain("c1", "c2", "c3", "c4")
    rows.append(_row("side", parent_call_id="c2", prev_len=20, admitted_at=150.0))
    assert select_terminal_call(rows) == TerminalSelection("c4", "selected")


def test_two_extended_branches_are_ambiguous():
    rows = _chain("c1", "c2")
    rows.append(_row("d2", parent_call_id="c1", prev_len=10, admitted_at=101.5))
    rows.append(_row("d3", parent_call_id="d2", prev_len=20, admitted_at=102.5))
    rows.append(_row("c3", parent_call_id="c2", prev_len=20, admitted_at=102.0))
    assert select_terminal_call(rows) == TerminalSelection(None, "ambiguous_terminal")


def test_orphaned_row_selects_nothing():
    rows = _chain("c1", "c2")
    rows.append(_row("lost", parent_call_id="ghost", prev_len=10, admitted_at=103.0))
    assert select_terminal_call(rows) == TerminalSelection(None, "orphaned_row")


def test_cyclic_rows_select_nothing():
    rows = [
        _row("c1", parent_call_id="c2", prev_len=10),
        _row("c2", parent_call_id="c1", prev_len=10),
    ]
    assert select_terminal_call(rows) == TerminalSelection(None, "no_root")


def test_duplicate_call_ids_select_nothing():
    rows = _chain("c1", "c2") + _chain("c1", start_at=300.0)
    assert select_terminal_call(rows) == TerminalSelection(None, "duplicate_call_id")


# ---------------------------------------------------------------------------
# Context-rewrite (compaction) boundaries: the walk follows the session.
# ---------------------------------------------------------------------------

from nemo_gym.models.token_capture.staging.terminal import (  # noqa: E402
    children_by_parent,
    descend_to_leaf,
    prefer_rebased,
    roots_by_boundary,
)


def _rebased_root(model_call_id: str, *, boundary: str, admitted_at: float | None = None) -> CallRecord:
    base = _row(model_call_id, admitted_at=admitted_at).model_dump()
    return CallRecord(**{**base, "boundary_parent_call_id": boundary})


def _rebased_chain(*call_ids: str, boundary: str, start_at: float) -> list[CallRecord]:
    rows = _chain(*call_ids, start_at=start_at)
    rows[0] = _rebased_root(call_ids[0], boundary=boundary, admitted_at=start_at)
    return rows


def test_boundary_link_continues_to_the_rebased_chain_leaf():
    first = _chain("c1", "c2", "s1", start_at=100.0)  # s1 = compaction summary call
    second = _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    assert select_terminal_call(first + second) == TerminalSelection("t1", "selected")
    # Manifest order does not matter.
    assert select_terminal_call(second + first) == TerminalSelection("t1", "selected")


def test_without_a_boundary_the_earliest_root_still_wins():
    first = _chain("c1", "c2", "s1", start_at=100.0)
    second = _chain("r1", "t1", start_at=110.0)  # same shape, no boundary: an unrelated root
    assert select_terminal_call(first + second) == TerminalSelection("s1", "selected")
    assert select_terminal_call(second + first) == TerminalSelection("s1", "selected")


def test_three_segments_end_at_the_last_segment_leaf():
    rows = (
        _chain("a1", "a2", start_at=100.0)
        + _rebased_chain("b1", "b2", boundary="a2", start_at=110.0)
        + _rebased_chain("c1", "c2", "c3", boundary="b2", start_at=120.0)
    )
    assert select_terminal_call(rows) == TerminalSelection("c3", "selected")


def test_single_call_rebased_root_is_the_terminal():
    rows = _chain("c1", "s1", start_at=100.0) + [_rebased_root("r1", boundary="s1", admitted_at=110.0)]
    assert select_terminal_call(rows) == TerminalSelection("r1", "selected")


def test_subagent_root_does_not_disturb_the_boundary_walk():
    main = _chain("c1", "c2", "s1", start_at=100.0)
    sub = _chain("u1", "u2", start_at=101.5)
    post = _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    assert select_terminal_call(main + sub + post) == TerminalSelection("t1", "selected")


def test_abandoned_retry_beside_the_summary_call_is_eliminated_by_the_boundary():
    rows = _chain("c1", "s1", start_at=100.0)
    rows.append(_row("s1-retry", parent_call_id="c1", prev_len=10, admitted_at=101.5))
    rows += _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")


def test_two_rebased_roots_under_one_boundary_prefer_the_extended_one():
    rows = _chain("c1", "s1", start_at=100.0)
    rows.append(_rebased_root("r1-abandoned", boundary="s1", admitted_at=105.0))
    rows += _rebased_chain("r1", "t1", boundary="s1", start_at=106.0)
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")


def test_two_extended_rebased_roots_under_one_boundary_are_ambiguous():
    rows = _chain("c1", "s1", start_at=100.0)
    rows += _rebased_chain("r1", "t1", boundary="s1", start_at=105.0)
    rows += _rebased_chain("r2", "t2", boundary="s1", start_at=106.0)
    assert select_terminal_call(rows) == TerminalSelection(None, "ambiguous_terminal")


def test_boundary_naming_an_absent_call_is_ignored():
    rows = _chain("c1", "c2", start_at=100.0) + _rebased_chain("r1", "t1", boundary="ghost", start_at=110.0)
    assert select_terminal_call(rows) == TerminalSelection("c2", "selected")


def test_boundary_loop_terminates_at_the_last_reached_leaf():
    # Not producible by admission order; the guard keeps the walk finite.
    rows = _rebased_chain("c1", "s1", boundary="t1", start_at=100.0) + _rebased_chain(
        "r1", "t1", boundary="s1", start_at=110.0
    )
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")


def test_roots_by_boundary_and_descend_to_leaf_helpers():
    rows = _chain("c1", "s1", start_at=100.0)
    rows.append(_row("s1-retry", parent_call_id="c1", prev_len=10, admitted_at=101.5))
    rows += _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    by_boundary = roots_by_boundary(rows)
    assert list(by_boundary) == ["s1"]
    assert [record.model_call_id for record in by_boundary["s1"]] == ["r1"]
    children = children_by_parent(rows)
    # Without boundary knowledge the fork under c1 is ambiguous; with it, s1 survives.
    assert descend_to_leaf("c1", children) is None
    assert descend_to_leaf("c1", children, by_boundary) == "s1"
    assert descend_to_leaf("r1", children, by_boundary) == "t1"


# ---------------------------------------------------------------------------
# Three roots per compaction (summary call rebased onto the last head call,
# post-compaction root rebased onto the summary call), multi-hop sequences.
# ---------------------------------------------------------------------------


def test_summary_root_rebased_onto_the_chain_leaf_is_followed_to_the_post_compaction_leaf():
    rows = (
        _chain("c1", "c2", start_at=100.0)
        + [_rebased_root("s1", boundary="c2", admitted_at=110.0)]
        + _rebased_chain("r1", "t1", boundary="s1", start_at=120.0)
    )
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")
    assert select_terminal_call(list(reversed(rows))) == TerminalSelection("t1", "selected")


def test_summary_rebased_mid_chain_supersedes_the_retained_tail():
    # Stock OpenCode keeps a tail (c3, c4) out of the summary input: the summary is rebased onto c2.
    rows = (
        _chain("c1", "c2", "c3", "c4", start_at=100.0)
        + [_rebased_root("s1", boundary="c2", admitted_at=110.0)]
        + _rebased_chain("r1", "t1", boundary="s1", start_at=120.0)
    )
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")
    # Cap case: no post-compaction chain; the summary call (last call of the session) is the terminal.
    capped = _chain("c1", "c2", "c3", "c4", start_at=100.0) + [_rebased_root("s1", boundary="c2", admitted_at=110.0)]
    assert select_terminal_call(capped) == TerminalSelection("s1", "selected")


def test_two_compactions_with_three_roots_each_end_at_the_last_segment_leaf():
    rows = (
        _chain("a1", "a2", start_at=100.0)
        + [_rebased_root("s1", boundary="a2", admitted_at=110.0)]
        + _rebased_chain("b1", "b2", boundary="s1", start_at=120.0)
        + [_rebased_root("s2", boundary="b2", admitted_at=130.0)]
        + _rebased_chain("c1", "c2", "c3", boundary="s2", start_at=140.0)
    )
    assert select_terminal_call(rows) == TerminalSelection("c3", "selected")
    # Cap after the second summary: s2 is the terminal.
    assert select_terminal_call(rows[:-3]) == TerminalSelection("s2", "selected")


def test_retry_fork_at_the_rebased_summary_prefers_the_continued_attempt():
    rows = _chain("c1", "c2", start_at=100.0)
    rows.append(_rebased_root("s1", boundary="c2", admitted_at=110.0))  # attempt the client never saw
    rows.append(_rebased_root("s1x", boundary="c2", admitted_at=111.0))  # retried summary
    rows += _rebased_chain("r1", "t1", boundary="s1x", start_at=120.0)
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")
    # Without a continuation both summary attempts are childless: ambiguous (a witness must decide).
    assert select_terminal_call(rows[:-2]) == TerminalSelection(None, "ambiguous_terminal")


def test_token_child_summary_beside_a_retained_tail_prefers_the_rebased_child():
    # Short tool outputs: the summary verified as a plain continuation of c2 (token child) next to the tail c3.
    rows = _chain("c1", "c2", "c3", start_at=100.0)
    rows.append(_row("sm", parent_call_id="c2", prev_len=20, admitted_at=110.0))
    rows += _rebased_chain("r1", "t1", boundary="sm", start_at=120.0)
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")
    # Even when the tail itself is extended (c3 -> c4), the rebased child is the session's path.
    rows.append(_row("c4", parent_call_id="c3", prev_len=30, admitted_at=103.0))
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")
    children = children_by_parent(rows)
    by_boundary = roots_by_boundary(rows)
    assert descend_to_leaf("c1", children) == "c4"  # without boundary knowledge the extended tail wins
    assert descend_to_leaf("c1", children, by_boundary) == "sm"


def test_prefer_rebased_keeps_the_pool_unless_exactly_one_sibling_is_continued():
    rows = _chain("c1", "c2", start_at=100.0)
    rows.append(_row("d2", parent_call_id="c1", prev_len=10, admitted_at=101.5))
    pool = [rows[1], rows[2]]
    assert prefer_rebased(pool, {}) == pool
    assert prefer_rebased(pool, {"c2": [_rebased_root("r1", boundary="c2")]}) == [rows[1]]
    both = {"c2": [_rebased_root("r1", boundary="c2")], "d2": [_rebased_root("r2", boundary="d2")]}
    assert prefer_rebased(pool, both) == pool
    assert prefer_rebased(pool[:1], both) == pool[:1]


def test_compacted_subagent_does_not_disturb_the_main_walk():
    main = _chain("m1", "m2", start_at=100.0)
    sub = _chain("u1", "u2", start_at=101.0)
    sub += [_rebased_root("su1", boundary="u2", admitted_at=105.0)]
    sub += _rebased_chain("v1", "v2", boundary="su1", start_at=106.0)
    assert select_terminal_call(main + sub) == TerminalSelection("m2", "selected")
    # And the compacted main session is not disturbed by a plain subagent admitted in between.
    rows = (
        _chain("c1", "c2", start_at=100.0)
        + _chain("u1", "u2", start_at=101.0)
        + [_rebased_root("s1", boundary="c2", admitted_at=110.0)]
        + _rebased_chain("r1", "t1", boundary="s1", start_at=120.0)
    )
    assert select_terminal_call(rows) == TerminalSelection("t1", "selected")


def test_mid_chain_boundary_is_followed_and_a_self_cycle_ends_at_the_leaf():
    # Self-cycle: a root rebased onto its own descendant (not producible; the record validator allows it).
    rows = _chain("r0", "r1", "r2", start_at=100.0)
    rows[0] = _rebased_root("r0", boundary="r2", admitted_at=100.0)
    assert select_terminal_call(rows) == TerminalSelection("r2", "selected")
    # Mid-chain boundary: s0 rebased onto r1 while r1 has the token child r2 -> the rewrite is followed.
    rows = _chain("r0", "r1", "r2", start_at=100.0) + _rebased_chain("s0", "s1", boundary="r1", start_at=110.0)
    assert select_terminal_call(rows) == TerminalSelection("s1", "selected")


def test_two_tree_boundary_cycle_depends_on_admission_order():
    # Not producible by admission order (the second boundary names a call committed after its own root).
    a = _rebased_chain("c1", "s1", boundary="t1", start_at=100.0)
    b = _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    assert select_terminal_call(a + b) == TerminalSelection("t1", "selected")
    a2 = _rebased_chain("c1", "s1", boundary="t1", start_at=120.0)
    assert select_terminal_call(a2 + b) == TerminalSelection("s1", "selected")


def test_subagent_root_admitted_before_the_main_root_wins_the_heuristic():
    # Not an OpenCode shape (subagents are spawned later): the heuristic is pure admission order.
    main = _chain("m1", "m2", "s1", start_at=100.0)
    sub = _chain("u1", "u2", start_at=99.0)
    post = _rebased_chain("r1", "t1", boundary="s1", start_at=110.0)
    assert select_terminal_call(main + sub + post) == TerminalSelection("u2", "selected")


def test_main_root_extended_only_by_a_boundary_is_still_preferred():
    rows = [_row("r0", admitted_at=100.0)]  # childless main root: its only continuation is the rewrite
    rows += _chain("u1", "u2", start_at=101.0)
    rows += _rebased_chain("s0", "s1", boundary="r0", start_at=110.0)
    assert select_terminal_call(rows) == TerminalSelection("s1", "selected")
