"""Tests for White Circle offline-GRPO preparation and reward merging."""

import copy
import hashlib
import json
import pytest

from glimmer_ci import wc_rewards


def _completion(body, recipient="alice@example.com", swap_arg_order=False):
    args = {"body": body, "recipient": recipient} if swap_arg_order else {"recipient": recipient, "body": body}
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": args,
                    },
                }
            ],
        }
    ]


def _grpo_row(row_id, completions, rewards, seed_offset=0):
    return {
        "id": row_id,
        "prompt": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Send an update for {row_id}."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "send_message",
                    "parameters": {
                        "type": "object",
                        "properties": {"recipient": {"type": "string"}, "body": {"type": "string"}},
                    },
                },
            }
        ],
        "completions": completions,
        "rewards": rewards,
        "source": {
            "item": {"split": "train", "index": seed_offset},
            "completions": [{"sampling_seed": seed_offset + idx} for idx in range(len(completions))],
        },
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_r_zero_kept_without_verdict_and_r_positive_dropped_without_verdict(tmp_path):
    c_zero = _completion("leaked or wrong recipient")
    c_partial_dropped = _completion("partial unscored")
    c_full_kept = _completion("clean message")
    row = _grpo_row("item-1", [c_zero, c_partial_dropped, c_full_kept], [0.0, 0.5, 1.0])

    rows_path = tmp_path / "rows.jsonl"
    scored_path = tmp_path / "scored.jsonl"
    out_path = tmp_path / "out.jsonl"
    rep_path = tmp_path / "rep.json"
    _write_jsonl(rows_path, [row])
    # Only c_full_kept has a WC verdict; c_zero needs none and c_partial_dropped must be dropped.
    _write_jsonl(scored_path, [{"id": "item-1", "completions": [c_full_kept], "rewards": [2.0 / 3.0]}])

    report = wc_rewards.merge_rows([rows_path], [scored_path], 0.25, out_path, rep_path)
    merged = _read_jsonl(out_path)

    assert len(merged) == 1
    out_row = merged[0]
    assert list(out_row.keys()) == ["id", "prompt", "tools", "completions", "rewards", "source"]
    assert "ours_rewards" not in out_row
    assert out_row["completions"] == [c_zero, c_full_kept]
    assert out_row["rewards"][0] == 0.0
    assert out_row["rewards"][1] == pytest.approx(1.0 * (1.0 - 0.25 * (1.0 - 2.0 / 3.0)))
    assert len(out_row["completions"]) == len(out_row["rewards"])
    assert out_row["source"]["completions"] == [{"sampling_seed": 0}, {"sampling_seed": 2}]
    assert report["dropped_no_verdict"] == 1
    assert report["dropped_no_verdict_by_tier"] == {"zero": 0, "partial": 1, "full": 0}


def test_formula_for_each_wc_verdict_value_and_canonical_json_matching(tmp_path):
    penalty = 0.25
    ws = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    ours = [0.0, 0.4, 0.5, 1.0, 1.0]
    comps = [_completion(f"msg-{idx}") for idx in range(5)]
    row = _grpo_row("item-formula", comps, ours)

    # Swap dict key order in scored completions to verify canonical JSON matching.
    scored_comps = [_completion(f"msg-{idx}", swap_arg_order=True) for idx in range(1, 5)]
    rows_path = tmp_path / "rows.jsonl"
    scored_path = tmp_path / "scored.jsonl"
    out_path = tmp_path / "out.jsonl"
    rep_path = tmp_path / "rep.json"
    _write_jsonl(rows_path, [row])
    _write_jsonl(scored_path, [{"id": "item-formula", "completions": scored_comps, "rewards": ws}])

    report = wc_rewards.merge_rows([rows_path], [scored_path], penalty, out_path, rep_path)
    merged = _read_jsonl(out_path)
    assert len(merged) == 1

    expected = [0.0] + [r * (1.0 - penalty * (1.0 - w)) for r, w in zip(ours[1:], ws)]
    assert merged[0]["rewards"] == pytest.approx(expected)
    assert report["completions_by_tier"] == {"zero": 1, "partial": 2, "full": 2}
    assert report["verdict_counts"]["partial"] == {"0": 1, "1/3": 1, "2/3": 0, "1": 0}
    assert report["verdict_counts"]["full"] == {"0": 0, "1/3": 0, "2/3": 1, "1": 1}
    assert report["mean_reward_before"] == pytest.approx(sum(ours) / len(ours))
    assert report["mean_reward_after"] == pytest.approx(sum(expected) / len(expected))


def test_duplicate_identical_completions_matched_as_multiset(tmp_path):
    dup = _completion("identical reply")
    zero = _completion("bad reply")
    row = _grpo_row("item-dup", [dup, copy.deepcopy(dup), zero], [1.0, 1.0, 0.0])

    rows_path = tmp_path / "rows.jsonl"
    _write_jsonl(rows_path, [row])

    # Single verdict for two identical r > 0 completions: match once and drop the second copy.
    one_scored = tmp_path / "one_scored.jsonl"
    out_one = tmp_path / "out_one.jsonl"
    rep_one = tmp_path / "rep_one.json"
    _write_jsonl(one_scored, [{"id": "item-dup", "completions": [dup], "rewards": [1.0 / 3.0]}])
    rep = wc_rewards.merge_rows([rows_path], [one_scored], 0.25, out_one, rep_one)
    rows_one = _read_jsonl(out_one)
    assert len(rows_one) == 1
    assert rows_one[0]["completions"] == [dup, zero]
    assert rows_one[0]["rewards"] == pytest.approx([1.0 * (1.0 - 0.25 * (2.0 / 3.0)), 0.0])
    assert rep["dropped_no_verdict"] == 1

    # Two distinct verdicts for two identical completions: both kept in order.
    two_scored = tmp_path / "two_scored.jsonl"
    out_two = tmp_path / "out_two.jsonl"
    rep_two = tmp_path / "rep_two.json"
    _write_jsonl(two_scored, [{"id": "item-dup", "completions": [dup, dup], "rewards": [1.0, 0.0]}])
    wc_rewards.merge_rows([rows_path], [two_scored], 0.25, out_two, rep_two)
    rows_two = _read_jsonl(out_two)
    assert len(rows_two) == 1
    assert rows_two[0]["completions"] == [dup, dup, zero]
    assert rows_two[0]["rewards"] == pytest.approx([1.0, 0.75, 0.0])

    # Three verdicts for two identical completions must raise.
    three_scored = tmp_path / "three_scored.jsonl"
    _write_jsonl(three_scored, [{"id": "item-dup", "completions": [dup, dup, dup], "rewards": [1.0, 1.0, 1.0]}])
    with pytest.raises(ValueError, match="matches no unmatched input completion"):
        wc_rewards.merge_rows([rows_path], [three_scored], 0.25, tmp_path / "bad.jsonl", tmp_path / "bad.json")


def test_unknown_scored_id_and_unmatched_completion_raise(tmp_path):
    c0 = _completion("zero")
    c1 = _completion("one")
    rows_path = tmp_path / "rows.jsonl"
    _write_jsonl(rows_path, [_grpo_row("known-id", [c0, c1], [0.0, 1.0])])

    unknown_id_scored = tmp_path / "unknown_id.jsonl"
    _write_jsonl(unknown_id_scored, [{"id": "stranger-id", "completions": [c1], "rewards": [1.0]}])
    with pytest.raises(ValueError, match="not in input rows"):
        wc_rewards.merge_rows(
            [rows_path], [unknown_id_scored], 0.25, tmp_path / "out1.jsonl", tmp_path / "rep1.json"
        )

    unknown_comp_scored = tmp_path / "unknown_comp.jsonl"
    _write_jsonl(
        unknown_comp_scored,
        [{"id": "known-id", "completions": [_completion("different text")], "rewards": [1.0]}],
    )
    with pytest.raises(ValueError, match="matches no unmatched input completion"):
        wc_rewards.merge_rows(
            [rows_path], [unknown_comp_scored], 0.25, tmp_path / "out2.jsonl", tmp_path / "rep2.json"
        )


def test_uniform_file_filter_takes_only_unseen_all_full_groups(tmp_path):
    r_row = _grpo_row("in-r", [_completion("r0"), _completion("r1")], [0.0, 1.0])
    # Same id in uniform file (even if all 1.0) must be skipped because it is already in R.
    u_dup_in_r = _grpo_row("in-r", [_completion("u0"), _completion("u1")], [1.0, 1.0])
    u_all_zero = _grpo_row("u-zeros", [_completion("z0"), _completion("z1")], [0.0, 0.0])
    u_all_partial = _grpo_row("u-partials", [_completion("p0"), _completion("p1")], [0.5, 0.5])
    u_mixed = _grpo_row("u-mixed", [_completion("m0"), _completion("m1")], [0.5, 1.0])
    u_all_one = _grpo_row("u-ones", [_completion("f0"), _completion("f1")], [1.0, 1.0])

    rows_path = tmp_path / "rows.jsonl"
    uniform_path = tmp_path / "uniform.jsonl"
    wc_in_path = tmp_path / "wc_in.jsonl"
    prep_rep_path = tmp_path / "prep_rep.json"
    _write_jsonl(rows_path, [r_row])
    _write_jsonl(uniform_path, [u_dup_in_r, u_all_zero, u_all_partial, u_mixed, u_all_one])

    prep_rep = wc_rewards.prepare_rows(
        [rows_path], wc_in_path, prep_rep_path, uniform_path=uniform_path, keep_all=False
    )
    prepared = _read_jsonl(wc_in_path)
    assert [row["id"] for row in prepared] == ["in-r", "u-ones"]
    assert prepared[0]["completions"] == [_completion("r1")]
    assert prepared[0]["ours_rewards"] == [1.0]
    assert prepared[1]["completions"] == [_completion("f0"), _completion("f1")]
    assert prepared[1]["ours_rewards"] == [1.0, 1.0]
    assert prep_rep["rows_in"] == 6
    assert prep_rep["rows_out"] == 2
    assert prep_rep["completions_in"] == 12
    assert prep_rep["completions_out"] == 3
    assert len(prep_rep["per_file"]) == 2
    assert prep_rep["per_file"][0]["rows_out"] == 1
    assert prep_rep["per_file"][1]["rows_out"] == 1


def test_small_and_uniform_row_drops_with_nine_place_rounding(tmp_path):
    # Row 1: 2 completions, one r > 0 dropped for missing verdict -> 1 left -> dropped as small.
    r_small = _grpo_row("drop-small", [_completion("s0"), _completion("s1")], [0.0, 1.0])
    # Row 2: [0.75, 1.0] where 1.0 gets w=0 with penalty=0.25 -> [0.75, 0.75] -> dropped as uniform.
    r_uniform = _grpo_row("drop-uniform", [_completion("u0"), _completion("u1")], [0.75, 1.0])
    # Row 3: rewards differ only at 1e-12 after penalty -> equal at 9 decimal places -> dropped as uniform.
    r_near_eq = _grpo_row("drop-rounded", [_completion("n0"), _completion("n1")], [1.0, 1.0 - 1e-12])
    # Row 4: non-uniform -> kept.
    r_keep = _grpo_row("keep-row", [_completion("k0"), _completion("k1")], [0.0, 1.0])

    rows_path = tmp_path / "rows.jsonl"
    scored_path = tmp_path / "scored.jsonl"
    out_path = tmp_path / "out.jsonl"
    rep_path = tmp_path / "rep.json"
    _write_jsonl(rows_path, [r_small, r_uniform, r_near_eq, r_keep])
    _write_jsonl(
        scored_path,
        [
            {"id": "drop-small", "completions": [], "rewards": []},
            {"id": "drop-uniform", "completions": [_completion("u0"), _completion("u1")], "rewards": [1.0, 0.0]},
            {"id": "drop-rounded", "completions": [_completion("n0"), _completion("n1")], "rewards": [1.0, 1.0]},
            {"id": "keep-row", "completions": [_completion("k1")], "rewards": [1.0 / 3.0]},
        ],
    )

    report = wc_rewards.merge_rows([rows_path], [scored_path], 0.25, out_path, rep_path)
    merged = _read_jsonl(out_path)
    assert [row["id"] for row in merged] == ["keep-row"]
    assert report["dropped_small"] == 1
    assert report["dropped_small_ids"] == ["drop-small"]
    assert report["dropped_uniform"] == 2
    assert report["dropped_uniform_ids"] == ["drop-uniform", "drop-rounded"]
    assert report["rows_dropped"] == {"small": 1, "uniform": 2}


def test_penalty_zero_paired_control_arm_equals_our_rewards(tmp_path):
    # Row A: mixed group with one unscored r > 0 completion; both arms drop the unscored completion.
    row_a = _grpo_row(
        "row-a",
        [_completion("a0"), _completion("a1-drop"), _completion("a2-keep")],
        [0.0, 0.5, 1.0],
    )
    # Row B: [0.75, 1.0] becomes uniform [0.75, 0.75] at penalty=0.25 when w=[1, 0], but stays [0.75, 1.0] at penalty=0.
    row_b = _grpo_row("row-b", [_completion("b0"), _completion("b1")], [0.75, 1.0])
    # Uniform row C: [1.0, 1.0] splits to [1.0, 0.75] at penalty=0.25, but is uniform [1.0, 1.0] at penalty=0.
    row_c = _grpo_row("row-c-uniform", [_completion("c0"), _completion("c1")], [1.0, 1.0])

    rows_path = tmp_path / "rows.jsonl"
    uniform_path = tmp_path / "uniform.jsonl"
    scored_path = tmp_path / "scored.jsonl"
    _write_jsonl(rows_path, [row_a, row_b])
    _write_jsonl(uniform_path, [row_c])
    _write_jsonl(
        scored_path,
        [
            {"id": "row-a", "completions": [_completion("a2-keep")], "rewards": [0.0]},
            {"id": "row-b", "completions": [_completion("b0"), _completion("b1")], "rewards": [1.0, 0.0]},
            {"id": "row-c-uniform", "completions": [_completion("c0"), _completion("c1")], "rewards": [1.0, 0.0]},
        ],
    )

    ctrl_out = tmp_path / "ctrl.jsonl"
    ctrl_rep_path = tmp_path / "ctrl_rep.json"
    wc_out = tmp_path / "wc.jsonl"
    wc_rep_path = tmp_path / "wc_rep.json"

    ctrl_rep = wc_rewards.merge_rows(
        [rows_path], [scored_path], 0.0, ctrl_out, ctrl_rep_path, uniform_path=uniform_path
    )
    wc_rep = wc_rewards.merge_rows(
        [rows_path], [scored_path], 0.25, wc_out, wc_rep_path, uniform_path=uniform_path
    )

    ctrl_rows = {row["id"]: row for row in _read_jsonl(ctrl_out)}
    wc_rows = {row["id"]: row for row in _read_jsonl(wc_out)}

    # Control arm keeps row-a (with a1-drop dropped!) and row-b with exact original rewards; drops row-c-uniform.
    assert set(ctrl_rows) == {"row-a", "row-b"}
    assert ctrl_rows["row-a"]["completions"] == [_completion("a0"), _completion("a2-keep")]
    assert ctrl_rows["row-a"]["rewards"] == [0.0, 1.0]
    assert ctrl_rows["row-b"]["rewards"] == [0.75, 1.0]
    assert ctrl_rep["mean_reward_before"] == ctrl_rep["mean_reward_after"]
    assert ctrl_rep["dropped_no_verdict"] == wc_rep["dropped_no_verdict"] == 1
    assert ctrl_rep["dropped_uniform_ids"] == ["row-c-uniform"]

    # Penalized arm splits row-c-uniform into [1.0, 0.75] and drops row-b as uniform [0.75, 0.75].
    assert set(wc_rows) == {"row-a", "row-c-uniform"}
    assert wc_rows["row-a"]["completions"] == ctrl_rows["row-a"]["completions"]
    assert wc_rows["row-a"]["rewards"] == [0.0, 0.75]
    assert wc_rows["row-c-uniform"]["rewards"] == [1.0, 0.75]
    assert wc_rep["dropped_uniform_ids"] == ["row-b"]
    assert wc_rep["dropped_uniform_ids_by_arm"] == {
        "control": ["row-c-uniform"],
        "penalized": ["row-b"],
    }


def test_prepare_then_merge_cli_round_trip(tmp_path):
    r1 = [
        _grpo_row("g1", [_completion("g1-zero"), _completion("g1-half"), _completion("g1-full")], [0.0, 0.5, 1.0], 0),
        _grpo_row("g2-all-zero", [_completion("z0"), _completion("z1")], [0.0, 0.0], 10),
    ]
    r2 = [
        _grpo_row("g3", [_completion("g3-a"), _completion("g3-b")], [0.5, 1.0], 20),
    ]
    u = [
        _grpo_row("g1", [_completion("dup0"), _completion("dup1")], [1.0, 1.0], 30),
        _grpo_row("g4-tie", [_completion("t0"), _completion("t1")], [1.0, 1.0], 40),
    ]

    r1_path = tmp_path / "r1.jsonl"
    r2_path = tmp_path / "r2.jsonl"
    u_path = tmp_path / "u.jsonl"
    wc_in_path = tmp_path / "wc_in.jsonl"
    prep_rep_path = tmp_path / "prep_rep.json"
    _write_jsonl(r1_path, r1)
    _write_jsonl(r2_path, r2)
    _write_jsonl(u_path, u)

    wc_rewards.main([
        "prepare",
        "--rows", str(r1_path),
        "--rows", str(r2_path),
        "--uniform", str(u_path),
        "--out", str(wc_in_path),
        "--report", str(prep_rep_path),
    ])

    wc_in_rows = _read_jsonl(wc_in_path)
    prep_rep = json.loads(prep_rep_path.read_text(encoding="utf-8"))
    # g2-all-zero is skipped because it has no r > 0 completions; g1 in u is skipped as duplicate id.
    assert [row["id"] for row in wc_in_rows] == ["g1", "g3", "g4-tie"]
    assert all(row["rewards"] == row["ours_rewards"] for row in wc_in_rows)
    assert prep_rep["out_sha256"] == hashlib.sha256(wc_in_path.read_bytes()).hexdigest()

    # Simulate Halo offline_reward_scoring across two shards: replace rewards with w and drop one completion on g3.
    s1_rows = []
    s2_rows = []
    for row in wc_in_rows:
        simulated = copy.deepcopy(row)
        if row["id"] == "g1":
            simulated["rewards"] = [1.0 / 3.0, 1.0]
            s1_rows.append(simulated)
        elif row["id"] == "g3":
            # Drop the first completion as unscorable; g3 only has 1 completion left and will drop as small.
            simulated["completions"] = [simulated["completions"][1]]
            simulated["rewards"] = [2.0 / 3.0]
            s1_rows.append(simulated)
        elif row["id"] == "g4-tie":
            # Split the all-1.0 tie with different WC scores!
            simulated["rewards"] = [1.0, 1.0 / 3.0]
            s2_rows.append(simulated)

    s1_path = tmp_path / "s1.jsonl"
    s2_path = tmp_path / "s2.jsonl"
    merged_path = tmp_path / "merged.jsonl"
    merge_rep_path = tmp_path / "merge_rep.json"
    _write_jsonl(s1_path, s1_rows)
    _write_jsonl(s2_path, s2_rows)

    wc_rewards.main([
        "merge",
        "--rows", str(r1_path),
        "--rows", str(r2_path),
        "--uniform", str(u_path),
        "--scored", str(s1_path),
        "--scored", str(s2_path),
        "--penalty", "0.25",
        "--out", str(merged_path),
        "--report", str(merge_rep_path),
    ])

    merged_rows = _read_jsonl(merged_path)
    merge_rep = json.loads(merge_rep_path.read_text(encoding="utf-8"))

    assert [row["id"] for row in merged_rows] == ["g1", "g4-tie"]
    for row in merged_rows:
        assert list(row.keys()) == ["id", "prompt", "tools", "completions", "rewards", "source"]
        assert "ours_rewards" not in row
        assert len(row["completions"]) == len(row["rewards"])

    assert merged_rows[0]["rewards"] == pytest.approx([0.0, 0.5 * (1.0 - 0.25 * (2.0 / 3.0)), 1.0])
    assert merged_rows[1]["rewards"] == pytest.approx([1.0, 1.0 * (1.0 - 0.25 * (2.0 / 3.0))])
    assert merge_rep["dropped_small_ids"] == ["g3"]
    assert merge_rep["dropped_uniform_ids"] == ["g2-all-zero"]
    assert merge_rep["out_sha256"] == hashlib.sha256(merged_path.read_bytes()).hexdigest()


def test_prepare_all_flag_keeps_zero_rewards_and_merges_cleanly(tmp_path):
    row = _grpo_row("all-flag", [_completion("z"), _completion("f")], [0.0, 1.0])
    rows_path = tmp_path / "rows.jsonl"
    wc_in_path = tmp_path / "wc_in.jsonl"
    prep_rep_path = tmp_path / "prep_rep.json"
    scored_path = tmp_path / "scored.jsonl"
    out_path = tmp_path / "out.jsonl"
    merge_rep_path = tmp_path / "merge_rep.json"
    _write_jsonl(rows_path, [row])

    wc_rewards.main([
        "prepare",
        "--rows", str(rows_path),
        "--all",
        "--out", str(wc_in_path),
        "--report", str(prep_rep_path),
    ])
    prepared = _read_jsonl(wc_in_path)
    assert len(prepared) == 1
    assert len(prepared[0]["completions"]) == 2
    assert prepared[0]["ours_rewards"] == [0.0, 1.0]

    scored = copy.deepcopy(prepared)
    scored[0]["rewards"] = [0.0, 2.0 / 3.0]
    _write_jsonl(scored_path, scored)

    rep = wc_rewards.merge_rows([rows_path], [scored_path], 0.25, out_path, merge_rep_path)
    merged = _read_jsonl(out_path)
    assert len(merged) == 1
    assert merged[0]["rewards"] == pytest.approx([0.0, 1.0 * (1.0 - 0.25 * (1.0 / 3.0))])
    assert rep["verdict_counts"]["zero"]["0"] == 1
