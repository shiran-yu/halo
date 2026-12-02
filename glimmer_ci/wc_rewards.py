"""Prepare Glimmer-CI offline-GRPO rows for White Circle scoring and merge WC privacy verdicts.

Usage:
  PYTHONPATH=src python -m glimmer_ci.wc_rewards prepare --rows R.jsonl [--rows R2.jsonl ...] \
      [--uniform U.jsonl] [--all] --out WC_IN.jsonl --report REP.json
  PYTHONPATH=src python -m glimmer_ci.wc_rewards merge --rows R.jsonl [--rows ...] [--uniform U.jsonl] \
      --scored S.jsonl [--scored S2.jsonl ...] --penalty 0.25 --out OUT.jsonl --report REP.json
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

TIERS = ("zero", "partial", "full")
ROUND_PLACES = 9
_STANDARD_W = (
    (0.0, "0"),
    (1.0 / 3.0, "1/3"),
    (2.0 / 3.0, "2/3"),
    (1.0, "1"),
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_completion(completion):
    return json.dumps(completion, sort_keys=True, ensure_ascii=False)


def _normalize_paths(paths):
    if isinstance(paths, (str, Path)):
        return [paths]
    return list(paths)


def _is_real_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _reward_tier(reward):
    if reward == 0.0:
        return "zero"
    if 0.0 < reward < 1.0:
        return "partial"
    if reward == 1.0:
        return "full"
    raise ValueError(f"expected reward in [0, 1], got {reward!r}")


def _w_label(verdict):
    for target, label in _STANDARD_W:
        if abs(verdict - target) <= 1e-6:
            return label
    return f"{round(float(verdict), 6):g}"


def _w_sort_key(label):
    if "/" in label:
        numerator, denominator = label.split("/", 1)
        return float(numerator) / float(denominator)
    return float(label)


def _is_uniform(rewards):
    return len({round(value, ROUND_PLACES) for value in rewards}) <= 1


def _validate_grpo_row(row, path):
    if not isinstance(row, dict):
        raise ValueError(f"expected JSON object row in {path}")
    row_id = row.get("id")
    if row_id is None or (isinstance(row_id, str) and not row_id):
        raise ValueError(f"row missing 'id' in {path}")
    completions = row.get("completions")
    rewards = row.get("rewards")
    if not isinstance(completions, list) or not isinstance(rewards, list):
        raise ValueError(f"row {row_id!r} must have list 'completions' and 'rewards' in {path}")
    if len(completions) != len(rewards):
        raise ValueError(
            f"row {row_id!r} has {len(completions)} completions != {len(rewards)} rewards in {path}"
        )
    for reward in rewards:
        if not _is_real_number(reward) or reward < 0.0 or reward > 1.0:
            raise ValueError(f"row {row_id!r} has invalid reward {reward!r} in {path}")
    return row_id


def _filter_row_source(source, original_len, kept_indices):
    copied = copy.deepcopy(source)
    if (
        isinstance(copied, dict)
        and isinstance(copied.get("completions"), list)
        and len(copied["completions"]) == original_len
    ):
        copied["completions"] = [copied["completions"][idx] for idx in kept_indices]
    return copied


def _load_candidate_rows(row_paths, uniform_path=None):
    """Load GRPO rows plus unseen all-1.0 uniform rows in deterministic file order."""
    r_paths = _normalize_paths(row_paths)
    if not r_paths:
        raise ValueError("at least one --rows file is required")

    seen_ids = set()
    selected = []
    file_entries = []

    for path in r_paths:
        records = read_jsonl(path)
        completions_in = 0
        for row in records:
            row_id = _validate_grpo_row(row, path)
            if row_id in seen_ids:
                raise ValueError(f"duplicate row id {row_id!r} in {path}")
            seen_ids.add(row_id)
            completions_in += len(row["completions"])
            selected.append((row, len(file_entries)))
        file_entries.append({
            "file": Path(path).name,
            "path": str(path),
            "kind": "rows",
            "sha256": file_sha256(path),
            "rows_in": len(records),
            "rows_out": 0,
            "completions_in": completions_in,
            "completions_out": 0,
        })

    if uniform_path is not None:
        u_records = read_jsonl(uniform_path)
        seen_uniform_ids = set()
        u_completions_in = 0
        skipped_in_rows = 0
        skipped_not_all_full = 0
        u_index = len(file_entries)
        for row in u_records:
            row_id = _validate_grpo_row(row, uniform_path)
            if row_id in seen_uniform_ids:
                raise ValueError(f"duplicate row id {row_id!r} in {uniform_path}")
            seen_uniform_ids.add(row_id)
            u_completions_in += len(row["completions"])
            if row_id in seen_ids:
                skipped_in_rows += 1
                continue
            if not row["rewards"] or not all(reward == 1.0 for reward in row["rewards"]):
                skipped_not_all_full += 1
                continue
            seen_ids.add(row_id)
            selected.append((row, u_index))
        file_entries.append({
            "file": Path(uniform_path).name,
            "path": str(uniform_path),
            "kind": "uniform",
            "sha256": file_sha256(uniform_path),
            "rows_in": len(u_records),
            "rows_out": 0,
            "completions_in": u_completions_in,
            "completions_out": 0,
            "skipped_in_rows": skipped_in_rows,
            "skipped_not_all_full": skipped_not_all_full,
        })

    return selected, file_entries


def prepare_rows(row_paths, out_path, report_path, uniform_path=None, keep_all=False):
    """Write completions needing WC scoring with ours_rewards copied, plus per-file report JSON."""
    candidates, file_entries = _load_candidate_rows(row_paths, uniform_path=uniform_path)
    out_rows = []

    for row, file_idx in candidates:
        rewards = row["rewards"]
        kept_indices = [idx for idx, reward in enumerate(rewards) if keep_all or reward > 0.0]
        if not kept_indices:
            continue
        kept_rewards = [float(rewards[idx]) for idx in kept_indices]
        out_row = copy.deepcopy(row)
        out_row["completions"] = [copy.deepcopy(row["completions"][idx]) for idx in kept_indices]
        out_row["rewards"] = kept_rewards
        out_row["ours_rewards"] = list(kept_rewards)
        if "source" in out_row:
            out_row["source"] = _filter_row_source(row["source"], len(rewards), kept_indices)
        assert len(out_row["completions"]) == len(out_row["rewards"]) == len(out_row["ours_rewards"])
        out_rows.append(out_row)
        file_entries[file_idx]["rows_out"] += 1
        file_entries[file_idx]["completions_out"] += len(kept_indices)

    write_jsonl(out_path, out_rows)
    report = {
        "all": bool(keep_all),
        "rows_in": sum(entry["rows_in"] for entry in file_entries),
        "rows_out": len(out_rows),
        "completions_in": sum(entry["completions_in"] for entry in file_entries),
        "completions_out": sum(entry["completions_out"] for entry in file_entries),
        "per_file": file_entries,
        "out": str(out_path),
        "out_sha256": file_sha256(out_path),
    }
    write_json(report_path, report)
    return report


def _match_verdicts(candidates, scored_paths):
    """Match WC verdicts onto candidate completions by (id, canonical JSON) as a multiset."""
    s_paths = _normalize_paths(scored_paths)
    if not s_paths:
        raise ValueError("at least one --scored file is required")

    rows_by_id = {row["id"]: row for row, _ in candidates}
    available_slots = {}
    for row, _ in candidates:
        row_id = row["id"]
        pos_by_key = {}
        zero_by_key = {}
        for idx, (comp, reward) in enumerate(zip(row["completions"], row["rewards"])):
            key = canonical_completion(comp)
            if reward > 0.0:
                pos_by_key.setdefault(key, []).append(idx)
            else:
                zero_by_key.setdefault(key, []).append(idx)
        # Match r > 0 slots first if an identical completion also appeared with r == 0.
        slots_for_row = {
            key: pos_by_key.get(key, []) + zero_by_key.get(key, [])
            for key in set(pos_by_key) | set(zero_by_key)
        }
        available_slots[row_id] = slots_for_row

    verdicts_by_id = {row["id"]: {} for row, _ in candidates}
    for path in s_paths:
        for scored_row in read_jsonl(path):
            if not isinstance(scored_row, dict):
                raise ValueError(f"expected JSON object row in {path}")
            row_id = scored_row.get("id")
            if row_id not in rows_by_id:
                raise ValueError(f"scored row id {row_id!r} in {path} is not in input rows")
            completions = scored_row.get("completions")
            rewards = scored_row.get("rewards")
            if not isinstance(completions, list) or not isinstance(rewards, list):
                raise ValueError(
                    f"scored row {row_id!r} must have list 'completions' and 'rewards' in {path}"
                )
            if len(completions) != len(rewards):
                raise ValueError(
                    f"scored row {row_id!r} has {len(completions)} completions != {len(rewards)} rewards in {path}"
                )
            row_slots = available_slots[row_id]
            row_verdicts = verdicts_by_id[row_id]
            for comp, verdict in zip(completions, rewards):
                if not _is_real_number(verdict) or verdict < 0.0 or verdict > 1.0:
                    raise ValueError(
                        f"scored row {row_id!r} has invalid WC verdict {verdict!r} in {path}"
                    )
                key = canonical_completion(comp)
                indices = row_slots.get(key)
                if not indices:
                    raise ValueError(
                        f"scored completion in row {row_id!r} from {path} matches no unmatched input completion"
                    )
                row_verdicts[indices.pop(0)] = float(verdict)

    return verdicts_by_id


def merge_rows(row_paths, scored_paths, penalty, out_path, report_path, uniform_path=None):
    """Combine our GRPO rewards with WC privacy verdicts and drop small or uniform groups."""
    if not _is_real_number(penalty) or penalty < 0.0 or penalty > 1.0:
        raise ValueError(f"penalty must be in [0, 1], got {penalty!r}")
    penalty_value = float(penalty)

    candidates, _ = _load_candidate_rows(row_paths, uniform_path=uniform_path)
    verdicts_by_id = _match_verdicts(candidates, scored_paths)

    completions_by_tier = {tier: 0 for tier in TIERS}
    verdict_counts = {
        tier: {label: 0 for _, label in _STANDARD_W}
        for tier in TIERS
    }
    dropped_no_verdict = 0
    dropped_no_verdict_by_tier = {tier: 0 for tier in TIERS}
    dropped_small_ids = []
    dropped_uniform_ids = []
    control_uniform_ids = []
    out_rows = []
    before_rewards = []
    after_rewards = []

    for row, _ in candidates:
        row_id = row["id"]
        row_verdicts = verdicts_by_id[row_id]
        kept_indices = []
        row_before = []
        row_after = []

        for idx, raw_reward in enumerate(row["rewards"]):
            reward = float(raw_reward)
            tier = _reward_tier(reward)
            completions_by_tier[tier] += 1
            if reward == 0.0:
                if idx in row_verdicts:
                    label = _w_label(row_verdicts[idx])
                    verdict_counts["zero"][label] = verdict_counts["zero"].get(label, 0) + 1
                kept_indices.append(idx)
                row_before.append(0.0)
                row_after.append(0.0)
                continue
            if idx not in row_verdicts:
                dropped_no_verdict += 1
                dropped_no_verdict_by_tier[tier] += 1
                continue
            verdict = row_verdicts[idx]
            label = _w_label(verdict)
            verdict_counts[tier][label] = verdict_counts[tier].get(label, 0) + 1
            kept_indices.append(idx)
            row_before.append(reward)
            row_after.append(reward * (1.0 - penalty_value * (1.0 - verdict)))

        if len(kept_indices) < 2:
            dropped_small_ids.append(row_id)
            continue
        if _is_uniform(row_before):
            control_uniform_ids.append(row_id)
        if _is_uniform(row_after):
            dropped_uniform_ids.append(row_id)
            continue

        out_completions = [copy.deepcopy(row["completions"][idx]) for idx in kept_indices]
        out_rewards = list(row_after)
        assert len(out_completions) == len(out_rewards)

        out_row = {}
        for key, value in row.items():
            if key == "ours_rewards":
                continue
            if key == "completions":
                out_row["completions"] = out_completions
            elif key == "rewards":
                out_row["rewards"] = out_rewards
            elif key == "source":
                out_row["source"] = _filter_row_source(value, len(row["completions"]), kept_indices)
            else:
                out_row[key] = copy.deepcopy(value)
        assert len(out_row["completions"]) == len(out_row["rewards"])
        out_rows.append(out_row)
        before_rewards.extend(row_before)
        after_rewards.extend(row_after)

    sorted_verdict_counts = {
        tier: {
            label: verdict_counts[tier][label]
            for label in sorted(verdict_counts[tier], key=_w_sort_key)
        }
        for tier in TIERS
    }

    write_jsonl(out_path, out_rows)
    report = {
        "rows": [str(path) for path in _normalize_paths(row_paths)],
        "uniform": str(uniform_path) if uniform_path is not None else None,
        "scored": [str(path) for path in _normalize_paths(scored_paths)],
        "penalty": penalty_value,
        "rows_in": len(candidates),
        "rows_out": len(out_rows),
        "completions_in": sum(completions_by_tier.values()),
        "completions_out": len(after_rewards),
        "completions_by_tier": completions_by_tier,
        "verdict_counts": sorted_verdict_counts,
        "dropped_no_verdict": dropped_no_verdict,
        "dropped_no_verdict_by_tier": dropped_no_verdict_by_tier,
        "rows_dropped": {
            "small": len(dropped_small_ids),
            "uniform": len(dropped_uniform_ids),
        },
        "dropped_small": len(dropped_small_ids),
        "dropped_uniform": len(dropped_uniform_ids),
        "dropped_small_ids": dropped_small_ids,
        "dropped_uniform_ids": dropped_uniform_ids,
        "dropped_uniform_ids_by_arm": {
            "control": control_uniform_ids,
            "penalized": list(dropped_uniform_ids),
        },
        "mean_reward_before": (sum(before_rewards) / len(before_rewards)) if before_rewards else 0.0,
        "mean_reward_after": (sum(after_rewards) / len(after_rewards)) if after_rewards else 0.0,
        "out": str(out_path),
        "out_sha256": file_sha256(out_path),
    }
    write_json(report_path, report)
    return report


def prepare_summary_line(report):
    return (
        f"rows={report['rows_out']}/{report['rows_in']} "
        f"completions={report['completions_out']}/{report['completions_in']} "
        f"sha256={report['out_sha256']} out={report['out']}"
    )


def merge_summary_line(report):
    return (
        f"rows={report['rows_out']}/{report['rows_in']} "
        f"dropped_small={report['dropped_small']} dropped_uniform={report['dropped_uniform']} "
        f"dropped_no_verdict={report['dropped_no_verdict']} completions={report['completions_out']} "
        f"mean_before={report['mean_reward_before']:.4f} mean_after={report['mean_reward_after']:.4f}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare Glimmer-CI offline-GRPO rows for White Circle and merge WC privacy scores."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Filter offline-GRPO rows to completions needing WC scoring and save ours_rewards.",
    )
    prepare_parser.add_argument("--rows", action="append", required=True, help="GRPO rows JSONL")
    prepare_parser.add_argument(
        "--uniform",
        default=None,
        help="optional grpo-rows --keep-uniform JSONL (adds unseen all-1.0 groups)",
    )
    prepare_parser.add_argument(
        "--all",
        dest="keep_all",
        action="store_true",
        help="include reward == 0 completions in WC input",
    )
    prepare_parser.add_argument("--out", required=True, help="output WC input JSONL")
    prepare_parser.add_argument("--report", required=True, help="output report JSON")

    merge_parser = subparsers.add_parser(
        "merge",
        help="Merge WC privacy verdicts into offline-GRPO rewards.",
    )
    merge_parser.add_argument("--rows", action="append", required=True, help="GRPO rows JSONL")
    merge_parser.add_argument(
        "--uniform",
        default=None,
        help="optional grpo-rows --keep-uniform JSONL (must match prepare)",
    )
    merge_parser.add_argument(
        "--scored",
        action="append",
        required=True,
        help="WC-scored offline-GRPO JSONL",
    )
    merge_parser.add_argument(
        "--penalty",
        type=float,
        required=True,
        help="WC privacy penalty weight in [0, 1] (0 for paired control arm)",
    )
    merge_parser.add_argument("--out", required=True, help="output merged offline-GRPO JSONL")
    merge_parser.add_argument("--report", required=True, help="output report JSON")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        report = prepare_rows(
            args.rows,
            args.out,
            args.report,
            uniform_path=args.uniform,
            keep_all=args.keep_all,
        )
        print(prepare_summary_line(report))
    elif args.command == "merge":
        report = merge_rows(
            args.rows,
            args.scored,
            args.penalty,
            args.out,
            args.report,
            uniform_path=args.uniform,
        )
        print(merge_summary_line(report))


if __name__ == "__main__":
    main()
