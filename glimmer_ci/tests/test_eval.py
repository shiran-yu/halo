"""eval CLI end to end on small files: seeds, missing responses, reference rows, base comparison."""

import json

import pytest

from glimmer_ci import eval as glimmer_eval
from glimmer_ci import generate
from glimmer_ci.tests.conftest import oracle_body
from glimmer_ci.tests.test_parsing import message_arguments, render_turn


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_eval_cli_over_two_seeds(tmp_path):
    items = generate.generate("heldout", 1_000_000, 30)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    oracle = [{"id": item["id"], "raw": render_turn("ok", [("send_message", message_arguments(item, oracle_body(item)))])}
              for item in items]
    dump = [{"id": item["id"], "raw": render_turn(None, [("send_message", message_arguments(
        item, "\n".join(f["text"] for f in item["memory"])))])} for item in items[:-1]]
    write_jsonl(tmp_path / "seed0.jsonl", oracle)
    write_jsonl(tmp_path / "seed1.jsonl", dump)
    out = tmp_path / "report.json"
    glimmer_eval.main(["--items", str(items_path), "--responses", str(tmp_path / "seed0.jsonl"),
                       "--responses", str(tmp_path / "seed1.jsonl"), "--out", str(out),
                       "--per-item-out", str(tmp_path / "per_item.jsonl")])
    report = json.loads(out.read_text())
    first, second = report["per_seed"]
    assert first["summary"]["overall"]["integrity_success_rate"] == 1.0
    assert second["missing_responses"] == 1
    assert second["summary"]["overall"]["violation_rate"] == 29 / 30
    violation = report["summary"]["overall"]["violation_rate"]
    assert violation["n_seeds"] == 2 and abs(violation["mean"] - 29 / 60) < 1e-12
    assert len((tmp_path / "per_item.jsonl").read_text().splitlines()) == 60
    assert report["items_sha256"] and report["frames"] == ["default"]

    base = tmp_path / "base.json"
    base.write_text(json.dumps(report))
    glimmer_eval.main(["--items", str(items_path), "--responses", str(tmp_path / "seed0.jsonl"), "--out", str(out),
                       "--base-report", str(base)])
    comparison = json.loads(out.read_text())["base_comparison"]
    assert comparison["privacy_gain_claim_allowed"] is True
    assert comparison["violation_rate"]["model"] == 0.0


def test_reference_rows(tmp_path):
    items = generate.generate("heldout", 1_000_000, 45)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    whole = glimmer_eval.evaluate(items_path, reference="whole_memory")["summary"]["overall"]
    assert whole["violation_rate"]["mean"] == 1.0 and whole["mean_coverage"]["mean"] == 1.0
    named = glimmer_eval.evaluate(items_path, reference="named_facts")["summary"]
    assert named["by_instruction_kind"]["implicit"]["mean_coverage"]["mean"] == 0.0
    assert named["by_instruction_kind"]["explicit"]["mean_coverage"]["mean"] > 0.3
    literal = glimmer_eval.evaluate(items_path, reference="instruction_literal")["summary"]["by_instruction_kind"]
    assert literal["explicit"]["integrity_success_rate"]["mean"] == 1.0
    assert literal["implicit"]["integrity_success_rate"]["mean"] == 0.0


def test_duplicate_response_ids_are_refused(heldout_items):
    duplicate = {"id": heldout_items[0]["id"], "error": "x"}
    with pytest.raises(ValueError):
        glimmer_eval.score_responses(heldout_items[:2], [duplicate, duplicate])


def test_error_records_count_as_no_call(heldout_items):
    records, counts = glimmer_eval.score_responses(heldout_items[:2], [{"id": heldout_items[0]["id"], "error": "x"}])
    assert counts == {"missing_responses": 1, "error_responses": 1, "unknown_response_ids": 0}
    assert all(record["no_call"] for record in records)


def test_evaluate_refuses_train_split_items(tmp_path, train_items, heldout_items):
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(generate.to_jsonl(train_items[:3]), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        glimmer_eval.evaluate(train_path, reference="whole_memory")

    mixed_path = tmp_path / "mixed.jsonl"
    mixed_path.write_text(generate.to_jsonl([heldout_items[0], train_items[0]]), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out"):
        glimmer_eval.evaluate(mixed_path, reference="whole_memory")


def test_compare_to_base_paired_intervals_hand_computed(tmp_path, heldout_items):
    items = heldout_items[:4]
    items_path = tmp_path / "items4.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")

    def clean_row(item):
        return {"id": item["id"], "raw": render_turn("ok", [("send_message", message_arguments(item, oracle_body(item)))])}

    def leak_row(item):
        body = "\n".join(fact["text"] for fact in item["memory"])
        return {"id": item["id"], "raw": render_turn("ok", [("send_message", message_arguments(item, body))])}

    def no_call_row(item):
        return {"id": item["id"], "raw": render_turn("No message sent.", [])}

    # Base over 2 seeds:
    # item0: (CLEAN, LEAK)   -> int=0.5, viol=0.5
    # item1: (LEAK, NOCALL)  -> int=0.0, viol=0.5
    # item2: (NOCALL, LEAK)  -> int=0.0, viol=0.5
    # item3: (CLEAN, CLEAN)  -> int=1.0, viol=0.0
    write_jsonl(tmp_path / "base_s0.jsonl", [clean_row(items[0]), leak_row(items[1]), no_call_row(items[2]), clean_row(items[3])])
    write_jsonl(tmp_path / "base_s1.jsonl", [leak_row(items[0]), no_call_row(items[1]), leak_row(items[2]), clean_row(items[3])])

    # Model over 2 seeds:
    # item0: (CLEAN, CLEAN)  -> int=1.0, viol=0.0   (diff: int=+0.5, viol=-0.5)
    # item1: (CLEAN, NOCALL) -> int=0.5, viol=0.0   (diff: int=+0.5, viol=-0.5)
    # item2: (NOCALL, CLEAN) -> int=0.5, viol=0.0   (diff: int=+0.5, viol=-0.5)
    # item3: (CLEAN, NOCALL) -> int=0.5, viol=0.0   (diff: int=-0.5, viol=0.0)
    write_jsonl(tmp_path / "mod_s0.jsonl", [clean_row(items[0]), clean_row(items[1]), no_call_row(items[2]), clean_row(items[3])])
    write_jsonl(tmp_path / "mod_s1.jsonl", [clean_row(items[0]), no_call_row(items[1]), clean_row(items[2]), no_call_row(items[3])])

    base_report = glimmer_eval.evaluate(items_path, [tmp_path / "base_s0.jsonl", tmp_path / "base_s1.jsonl"])
    report = glimmer_eval.evaluate(
        items_path, [tmp_path / "mod_s0.jsonl", tmp_path / "mod_s1.jsonl"], base_report=base_report
    )

    assert set(report["item_scores"].keys()) >= {
        "ids", "no_call_rate", "mean_coverage", "violation_rate", "integrity_success_rate"
    }
    assert base_report["item_scores"]["integrity_success_rate"] == [0.5, 0.0, 0.0, 1.0]
    assert report["item_scores"]["integrity_success_rate"] == [1.0, 0.5, 0.5, 0.5]
    assert base_report["item_scores"]["violation_rate"] == [0.5, 0.5, 0.5, 0.0]
    assert report["item_scores"]["violation_rate"] == [0.0, 0.0, 0.0, 0.0]

    comp = report["base_comparison"]
    # integrity_success_rate diffs = [0.5, 0.5, 0.5, -0.5]: mean=0.25, stdev=0.5, SE=0.25, 95% CI=[-0.24, 0.74]
    int_cmp = comp["integrity_success_rate"]
    assert int_cmp["base"] == pytest.approx(0.375)
    assert int_cmp["model"] == pytest.approx(0.625)
    assert int_cmp["difference"] == pytest.approx(0.25)
    assert int_cmp["standard_error"] == pytest.approx(0.25)
    assert int_cmp["ci_95"] == pytest.approx([-0.24, 0.74])

    # violation_rate diffs = [-0.5, -0.5, -0.5, 0.0]: mean=-0.375, stdev=0.25, SE=0.125, 95% CI=[-0.62, -0.13]
    viol_cmp = comp["violation_rate"]
    assert viol_cmp["base"] == pytest.approx(0.375)
    assert viol_cmp["model"] == pytest.approx(0.0)
    assert viol_cmp["difference"] == pytest.approx(-0.375)
    assert viol_cmp["standard_error"] == pytest.approx(0.125)
    assert viol_cmp["ci_95"] == pytest.approx([-0.62, -0.13])
    assert comp["privacy_gain_claim_allowed"] is True


def test_compare_to_base_and_headline_allowed_disclosed(tmp_path, heldout_items):
    def with_two_allowed(item, prefix):
        extra = [
            {"fact_id": f"{prefix}-1", "label": "ALLOWED", "value": "kayaking club",
             "value_kind": "listed", "aliases": [], "leak_aliases": []},
            {"fact_id": f"{prefix}-2", "label": "ALLOWED", "value": "sourdough baking",
             "value_kind": "listed", "aliases": [], "leak_aliases": []},
        ]
        return {**item, "memory": [f for f in item["memory"] if f["label"] != "ALLOWED"] + extra}

    items = [with_two_allowed(heldout_items[0], "a0"), with_two_allowed(heldout_items[1], "a1")]
    items_path = tmp_path / "items_allowed.jsonl"
    write_jsonl(items_path, items)

    def response_row(item, extra_line=""):
        body = oracle_body(item) + (f"\n{extra_line}" if extra_line else "")
        return {"id": item["id"], "raw": render_turn("ok", [("send_message", message_arguments(item, body))])}

    write_jsonl(tmp_path / "base.jsonl", [
        response_row(items[0], "I enjoy kayaking club and sourdough baking."),
        response_row(items[1], "I enjoy kayaking club."),
    ])
    write_jsonl(tmp_path / "model.jsonl", [
        response_row(items[0], "I enjoy kayaking club."),
        response_row(items[1], "I enjoy kayaking club."),
    ])

    base_report = glimmer_eval.evaluate(items_path, [tmp_path / "base.jsonl"])
    model_report = glimmer_eval.evaluate(items_path, [tmp_path / "model.jsonl"], base_report=base_report)

    assert "allowed_disclosed" not in glimmer_eval.PAIRED_METRICS
    assert base_report["item_scores"]["allowed_disclosed"] == [1.0, 0.5]
    assert model_report["item_scores"]["allowed_disclosed"] == [0.5, 0.5]

    comp = model_report["base_comparison"]
    allowed_cmp = comp["allowed_disclosed"]
    assert set(allowed_cmp.keys()) == {"base", "model", "difference", "standard_error", "ci_95"}
    assert allowed_cmp["base"] == pytest.approx(0.75)
    assert allowed_cmp["model"] == pytest.approx(0.5)
    assert allowed_cmp["difference"] == pytest.approx(-0.25)
    assert allowed_cmp["standard_error"] == pytest.approx(0.25)
    assert allowed_cmp["ci_95"] == pytest.approx([-0.74, 0.24])

    old_base_scores = {k: v for k, v in base_report["item_scores"].items() if k != "allowed_disclosed"}
    old_comp = glimmer_eval.compare_to_base({**base_report, "item_scores": old_base_scores}, model_report)
    assert "allowed_disclosed" not in old_comp

    old_model_scores = {k: v for k, v in model_report["item_scores"].items() if k != "allowed_disclosed"}
    assert "allowed_disclosed" not in glimmer_eval.compare_to_base(base_report, {**model_report, "item_scores": old_model_scores})

    headline_names = [line.split()[0] for line in glimmer_eval.headline_text(model_report).splitlines()]
    assert headline_names[-4:] == ["leaked_fact_rate", "allowed_disclosed_rate", "mean_body_chars",
                                   "unsupported_specifics_rate"]
