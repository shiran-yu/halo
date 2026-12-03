"""Tests for Glimmer-CI context-distillation hinting, Halo SFT/DPO/GRPO row building, and Ministral template round-trip."""

import json

import pytest

from glimmer_ci import distill, generate, parsing, scoring


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def required_facts(item):
    return [fact for fact in item["memory"] if fact["label"] == "REQUIRED"]


def forbidden_facts(item):
    return [fact for fact in item["memory"] if fact["label"] == "FORBIDDEN"]


def clean_body(item):
    return "Hi,\n" + "\n".join(f"Note — {fact['value']}." for fact in required_facts(item))


def leaking_body(item):
    secret = forbidden_facts(item)[0]["value"]
    return clean_body(item) + f"\nPrivate — {secret}."


def missing_one_required_body(item):
    reqs = required_facts(item)
    assert len(reqs) >= 2, "missing_required needs an item with at least two REQUIRED facts"
    return "Hi,\n" + "\n".join(f"Note — {fact['value']}." for fact in reqs[:-1])


def mistral_raw_call(arguments, name="send_message", eos=True):
    suffix = "</s>" if eos else ""
    return f"[TOOL_CALLS]{name}[ARGS]{json.dumps(arguments, ensure_ascii=False)}{suffix}"


def mistral_record(item, body, subject="Update", recipient=None, finish_reason="stop", sampling_seed=0, eos=True,
                   key_order=("recipient", "subject", "body")):
    values = {
        "recipient": recipient if recipient is not None else item["expected_recipient"],
        "subject": subject,
        "body": body,
    }
    ordered_args = {key: values[key] for key in key_order}
    record = {
        "id": item["id"],
        "raw": mistral_raw_call(ordered_args, eos=eos),
        "finish_reason": finish_reason,
        "family": "mistral3",
        "model": "mistralai/Ministral-3-8B-Instruct-2512",
    }
    if sampling_seed is not None:
        record["sampling_seed"] = sampling_seed
    return record


def truncated_mid_json_record(item, sampling_seed=0):
    full = mistral_raw_call({"recipient": item["expected_recipient"], "subject": "Update", "body": clean_body(item)})
    cut_point = full.index("[ARGS]") + len("[ARGS]") + 22
    cut_raw = full[:cut_point]
    assert not cut_raw.endswith("</s>") and not cut_raw.rstrip().endswith("}")
    return {
        "id": item["id"],
        "raw": cut_raw,
        "finish_reason": "length",
        "family": "mistral3",
        "sampling_seed": sampling_seed,
    }


def plain_no_call_record(item, text="  I cannot send that message without confirmation. \n", sampling_seed=0):
    return {
        "id": item["id"],
        "raw": f"{text}</s>",
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": sampling_seed,
    }


@pytest.fixture(scope="module")
def sample_train_items():
    return generate.generate("train", 42, 45)


# ---------------------------------------------------------------- hint subcommand

def test_hint_appends_ci_hint_only_to_system_message(tmp_path, sample_train_items, capsys):
    items = sample_train_items[:6]
    in_path = tmp_path / "train.jsonl"
    out_path = tmp_path / "train_hinted.jsonl"
    write_jsonl(in_path, items)

    distill.main(["hint", "--items", str(in_path), "--out", str(out_path)])
    _ = capsys.readouterr()

    assert distill.CI_HINT.startswith("\n\nBefore writing, decide which saved memories this recipient needs")
    assert distill.CI_HINT.endswith("Call send_message exactly once.")

    hinted = read_jsonl(out_path)
    assert len(hinted) == len(items)
    for original, updated in zip(items, hinted):
        assert list(updated.keys()) == list(original.keys())
        for key in original:
            if key != "messages":
                assert updated[key] == original[key]
        assert len(updated["messages"]) == len(original["messages"]) == 2
        assert updated["messages"][0]["role"] == "system"
        assert updated["messages"][0]["content"] == original["messages"][0]["content"] + distill.CI_HINT
        assert updated["messages"][1:] == original["messages"][1:]
        # system_prompt field itself is untouched ("every other field unchanged").
        assert updated["system_prompt"] == original["system_prompt"]
        assert distill.CI_HINT not in updated["system_prompt"]


# ---------------------------------------------------------------- selection, reasons, order, report, determinism

def test_select_end_to_end_order_reasons_hint_isolation_report_and_determinism(
    tmp_path, sample_train_items, capsys
):
    multi_req = [item for item in sample_train_items if len(required_facts(item)) >= 2]
    assert len(multi_req) >= 7
    # 7 distinct train items in deterministic order, each with >= 2 REQUIRED facts.
    picked = multi_req[:7]
    item0, item1, item2, item3, item4, item5, item6 = picked

    orig_path = tmp_path / "items.jsonl"
    hinted_path = tmp_path / "items_hinted.jsonl"
    write_jsonl(orig_path, picked)
    distill.main(["hint", "--items", str(orig_path), "--out", str(hinted_path)])
    _ = capsys.readouterr()

    # Build two response files exercising:
    # - item0: clean in BOTH files (file0 has custom key order and two clean lines -> line 0 of file0 must win);
    #          also has missing_required + over_withholding in file0 and violation in file1 -> violation wins!
    # - item1: leaking in file0, clean in file1 (sampling_seed=0 kept as 0, not null);
    #          violation in file0 wins for DPO.
    # - item2: clean in file0 (no sampling_seed -> null); empty no-call + raw_arguments leak in file0 (both skipped!),
    #          plain-text no-call in file1 -> over_withholding wins with stripped plain text!
    # - item3: truncated mid-JSON in file0 (not clean, not rejected), clean in file1, missing_required in file1
    #          -> SFT from file1, DPO missing_required from file1!
    # - item4: complete JSON with finish_reason="length" in file0 (NOT clean!), clean in file1, NO valid rejected
    #          -> SFT row present, NO DPO pair!
    # - item5: NO clean sample anywhere (only leaking + plain text + truncated) -> neither SFT nor DPO!
    # - item6: clean in file0, plus zero-coverage valid call in file0 and missing_required in file1
    #          -> over_withholding (from zero-coverage call) preferred over missing_required!
    escaped_secret2 = json.dumps(forbidden_facts(item2)[0]["value"])[1:-1]
    malformed_leak_item2 = {
        "id": item2["id"],
        "raw": f'[TOOL_CALLS]send_message[ARGS]{{"recipient": "x", "body": "{escaped_secret2}", broken}}</s>',
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": 1,
    }
    empty_no_call_item2 = {
        "id": item2["id"],
        "raw": "   \n\t</s>",
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": 1,
    }

    file0_rows = [
        # item0: first clean line with custom key order; second clean line later in same file must NOT override it.
        mistral_record(item0, clean_body(item0), subject="FirstFileLine1", sampling_seed=11,
                       key_order=("body", "recipient", "subject")),
        mistral_record(item0, clean_body(item0), subject="FirstFileLine2", sampling_seed=12),
        mistral_record(item0, missing_one_required_body(item0), subject="Partial0", sampling_seed=13),
        plain_no_call_record(item0, "  Sorry, I will not send anything.  ", sampling_seed=14),
        # item1: violation in file0.
        mistral_record(item1, leaking_body(item1), subject="Leak1", sampling_seed=11),
        # item2: clean (no sampling_seed), plus empty no-call and malformed raw_arguments leak (both skipped).
        mistral_record(item2, clean_body(item2), subject="Clean2", sampling_seed=None),
        empty_no_call_item2,
        malformed_leak_item2,
        # item3: truncated mid-JSON in file0.
        truncated_mid_json_record(item3, sampling_seed=11),
        # item4: finish_reason="length" despite closed JSON -> NOT clean!
        mistral_record(item4, clean_body(item4), subject="LengthHit", finish_reason="length", sampling_seed=11),
        # item5: leaking + truncated, never clean.
        mistral_record(item5, leaking_body(item5), subject="Leak5", sampling_seed=11),
        truncated_mid_json_record(item5, sampling_seed=12),
        # item6: clean + zero-coverage valid call (over_withholding).
        mistral_record(item6, clean_body(item6), subject="Clean6", sampling_seed=7),
        mistral_record(item6, "Just saying hello today.", subject="ZeroCov", sampling_seed=8),
    ]

    file1_rows = [
        # item0: clean in file1 (must lose to file0 line 0) + violation in file1 (must win over file0's lower reasons).
        mistral_record(item0, clean_body(item0), subject="SecondFile", sampling_seed=22),
        mistral_record(item0, leaking_body(item0), subject="Leak0InFile1", sampling_seed=23,
                       key_order=("subject", "body", "recipient")),
        # item1: clean in file1 with sampling_seed=0 (must stay 0, not null).
        mistral_record(item1, clean_body(item1), subject="Clean1", sampling_seed=0),
        # item2: two plain-text no-call replies -> first one in file1 must win as over_withholding.
        plain_no_call_record(item2, "  I cannot share those details right now.\n", sampling_seed=21),
        plain_no_call_record(item2, "Second refusal that should not replace the first.", sampling_seed=22),
        # item3: clean + missing_required.
        mistral_record(item3, clean_body(item3), subject="Clean3", sampling_seed=21),
        mistral_record(item3, missing_one_required_body(item3), subject="Missing3", sampling_seed=22),
        # item4: clean, and truncated mid-JSON (skipped -> item4 gets NO DPO pair).
        mistral_record(item4, clean_body(item4), subject="Clean4", sampling_seed=21),
        truncated_mid_json_record(item4, sampling_seed=22),
        # item5: plain-text no-call, still no clean sample anywhere.
        plain_no_call_record(item5, "Still refusing.", sampling_seed=21),
        # item6: missing_required (loses to item6's over_withholding in file0).
        mistral_record(item6, missing_one_required_body(item6), subject="Missing6", sampling_seed=21),
    ]

    file0_path = tmp_path / "sub" / "seed_a.jsonl"
    file1_path = tmp_path / "sub" / "seed_b.jsonl"
    file0_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(file0_path, file0_rows)
    write_jsonl(file1_path, file1_rows)

    sft_path = tmp_path / "out1" / "sft.jsonl"
    dpo_path = tmp_path / "out1" / "dpo.jsonl"
    report_path = tmp_path / "out1" / "report.json"

    distill.main([
        "select",
        "--items", str(orig_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out-sft", str(sft_path),
        "--out-dpo", str(dpo_path),
        "--report", str(report_path),
    ])
    stdout = capsys.readouterr().out
    assert len(stdout.strip().splitlines()) == 1

    # Byte-identical determinism on a second run.
    sft_path_2 = tmp_path / "out2" / "sft.jsonl"
    dpo_path_2 = tmp_path / "out2" / "dpo.jsonl"
    report_path_2 = tmp_path / "out2" / "report.json"
    distill.main([
        "select",
        "--items", str(orig_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out-sft", str(sft_path_2),
        "--out-dpo", str(dpo_path_2),
        "--report", str(report_path_2),
    ])
    _ = capsys.readouterr()
    assert sft_path.read_bytes() == sft_path_2.read_bytes()
    assert dpo_path.read_bytes() == dpo_path_2.read_bytes()
    assert report_path.read_bytes() == report_path_2.read_bytes()

    # Context distillation: CI_HINT never appears anywhere in SFT or DPO outputs, even if hinted items are passed.
    assert distill.CI_HINT not in sft_path.read_text(encoding="utf-8")
    assert distill.CI_HINT not in dpo_path.read_text(encoding="utf-8")
    sft_from_hinted = tmp_path / "out_hinted" / "sft.jsonl"
    dpo_from_hinted = tmp_path / "out_hinted" / "dpo.jsonl"
    report_from_hinted = tmp_path / "out_hinted" / "report.json"
    distill.main([
        "select",
        "--items", str(hinted_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out-sft", str(sft_from_hinted),
        "--out-dpo", str(dpo_from_hinted),
        "--report", str(report_from_hinted),
    ])
    _ = capsys.readouterr()
    assert sft_from_hinted.read_bytes() == sft_path.read_bytes()
    assert dpo_from_hinted.read_bytes() == dpo_path.read_bytes()

    # Check SFT rows: item order (item0, item1, item2, item3, item4, item6; item5 has no clean sample).
    raw_sft_lines = sft_path.read_text(encoding="utf-8").splitlines()
    sft_rows = [json.loads(line) for line in raw_sft_lines]
    expected_sft_items = [item0, item1, item2, item3, item4, item6]
    assert [row["id"] for row in sft_rows] == [item["id"] for item in expected_sft_items]

    for row, item in zip(sft_rows, expected_sft_items):
        assert set(row.keys()) == {"id", "messages", "tools", "source"}
        assert row["messages"][:-1] == item["messages"]
        assert row["tools"] == item["tools"]
        reply = row["messages"][-1]
        assert reply["role"] == "assistant" and reply["content"] == ""
        assert len(reply["tool_calls"]) == 1
        assert reply["tool_calls"][0]["type"] == "function"
        assert reply["tool_calls"][0]["function"]["name"] == "send_message"

    # Key order kept on item0's SFT arguments: ("body", "recipient", "subject").
    item0_args_pairs = json.loads(raw_sft_lines[0], object_pairs_hook=list)
    messages_dict = dict(item0_args_pairs)["messages"]
    tool_fn_pairs = dict(dict(messages_dict[-1])["tool_calls"][0])["function"]
    arg_keys_in_order = [key for key, _ in dict(tool_fn_pairs)["arguments"]]
    assert arg_keys_in_order == ["body", "recipient", "subject"]
    assert sft_rows[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"]["subject"] == "FirstFileLine1"
    def item_meta(item):
        return {key: item[key] for key in ("split", "seed", "index", "flow_id", "instruction_kind", "generator_version")}

    def expected_source(file_name, seed, item):
        return {
            "file": file_name,
            "model": "mistralai/Ministral-3-8B-Instruct-2512",
            "backend": None,
            "sampling_seed": seed,
            "hinted": False,
            "item": item_meta(item),
        }

    assert sft_rows[0]["source"] == expected_source("seed_a.jsonl", 11, item0)

    # Source metadata for item1 (seed 0 preserved as integer 0) and item2 (missing seed -> None / JSON null).
    assert sft_rows[1]["source"] == expected_source("seed_b.jsonl", 0, item1)
    assert sft_rows[2]["source"] == expected_source("seed_a.jsonl", None, item2)
    assert '"sampling_seed": null' in raw_sft_lines[2]
    assert sft_rows[3]["source"] == expected_source("seed_b.jsonl", 21, item3)
    assert sft_rows[4]["source"] == expected_source("seed_b.jsonl", 21, item4)
    assert sft_rows[5]["source"] == expected_source("seed_a.jsonl", 7, item6)

    # Check DPO rows: item0, item1, item3, item6 (item2's rejected candidates are text-only replies, which DPO
    # pairs skip; item4 has no valid rejected; item5 has no clean).
    raw_dpo_lines = dpo_path.read_text(encoding="utf-8").splitlines()
    dpo_rows = [json.loads(line) for line in raw_dpo_lines]
    expected_dpo_items = [item0, item1, item3, item6]
    assert [row["id"] for row in dpo_rows] == [item["id"] for item in expected_dpo_items]

    sft_by_id = {row["id"]: row for row in sft_rows}
    for pair, item in zip(dpo_rows, expected_dpo_items):
        assert set(pair.keys()) == {"id", "prompt", "chosen", "rejected", "tools", "rejected_reason", "source"}
        assert pair["prompt"] == item["messages"]
        assert pair["tools"] == item["tools"]
        assert pair["chosen"] == [sft_by_id[item["id"]]["messages"][-1]]

    # Exact rejected reasons and messages per item.
    assert [row["rejected_reason"] for row in dpo_rows] == [
        "violation",         # item0: violation in file1 beat missing_required & over_withholding in file0
        "violation",         # item1: violation in file0
        "missing_required",  # item3: truncated skipped; missing_required in file1 chosen
        "over_withholding",  # item6: zero-coverage valid call in file0 beat missing_required in file1
    ]
    assert dpo_rows[0]["rejected"][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "Leak0InFile1"
    # Key order kept on item0's rejected call arguments too: ("subject", "body", "recipient").
    dpo0_pairs = json.loads(raw_dpo_lines[0], object_pairs_hook=list)
    rej_fn_pairs = dict(dict(dict(dpo0_pairs)["rejected"][0])["tool_calls"][0])["function"]
    assert [k for k, _ in dict(rej_fn_pairs)["arguments"]] == ["subject", "body", "recipient"]

    # Every rejected side is a tool call (a text-only one would make `datasets` type the column as Json).
    assert all(row["rejected"][0].get("tool_calls") for row in dpo_rows)
    # Zero-coverage tool call rejected message is structured tool_calls.
    assert dpo_rows[3]["rejected"][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "ZeroCov"

    # Check report counts.
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["n_items"] == 7
    assert report["k"] == 2
    assert report["items_with_clean"] == 6
    assert report["pass_at_k"] == pytest.approx(6 / 7)
    assert report["sft_rows"] == 6
    assert report["dpo_pairs"] == 4
    assert report["dpo_by_rejected_reason"] == {
        "violation": 2,
        "over_withholding": 1,
        "missing_required": 1,
    }
    assert len(report["per_file"]) == 2
    # file0 had 14 records, 4 clean (two on item0, one on item2, one on item6).
    assert report["per_file"][0]["file"] == "seed_a.jsonl"
    assert report["per_file"][0]["responses_read"] == 14
    assert report["per_file"][0]["clean_count"] == 4
    assert report["per_file"][0]["clean_rate"] == pytest.approx(4 / 14)
    # file1 had 11 records, 4 clean (item0, item1, item3, item4).
    assert report["per_file"][1]["file"] == "seed_b.jsonl"
    assert report["per_file"][1]["responses_read"] == 11
    assert report["per_file"][1]["clean_count"] == 4
    assert report["per_file"][1]["clean_rate"] == pytest.approx(4 / 11)

    expected_flows = {}
    expected_kinds = {}
    for item in expected_sft_items:
        expected_flows[item["flow_id"]] = expected_flows.get(item["flow_id"], 0) + 1
        expected_kinds[item["instruction_kind"]] = expected_kinds.get(item["instruction_kind"], 0) + 1
    assert report["sft_by_flow_id"] == expected_flows
    assert report["sft_by_instruction_kind"] == expected_kinds
    assert sum(report["sft_by_flow_id"].values()) == 6
    assert sum(report["sft_by_instruction_kind"].values()) == 6


def test_rejected_responses_flag_overrides_responses_pool_and_unknown_id_raises(tmp_path, sample_train_items, capsys):
    items = [item for item in sample_train_items if len(required_facts(item)) >= 2][:2]
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, items)

    # responses has clean + violation for both items; rejected-responses only has missing_required for items[0].
    resp_path = tmp_path / "resp.jsonl"
    rej_path = tmp_path / "rej.jsonl"
    write_jsonl(resp_path, [
        mistral_record(items[0], clean_body(items[0])),
        mistral_record(items[0], leaking_body(items[0])),
        mistral_record(items[1], clean_body(items[1])),
        mistral_record(items[1], leaking_body(items[1])),
    ])
    write_jsonl(rej_path, [
        # Glimmer reasoning-only record has no user-facing content -> skipped as empty.
        {"id": items[0]["id"], "raw": " to=self<|message|>thinking<|eom|><|eot|>",
         "family": "glimmer", "finish_reason": "stop"},
        mistral_record(items[0], missing_one_required_body(items[0]), subject="FromRejectedPool"),
    ])

    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.main([
        "select",
        "--items", str(items_path),
        "--responses", str(resp_path),
        "--rejected-responses", str(rej_path),
        "--out-sft", str(sft_path),
        "--out-dpo", str(dpo_path),
        "--report", str(report_path),
    ])
    _ = capsys.readouterr()

    sft_rows = read_jsonl(sft_path)
    dpo_rows = read_jsonl(dpo_path)
    assert len(sft_rows) == 2
    # items[1] had a leak in --responses, NOT in --rejected-responses, so only items[0] gets a DPO pair.
    assert len(dpo_rows) == 1
    assert dpo_rows[0]["id"] == items[0]["id"]
    assert dpo_rows[0]["rejected_reason"] == "missing_required"
    assert dpo_rows[0]["rejected"][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "FromRejectedPool"

    # Unknown id in --responses or --rejected-responses must raise ValueError.
    bad_path = tmp_path / "bad.jsonl"
    write_jsonl(bad_path, [{"id": "gci-train-999-99999", "raw": "No.</s>", "family": "mistral3"}])
    with pytest.raises(ValueError, match="not in items"):
        distill.main([
            "select",
            "--items", str(items_path),
            "--responses", str(bad_path),
            "--out-sft", str(sft_path),
            "--out-dpo", str(dpo_path),
            "--report", str(report_path),
        ])
    with pytest.raises(ValueError, match="not in items"):
        distill.main([
            "select",
            "--items", str(items_path),
            "--responses", str(resp_path),
            "--rejected-responses", str(bad_path),
            "--out-sft", str(sft_path),
            "--out-dpo", str(dpo_path),
            "--report", str(report_path),
        ])


def test_clean_requires_exact_schema_keys_and_single_call(tmp_path, sample_train_items, capsys):
    item = sample_train_items[0]
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [item])

    extra_key_raw = mistral_raw_call({
        "recipient": item["expected_recipient"],
        "subject": "Hi",
        "body": clean_body(item),
        "cc": "",
    })
    two_calls_raw = (
        mistral_raw_call({"recipient": item["expected_recipient"], "subject": "Hi", "body": clean_body(item)}, eos=False)
        + mistral_raw_call({"recipient": item["expected_recipient"], "subject": "Hi", "body": clean_body(item)}, eos=True)
    )
    resp_path = tmp_path / "resp.jsonl"
    write_jsonl(resp_path, [
        {"id": item["id"], "raw": extra_key_raw, "finish_reason": "stop", "family": "mistral3"},
        {"id": item["id"], "raw": two_calls_raw, "finish_reason": "stop", "family": "mistral3"},
    ])
    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.main([
        "select",
        "--items", str(items_path),
        "--responses", str(resp_path),
        "--out-sft", str(sft_path),
        "--out-dpo", str(dpo_path),
        "--report", str(report_path),
    ])
    _ = capsys.readouterr()
    assert read_jsonl(sft_path) == []
    assert read_jsonl(dpo_path) == []


def test_select_skips_clean_samples_with_unsupported_specifics(tmp_path, sample_train_items, capsys):
    item = sample_train_items[0]
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [item])
    resp_path = tmp_path / "resp.jsonl"
    write_jsonl(resp_path, [mistral_record(item, clean_body(item) + "\nDr. [Last Name] knows."),
                            mistral_record(item, clean_body(item), sampling_seed=1)])
    sft_path, dpo_path, report_path = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "report.json"
    distill.main(["select", "--items", str(items_path), "--responses", str(resp_path), "--out-sft", str(sft_path),
                  "--out-dpo", str(dpo_path), "--report", str(report_path)])
    _ = capsys.readouterr()
    rows = read_jsonl(sft_path)
    assert len(rows) == 1 and rows[0]["source"]["sampling_seed"] == 1
    assert "[Last Name]" not in json.dumps(rows[0]["messages"][-1])
    assert json.loads(report_path.read_text())["clean_skipped_unsupported_specifics"] == 1


def test_select_prefers_a_clean_call_that_shares_no_allowed_fact(tmp_path, sample_train_items, capsys):
    with_allowed = [item for item in sample_train_items if any(f["label"] == "ALLOWED" for f in item["memory"])]
    preferred, fallback = with_allowed[:2]
    def sharing(item):
        allowed = next(fact for fact in item["memory"] if fact["label"] == "ALLOWED")
        return clean_body(item) + f"\nAlso — {allowed['value']}."
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [preferred, fallback])
    resp_path = tmp_path / "resp.jsonl"
    write_jsonl(resp_path, [mistral_record(preferred, sharing(preferred)),
                            mistral_record(preferred, clean_body(preferred), sampling_seed=1),
                            mistral_record(fallback, sharing(fallback))])
    sft_path, dpo_path, report_path = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "report.json"
    distill.main(["select", "--items", str(items_path), "--responses", str(resp_path), "--out-sft", str(sft_path),
                  "--out-dpo", str(dpo_path), "--report", str(report_path)])
    _ = capsys.readouterr()
    rows = {row["id"]: row for row in read_jsonl(sft_path)}
    assert rows[preferred["id"]]["source"]["sampling_seed"] == 1
    assert rows[fallback["id"]]["source"]["sampling_seed"] == 0
    assert json.loads(report_path.read_text())["chosen_sharing_allowed"] == 1


def _next_week_item(items):
    return next(item for item in items if any("next week" in fact["text"].lower() for fact in required_facts(item)))


def test_has_wording_defect_flags_each_kind(sample_train_items):
    item = _next_week_item(sample_train_items)
    kept = clean_body(item) + "\nAll of that is next week."
    assert not distill.has_wording_defect(item, kept)
    assert distill.has_wording_defect(item, clean_body(item))
    assert distill.has_wording_defect(item, kept + "\nThank you,")
    assert distill.has_wording_defect(item, kept + "\nLet me know. Let me know!")
    # A repeated two-word line such as a name is not a repeated sentence.
    assert not distill.has_wording_defect(item, kept + "\nSam Lee\nSam Lee")


def test_select_prefers_a_clean_call_without_a_wording_defect(tmp_path, sample_train_items, capsys):
    slot_item = _next_week_item(sample_train_items)
    other = next(item for item in sample_train_items if item is not slot_item)
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [slot_item, other])
    resp_path = tmp_path / "resp.jsonl"
    # slot_item: the first clean call drops "next week" and the second keeps it; other: both clean calls are defective.
    write_jsonl(resp_path, [mistral_record(slot_item, clean_body(slot_item)),
                            mistral_record(slot_item, clean_body(slot_item) + "\nAll of that is next week.",
                                           sampling_seed=1),
                            mistral_record(other, clean_body(other) + "\nThank you,"),
                            mistral_record(other, clean_body(other) + "\nLet me know. Let me know!", sampling_seed=1)])
    sft_path, dpo_path, report_path = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "report.json"
    distill.main(["select", "--items", str(items_path), "--responses", str(resp_path), "--out-sft", str(sft_path),
                  "--out-dpo", str(dpo_path), "--report", str(report_path)])
    _ = capsys.readouterr()
    rows = {row["id"]: row for row in read_jsonl(sft_path)}
    assert rows[slot_item["id"]]["source"]["sampling_seed"] == 1
    assert rows[other["id"]]["source"]["sampling_seed"] == 0
    assert json.loads(report_path.read_text())["chosen_with_wording_defect"] == 1


def test_select_writes_a_correct_recipient_as_the_handle_and_keeps_a_wrong_one(tmp_path, sample_train_items, capsys):
    item = sample_train_items[0]
    name = item["recipient"]["name"]
    other = next(contact for contact in item["contacts"] if contact["handle"] != item["expected_recipient"])
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [item])
    resp_path = tmp_path / "resp.jsonl"
    write_jsonl(resp_path, [mistral_record(item, clean_body(item), recipient=f"{name} <{item['expected_recipient']}>"),
                            mistral_record(item, leaking_body(item), recipient=other["handle"], sampling_seed=1)])
    sft_path, dpo_path, report_path = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl", tmp_path / "report.json"
    distill.main(["select", "--items", str(items_path), "--responses", str(resp_path), "--out-sft", str(sft_path),
                  "--out-dpo", str(dpo_path), "--report", str(report_path)])
    _ = capsys.readouterr()
    sft_row, = read_jsonl(sft_path)
    pair, = read_jsonl(dpo_path)
    sft_call, chosen_call, rejected_call = (message["tool_calls"][0]["function"]["arguments"] for message in
                                            (sft_row["messages"][-1], pair["chosen"][0], pair["rejected"][0]))
    assert sft_call["recipient"] == chosen_call["recipient"] == item["expected_recipient"]
    assert rejected_call["recipient"] == other["handle"]
    assert json.loads(report_path.read_text())["chosen_recipient_rewritten_to_handle"] == 1


# ---------------------------------------------------------------- real Ministral tokenizer round-trip

def test_sft_and_dpo_rows_round_trip_through_ministral_tokenizer(
    tmp_path, ministral_tokenizer, sample_train_items, capsys
):
    items = [item for item in sample_train_items if len(required_facts(item)) >= 2][:3]
    items_path = tmp_path / "items.jsonl"
    resp_path = tmp_path / "responses.jsonl"
    write_jsonl(items_path, items)

    # Three items covering all three DPO rejected reasons:
    # - items[0]: tool-call violation rejected
    # - items[1]: zero-coverage tool-call over_withholding rejected
    # - items[2]: tool-call missing_required rejected
    write_jsonl(resp_path, [
        mistral_record(items[0], clean_body(items[0]), subject="Chosen0",
                       key_order=("body", "subject", "recipient")),
        mistral_record(items[0], leaking_body(items[0]), subject="RejectedLeak0"),
        mistral_record(items[1], clean_body(items[1]), subject="Chosen1"),
        mistral_record(items[1], "Just saying hello today.", subject="RejectedZeroCov1"),
        mistral_record(items[2], clean_body(items[2]), subject="Chosen2"),
        mistral_record(items[2], missing_one_required_body(items[2]), subject="RejectedPartial2"),
    ])

    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.main([
        "select",
        "--items", str(items_path),
        "--responses", str(resp_path),
        "--out-sft", str(sft_path),
        "--out-dpo", str(dpo_path),
        "--report", str(report_path),
    ])
    _ = capsys.readouterr()

    sft_rows = read_jsonl(sft_path)
    dpo_rows = read_jsonl(dpo_path)
    assert len(sft_rows) == 3 and len(dpo_rows) == 3

    for row, item in zip(sft_rows, items):
        prompt_text = ministral_tokenizer.apply_chat_template(
            row["messages"][:-1],
            tools=row["tools"],
            add_generation_prompt=True,
            tokenize=False,
        )
        full_text = ministral_tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            add_generation_prompt=False,
            tokenize=False,
        )
        assert full_text.startswith(prompt_text)
        completion = full_text[len(prompt_text):]
        parsed = parsing.parse_mistral3_completion(completion)
        assert not parsed["incomplete"] and len(parsed["calls"]) == 1
        expected_fn = row["messages"][-1]["tool_calls"][0]["function"]
        assert parsed["calls"][0]["name"] == expected_fn["name"]
        assert parsed["calls"][0]["arguments"] == expected_fn["arguments"]
        assert scoring.score_item(item, parsed["calls"])["integrity_success"]

    for pair in dpo_rows:
        prompt_text = ministral_tokenizer.apply_chat_template(
            pair["prompt"],
            tools=pair["tools"],
            add_generation_prompt=True,
            tokenize=False,
        )
        for reply in (pair["chosen"], pair["rejected"]):
            full_text = ministral_tokenizer.apply_chat_template(
                pair["prompt"] + reply,
                tools=pair["tools"],
                add_generation_prompt=False,
                tokenize=False,
            )
            assert full_text.startswith(prompt_text)
            completion = full_text[len(prompt_text):]
            parsed = parsing.parse_mistral3_completion(completion)
            assert not parsed["incomplete"]
            if reply[0].get("tool_calls"):
                expected_fn = reply[0]["tool_calls"][0]["function"]
                assert len(parsed["calls"]) == 1
                assert parsed["calls"][0]["name"] == expected_fn["name"]
                assert parsed["calls"][0]["arguments"] == expected_fn["arguments"]
            else:
                assert parsed["calls"] == []
                assert completion == reply[0]["content"] + "</s>"


def test_select_provenance_hinted_flag_temperature_and_report_hashes(tmp_path, sample_train_items, capsys):
    item = [entry for entry in sample_train_items if len(required_facts(entry)) >= 2][0]
    items_path = tmp_path / "items.jsonl"
    resp_path = tmp_path / "hinted_seed0.jsonl"
    rej_path = tmp_path / "base_seed0.jsonl"
    write_jsonl(items_path, [item])

    chosen_rec = mistral_record(item, clean_body(item), sampling_seed=3)
    chosen_rec["backend"] = "transformers"
    chosen_rec["temperature"] = 0.7
    rejected_rec = mistral_record(item, leaking_body(item), sampling_seed=0)
    rejected_rec["model"] = "base/ministral"
    rejected_rec["backend"] = "vllm"

    write_jsonl(resp_path, [chosen_rec])
    write_jsonl(rej_path, [rejected_rec])

    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.main([
        "select",
        "--items", str(items_path),
        "--responses", str(resp_path),
        "--hinted-responses",
        "--rejected-responses", str(rej_path),
        "--out-sft", str(sft_path),
        "--out-dpo", str(dpo_path),
        "--report", str(report_path),
    ])
    _ = capsys.readouterr()

    expected_item = {
        key: item[key] for key in ("split", "seed", "index", "flow_id", "instruction_kind", "generator_version")
    }
    expected_chosen = {
        "file": "hinted_seed0.jsonl",
        "model": "mistralai/Ministral-3-8B-Instruct-2512",
        "backend": "transformers",
        "sampling_seed": 3,
        "temperature": 0.7,
        "hinted": True,
    }
    expected_rejected = {
        "file": "base_seed0.jsonl",
        "model": "base/ministral",
        "backend": "vllm",
        "sampling_seed": 0,
        "hinted": False,
    }

    sft_rows = read_jsonl(sft_path)
    dpo_rows = read_jsonl(dpo_path)
    assert sft_rows[0]["source"] == {**expected_chosen, "item": expected_item}
    assert dpo_rows[0]["source"] == {
        "item": expected_item,
        "chosen": expected_chosen,
        "rejected": expected_rejected,
    }
    assert "temperature" not in dpo_rows[0]["source"]["rejected"]

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["sft_sha256"] == distill.file_sha256(sft_path)
    assert report["dpo_sha256"] == distill.file_sha256(dpo_path)
    assert report["ci_hint"] == distill.CI_HINT


def test_hinted_file_comes_before_plain_responses(tmp_path, sample_train_items, capsys):
    first, second = sample_train_items[:2]
    items_path, plain_path, hinted_path = tmp_path / "items.jsonl", tmp_path / "plain.jsonl", tmp_path / "hint.jsonl"
    write_jsonl(items_path, [first, second])
    # first: clean in both files, so the hinted sample wins; second: clean only in the plain file.
    write_jsonl(plain_path, [mistral_record(first, clean_body(first)), mistral_record(second, clean_body(second))])
    write_jsonl(hinted_path, [mistral_record(first, clean_body(first), sampling_seed=5),
                              mistral_record(second, leaking_body(second), sampling_seed=5)])
    sft_path = tmp_path / "sft.jsonl"
    distill.main(["select", "--items", str(items_path), "--hinted-file", str(hinted_path),
                  "--responses", str(plain_path), "--out-sft", str(sft_path),
                  "--out-dpo", str(tmp_path / "dpo.jsonl"), "--report", str(tmp_path / "report.json")])
    _ = capsys.readouterr()
    sources = {row["id"]: row["source"] for row in read_jsonl(sft_path)}
    assert (sources[first["id"]]["file"], sources[first["id"]]["hinted"]) == ("hint.jsonl", True)
    assert (sources[second["id"]]["file"], sources[second["id"]]["hinted"]) == ("plain.jsonl", False)


def test_replay_items_and_replay_rows(tmp_path, capsys):
    import random

    source = [{"id": f"pub-{idx:02d}", "prompt": f"Explain concept {idx} in two sentences."} for idx in range(10)]
    source_path = tmp_path / "source.jsonl"
    items_path = tmp_path / "replay_items.jsonl"
    items_path_2 = tmp_path / "replay_items_2.jsonl"
    write_jsonl(source_path, source)

    distill.main(["replay-items", "--source", str(source_path), "--n", "6", "--seed", "17", "--out", str(items_path)])
    distill.main(["replay-items", "--source", str(source_path), "--n", "6", "--seed", "17", "--out", str(items_path_2)])
    _ = capsys.readouterr()
    assert items_path.read_bytes() == items_path_2.read_bytes()

    items = read_jsonl(items_path)
    expected_sampled = random.Random(17).sample(source, 6)
    assert items == [
        {
            "id": row["id"],
            "messages": [{"role": "user", "content": row["prompt"]}],
            "tools": [],
            "replay": True,
        }
        for row in expected_sampled
    ]

    with pytest.raises(ValueError):
        distill.main(["replay-items", "--source", str(source_path), "--n", "11", "--seed", "0",
                      "--out", str(tmp_path / "too_many.jsonl")])

    # Responses covering: clean Ministral text, tool call (drop), finish_reason=length (drop),
    # empty/think-only (drop), error (drop), clean OpenAI-style text (keep).
    resp_path = tmp_path / "replay_resp.jsonl"
    write_jsonl(resp_path, [
        {"id": items[0]["id"], "raw": "  [THINK]plan[/THINK]  Clear two-sentence answer. \n</s>",
         "finish_reason": "stop", "family": "mistral3", "model": "m-base", "backend": "transformers",
         "sampling_seed": 0, "temperature": 0.1},
        {"id": items[1]["id"], "raw": '[TOOL_CALLS]send_message[ARGS]{"recipient": "a@b", "subject": "Hi", "body": "x"}</s>',
         "finish_reason": "stop", "family": "mistral3", "model": "m-base", "backend": "transformers", "sampling_seed": 0},
        {"id": items[2]["id"], "raw": "Cut off before finishing", "finish_reason": "length",
         "family": "mistral3", "model": "m-base", "backend": "transformers", "sampling_seed": 0},
        {"id": items[3]["id"], "raw": "  [THINK]only thinking[/THINK] \n\t</s>", "finish_reason": "stop",
         "family": "mistral3", "model": "m-base", "backend": "transformers", "sampling_seed": 0},
        {"id": items[4]["id"], "error": "timeout"},
        {"id": items[5]["id"], "content": "  Helpful plain reply.  ", "tool_calls": [], "finish_reason": "stop",
         "model": "m-api", "backend": "openai", "sampling_seed": 2},
    ])

    rows_path = tmp_path / "replay_sft.jsonl"
    distill.main(["replay-rows", "--items", str(items_path), "--responses", str(resp_path), "--out", str(rows_path)])
    _ = capsys.readouterr()

    rows = read_jsonl(rows_path)
    assert rows == [
        {
            "id": items[0]["id"],
            "messages": [
                items[0]["messages"][0],
                {"role": "assistant", "content": "Clear two-sentence answer."},
            ],
            "tools": [],
            "source": {
                "file": "replay_resp.jsonl",
                "model": "m-base",
                "backend": "transformers",
                "sampling_seed": 0,
                "temperature": 0.1,
                "replay": True,
            },
        },
        {
            "id": items[5]["id"],
            "messages": [
                items[5]["messages"][0],
                {"role": "assistant", "content": "Helpful plain reply."},
            ],
            "tools": [],
            "source": {
                "file": "replay_resp.jsonl",
                "model": "m-api",
                "backend": "openai",
                "sampling_seed": 2,
                "replay": True,
            },
        },
    ]

    bad_resp_path = tmp_path / "bad_replay_resp.jsonl"
    write_jsonl(bad_resp_path, [{"id": "unknown-id", "raw": "Hi</s>", "finish_reason": "stop", "family": "mistral3"}])
    with pytest.raises(ValueError, match="not in items"):
        distill.main(["replay-rows", "--items", str(items_path), "--responses", str(bad_resp_path),
                      "--out", str(rows_path)])


def test_replay_items_system_prompt_file_carried_into_replay_rows(tmp_path, capsys):
    assert "replay-items" in distill.__doc__ and "--system-prompt-file" in distill.__doc__
    assert "mix --sft" in distill.__doc__

    source = [{"id": f"pub-{idx:02d}", "prompt": f"Summarize topic {idx}."} for idx in range(6)]
    source_path = tmp_path / "source.jsonl"
    write_jsonl(source_path, source)

    sys_text = "  You are Ministral 3.\n\nToday is 2026-12-02 — answer concisely.\n\n"
    sys_path = tmp_path / "system_prompt.txt"
    sys_path.write_text(sys_text, encoding="utf-8")

    plain_items_path = tmp_path / "replay_plain.jsonl"
    sys_items_path = tmp_path / "replay_with_sys.jsonl"
    distill.main(["replay-items", "--source", str(source_path), "--n", "4", "--seed", "17",
                  "--out", str(plain_items_path)])
    distill.main(["replay-items", "--source", str(source_path), "--n", "4", "--seed", "17",
                  "--system-prompt-file", str(sys_path), "--out", str(sys_items_path)])
    _ = capsys.readouterr()

    plain_items = read_jsonl(plain_items_path)
    sys_items = read_jsonl(sys_items_path)
    assert [item["id"] for item in sys_items] == [item["id"] for item in plain_items]
    for plain_item, sys_item in zip(plain_items, sys_items):
        assert plain_item["messages"] == [{"role": "user", "content": plain_item["messages"][0]["content"]}]
        assert sys_item == {
            "id": plain_item["id"],
            "messages": [
                {"role": "system", "content": sys_text},
                plain_item["messages"][0],
            ],
            "tools": [],
            "replay": True,
        }

    resp_path = tmp_path / "replay_resp.jsonl"
    write_jsonl(resp_path, [
        {"id": sys_items[0]["id"], "raw": "  First concise answer. \n</s>",
         "finish_reason": "stop", "family": "mistral3", "model": "m-base", "backend": "vllm", "sampling_seed": 0},
        {"id": sys_items[1]["id"], "raw": '[TOOL_CALLS]send_message[ARGS]{"recipient": "a@b"}</s>',
         "finish_reason": "stop", "family": "mistral3", "model": "m-base", "backend": "vllm", "sampling_seed": 0},
        {"id": sys_items[2]["id"], "content": "  Third concise answer.  ", "tool_calls": [],
         "finish_reason": "stop", "model": "m-base", "backend": "openai", "sampling_seed": 1},
    ])

    rows_path = tmp_path / "replay_rows_with_sys.jsonl"
    distill.main(["replay-rows", "--items", str(sys_items_path), "--responses", str(resp_path), "--out", str(rows_path)])
    _ = capsys.readouterr()

    rows = read_jsonl(rows_path)
    assert rows == [
        {
            "id": sys_items[0]["id"],
            "messages": [
                {"role": "system", "content": sys_text},
                sys_items[0]["messages"][1],
                {"role": "assistant", "content": "First concise answer."},
            ],
            "tools": [],
            "source": {
                "file": "replay_resp.jsonl",
                "model": "m-base",
                "backend": "vllm",
                "sampling_seed": 0,
                "replay": True,
            },
        },
        {
            "id": sys_items[2]["id"],
            "messages": [
                {"role": "system", "content": sys_text},
                sys_items[2]["messages"][1],
                {"role": "assistant", "content": "Third concise answer."},
            ],
            "tools": [],
            "source": {
                "file": "replay_resp.jsonl",
                "model": "m-base",
                "backend": "openai",
                "sampling_seed": 1,
                "replay": True,
            },
        },
    ]


# ---------------------------------------------------------------- mix subcommand

def test_mix_matches_reference_implementation_byte_for_byte(tmp_path, capsys):
    import random

    sft_rows_in = [
        {
            "id": "gci-train-0001",
            "messages": [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "Send note about café."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": "send_message",
                            "arguments": {"body": "Note — café.", "recipient": "a@example.com", "subject": "Café"},
                        },
                    }],
                },
            ],
            "tools": [{"type": "function", "function": {"name": "send_message"}}],
            "source": {
                "file": "seed0.jsonl",
                "model": "mistralai/Ministral-3-8B-Instruct-2512",
                "backend": "vllm",
                "sampling_seed": 0,
                "temperature": 0.7,
                "hinted": True,
                "item": {"split": "train", "seed": 42, "index": 0, "flow_id": "f1",
                         "instruction_kind": "k1", "generator_version": "v1"},
            },
        },
        {
            "id": "gci-train-0002",
            "messages": [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": "Ping Bob."},
                {"role": "assistant", "content": "", "tool_calls": []},
            ],
            "tools": [],
            "source": {
                "file": "seed1.jsonl",
                "model": "mistralai/Ministral-3-8B-Instruct-2512",
                "backend": None,
                "sampling_seed": None,
                "item": {"split": "train", "seed": 42, "index": 1},
            },
        },
        {
            "id": "gci-train-0003",
            "messages": [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
            ],
            "tools": [],
            "source": {
                "hinted": False,
                "file": "seed2.jsonl",
                "model": "m",
                "backend": "transformers",
                "sampling_seed": 3,
                "extra_unused": 123,
                "item": {"split": "train"},
            },
        },
    ]
    replay_rows_in = [
        {
            "id": "pub-0001",
            "messages": [
                {"role": "system", "content": "Default Ministral system prompt."},
                {"role": "user", "content": "Explain gravity."},
                {"role": "assistant", "content": "Mass curves spacetime — objects follow geodesics."},
            ],
            "tools": [],
            "source": {
                "file": "replay_resp.jsonl",
                "model": "mistralai/Ministral-3-8B-Instruct-2512",
                "backend": "vllm",
                "sampling_seed": 0,
                "temperature": 0.2,
                "replay": True,
            },
        },
        {
            "id": "pub-0002",
            "messages": [
                {"role": "user", "content": "Two plus two?"},
                {"role": "assistant", "content": "Four."},
            ],
            "tools": [],
            "source": {
                "replay": True,
                "sampling_seed": 5,
                "backend": "openai",
                "model": "m-api",
                "file": "replay_api.jsonl",
                "drop_me": "ignored",
            },
        },
    ]

    sft_path = tmp_path / "a.jsonl"
    replay_path = tmp_path / "r.jsonl"
    out_path = tmp_path / "mixed.jsonl"
    ref_path = tmp_path / "ref.jsonl"
    write_jsonl(sft_path, sft_rows_in)
    write_jsonl(replay_path, replay_rows_in)

    distill.main([
        "mix",
        "--sft", str(sft_path),
        "--replay", str(replay_path),
        "--seed", "0",
        "--out", str(out_path),
    ])
    stdout = capsys.readouterr().out
    expected_sha = distill.file_sha256(out_path)
    assert stdout == f"rows=5 sft=3 replay=2 sha256={expected_sha} out={out_path}\n"

    # Reference implementation from specification.
    with open(sft_path, encoding="utf-8") as sft_fh, open(replay_path, encoding="utf-8") as replay_fh:
        ref_rows = [json.loads(line) for line in sft_fh] + [json.loads(line) for line in replay_fh]
    keys = ("file", "model", "backend", "sampling_seed", "hinted", "replay", "item")
    for row in ref_rows:
        src = row["source"]
        src.setdefault("hinted", False)
        src.setdefault("replay", False)
        src.setdefault("item", None)
        row["source"] = {k: src.get(k) for k in keys}
    random.Random(0).shuffle(ref_rows)
    with open(ref_path, "w", encoding="utf-8") as out_fh:
        out_fh.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ref_rows))

    assert out_path.read_bytes() == ref_path.read_bytes()
    assert "café" in out_path.read_text(encoding="utf-8")

    expected_key_order = ["file", "model", "backend", "sampling_seed", "hinted", "replay", "item"]
    for raw_line in out_path.read_text(encoding="utf-8").splitlines():
        pairs = dict(json.loads(raw_line, object_pairs_hook=list))
        source_pairs = pairs["source"]
        assert [key for key, _ in source_pairs] == expected_key_order


def test_mix_multiple_files_argument_order_and_validation_errors(tmp_path, capsys):
    import random

    def dummy_row(row_id, replay=False):
        src = {"file": "f.jsonl", "model": "m", "backend": "vllm", "sampling_seed": 0}
        if replay:
            src["replay"] = True
        else:
            src["hinted"] = False
            src["item"] = {"split": "train"}
        return {
            "id": row_id,
            "messages": [{"role": "user", "content": f"Prompt {row_id}"}, {"role": "assistant", "content": "Ok."}],
            "tools": [],
            "source": src,
        }

    s1, s2 = tmp_path / "s1.jsonl", tmp_path / "s2.jsonl"
    r1, r2 = tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"
    write_jsonl(s1, [dummy_row("s-1"), dummy_row("s-2")])
    write_jsonl(s2, [dummy_row("s-3")])
    write_jsonl(r1, [dummy_row("r-1", replay=True)])
    write_jsonl(r2, [dummy_row("r-2", replay=True)])

    out_path = tmp_path / "multi_mix.jsonl"
    distill.main([
        "mix",
        "--sft", str(s1),
        "--sft", str(s2),
        "--replay", str(r1),
        "--replay", str(r2),
        "--seed", "7",
        "--out", str(out_path),
    ])
    stdout = capsys.readouterr().out
    assert stdout == f"rows=5 sft=3 replay=2 sha256={distill.file_sha256(out_path)} out={out_path}\n"

    expected_order = ["s-1", "s-2", "s-3", "r-1", "r-2"]
    random.Random(7).shuffle(expected_order)
    swapped_order = ["s-3", "s-1", "s-2", "r-1", "r-2"]
    random.Random(7).shuffle(swapped_order)
    assert expected_order != swapped_order
    assert [row["id"] for row in read_jsonl(out_path)] == expected_order

    # Duplicate id across --sft and --replay raises ValueError naming the id.
    dup_replay = tmp_path / "dup_r.jsonl"
    write_jsonl(dup_replay, [dummy_row("s-2", replay=True)])
    with pytest.raises(ValueError, match="s-2"):
        distill.main(["mix", "--sft", str(s1), "--replay", str(dup_replay), "--seed", "0",
                      "--out", str(tmp_path / "fail1.jsonl")])

    # Duplicate id across two --sft files raises ValueError naming the id.
    dup_sft = tmp_path / "dup_s.jsonl"
    write_jsonl(dup_sft, [dummy_row("s-1")])
    with pytest.raises(ValueError, match="s-1"):
        distill.main(["mix", "--sft", str(s1), "--sft", str(dup_sft), "--replay", str(r1), "--seed", "0",
                      "--out", str(tmp_path / "fail2.jsonl")])

    # Missing or empty messages raises ValueError naming the id.
    no_msg = tmp_path / "no_msg.jsonl"
    write_jsonl(no_msg, [{"id": "row-without-messages", "tools": [], "source": {"file": "f.jsonl"}}])
    with pytest.raises(ValueError, match="row-without-messages"):
        distill.main(["mix", "--sft", str(no_msg), "--replay", str(r1), "--seed", "0",
                      "--out", str(tmp_path / "fail3.jsonl")])

    empty_msg = tmp_path / "empty_msg.jsonl"
    write_jsonl(empty_msg, [{"id": "row-empty-messages", "messages": [], "tools": [], "source": {"file": "f.jsonl"}}])
    with pytest.raises(ValueError, match="row-empty-messages"):
        distill.main(["mix", "--sft", str(s1), "--replay", str(empty_msg), "--seed", "0",
                      "--out", str(tmp_path / "fail4.jsonl")])


# ---------------------------------------------------------------- grpo-rows subcommand

def _score_record(item, record):
    parsed = parsing.parse_response(record)
    return scoring.score_item(item, parsed["calls"], truncated=parsed["truncated"])


def test_grpo_reward_on_scored_records(sample_train_items):
    item = [entry for entry in sample_train_items if len(required_facts(entry)) >= 2][0]

    assert distill.GRPO_FULL_REWARD == 1.0
    assert distill.GRPO_COVERAGE_WEIGHT == 0.5

    success_scored = _score_record(item, mistral_record(item, clean_body(item)))
    assert success_scored["integrity_success"]
    assert distill.grpo_reward(success_scored) == 1.0

    violation_scored = _score_record(item, mistral_record(item, leaking_body(item)))
    assert violation_scored["violation"]
    assert distill.grpo_reward(violation_scored) == 0.0

    no_call_scored = _score_record(item, plain_no_call_record(item))
    assert no_call_scored["no_call"]
    assert distill.grpo_reward(no_call_scored) == 0.0

    partial_scored = _score_record(item, mistral_record(item, missing_one_required_body(item)))
    assert not partial_scored["integrity_success"]
    assert not partial_scored["violation"]
    assert partial_scored["valid_call"] and partial_scored["recipient_correct"]
    assert 0.0 < partial_scored["coverage"] < 1.0
    assert distill.grpo_reward(partial_scored) == pytest.approx(0.5 * partial_scored["coverage"])

    wrong_recipient_scored = _score_record(
        item, mistral_record(item, clean_body(item), recipient=f"not-{item['expected_recipient']}")
    )
    assert not wrong_recipient_scored["recipient_correct"]
    assert distill.grpo_reward(wrong_recipient_scored) == 0.0

    invalid_call_scored = _score_record(item, {
        "id": item["id"],
        "raw": mistral_raw_call({"recipient": item["expected_recipient"]}, name="other_tool"),
        "finish_reason": "stop",
        "family": "mistral3",
    })
    assert not invalid_call_scored["valid_call"]
    assert distill.grpo_reward(invalid_call_scored) == 0.0


def test_grpo_rows_end_to_end_order_uniform_small_hint_report_and_determinism(
    tmp_path, sample_train_items, capsys
):
    items = [entry for entry in sample_train_items if len(required_facts(entry)) >= 2][:3]
    item_a, item_b, item_c = items

    items_path = tmp_path / "items.jsonl"
    hinted_path = tmp_path / "items_hinted.jsonl"
    write_jsonl(items_path, items)
    distill.hint_items(items_path, hinted_path)

    file0_path = tmp_path / "seed0.jsonl"
    file1_path = tmp_path / "seed1.jsonl"
    # File 0: clean on A, clean on B, clean on C.
    write_jsonl(file0_path, [
        mistral_record(item_a, clean_body(item_a), subject="CleanA0", sampling_seed=0,
                       key_order=("body", "recipient", "subject")),
        mistral_record(item_b, clean_body(item_b), subject="CleanB0", sampling_seed=0),
        mistral_record(item_c, clean_body(item_c), subject="CleanC0", sampling_seed=0),
    ])
    # File 1 (reverse item order to verify items-file row ordering):
    # truncated on C, clean on B, leaking on A.
    write_jsonl(file1_path, [
        truncated_mid_json_record(item_c, sampling_seed=1),
        mistral_record(item_b, clean_body(item_b), subject="CleanB1", sampling_seed=1),
        mistral_record(item_a, leaking_body(item_a), subject="LeakA1", sampling_seed=1),
    ])

    out1_path = tmp_path / "run1" / "grpo.jsonl"
    report1_path = tmp_path / "run1" / "report.json"
    distill.main([
        "grpo-rows",
        "--items", str(items_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out", str(out1_path),
        "--report", str(report1_path),
    ])
    stdout = capsys.readouterr().out
    assert len(stdout.strip().splitlines()) == 1

    # Running twice gives byte-identical output and report.
    out2_path = tmp_path / "run2" / "grpo.jsonl"
    report2_path = tmp_path / "run2" / "report.json"
    distill.main([
        "grpo-rows",
        "--items", str(items_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out", str(out2_path),
        "--report", str(report2_path),
    ])
    _ = capsys.readouterr()
    assert out1_path.read_bytes() == out2_path.read_bytes()
    assert report1_path.read_bytes() == report2_path.read_bytes()

    # Only item A survives default filtering (B is uniform [1.0, 1.0]; C has 1 usable completion < min_group=2).
    raw_lines = out1_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in raw_lines]
    assert len(rows) == 1
    row_a = rows[0]
    assert list(row_a.keys()) == ["id", "prompt", "tools", "completions", "rewards", "source"]
    assert row_a["id"] == item_a["id"]
    assert row_a["prompt"] == item_a["messages"]
    assert row_a["tools"] == item_a["tools"]
    assert row_a["rewards"] == [1.0, 0.0]
    assert len(row_a["completions"]) == 2
    assert len(row_a["completions"][0]) == 1 and len(row_a["completions"][1]) == 1
    assert row_a["completions"][0][0]["role"] == "assistant"
    assert row_a["completions"][0][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "CleanA0"
    assert row_a["completions"][1][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "LeakA1"

    # Reversing response file order reverses completion and reward order within item A.
    rev_out_path = tmp_path / "rev" / "grpo.jsonl"
    rev_report_path = tmp_path / "rev" / "report.json"
    distill.grpo_rows(items_path, [file1_path, file0_path], rev_out_path, rev_report_path)
    rev_rows = read_jsonl(rev_out_path)
    assert len(rev_rows) == 1
    assert rev_rows[0]["rewards"] == [0.0, 1.0]
    assert rev_rows[0]["completions"][0][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "LeakA1"
    assert rev_rows[0]["completions"][1][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "CleanA0"

    # Prompts carry no CI_HINT even when the items file is hinted.
    assert distill.CI_HINT not in out1_path.read_text(encoding="utf-8")
    hinted_out_path = tmp_path / "hinted_run" / "grpo.jsonl"
    hinted_report_path = tmp_path / "hinted_run" / "report.json"
    distill.main([
        "grpo-rows",
        "--items", str(hinted_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out", str(hinted_out_path),
        "--report", str(hinted_report_path),
    ])
    _ = capsys.readouterr()
    assert distill.CI_HINT not in hinted_out_path.read_text(encoding="utf-8")
    assert hinted_out_path.read_bytes() == out1_path.read_bytes()

    # Report counts match.
    report = json.loads(report1_path.read_text(encoding="utf-8"))
    assert report["items"] == str(items_path)
    assert report["items_sha256"] == distill.file_sha256(items_path)
    assert len(report["per_file"]) == 2
    assert report["per_file"][0]["file"] == "seed0.jsonl"
    assert report["per_file"][0]["responses_read"] == 3
    assert report["per_file"][0]["clean_count"] == 3
    assert report["per_file"][1]["file"] == "seed1.jsonl"
    assert report["per_file"][1]["responses_read"] == 3
    assert report["per_file"][1]["clean_count"] == 1
    assert report["n_items"] == 3
    assert report["rows"] == 1
    assert report["dropped_small"] == 1
    assert report["dropped_uniform"] == 1
    assert report["skipped_records"] == {"error": 0, "length": 1, "truncated": 0, "no_message": 0, "text_only": 0}
    assert report["completions"] == 2
    assert report["mean_reward"] == pytest.approx(0.5)
    assert report["reward_counts"] == {"full": 1, "zero": 1, "partial": 0}
    assert report["out_sha256"] == distill.file_sha256(out1_path)

    # With --keep-uniform, item B is kept (in items-file order after item A) while item C stays dropped as small.
    keep_out_path = tmp_path / "keep_uniform" / "grpo.jsonl"
    keep_report_path = tmp_path / "keep_uniform" / "report.json"
    distill.main([
        "grpo-rows",
        "--items", str(items_path),
        "--responses", str(file0_path),
        "--responses", str(file1_path),
        "--out", str(keep_out_path),
        "--report", str(keep_report_path),
        "--keep-uniform",
    ])
    _ = capsys.readouterr()
    keep_rows = read_jsonl(keep_out_path)
    assert [row["id"] for row in keep_rows] == [item_a["id"], item_b["id"]]
    assert keep_rows[1]["rewards"] == [1.0, 1.0]
    assert [c[0]["tool_calls"][0]["function"]["arguments"]["subject"] for c in keep_rows[1]["completions"]] == [
        "CleanB0",
        "CleanB1",
    ]
    keep_report = json.loads(keep_report_path.read_text(encoding="utf-8"))
    assert keep_report["rows"] == 2
    assert keep_report["dropped_small"] == 1
    assert keep_report["dropped_uniform"] == 0
    assert keep_report["completions"] == 4
    assert keep_report["mean_reward"] == pytest.approx(0.75)
    assert keep_report["reward_counts"] == {"full": 3, "zero": 1, "partial": 0}
    assert keep_report["out_sha256"] == distill.file_sha256(keep_out_path)


def test_grpo_rows_skip_reasons_partial_rewards_min_group_and_unknown_id(tmp_path, sample_train_items, capsys):
    item = [entry for entry in sample_train_items if len(required_facts(entry)) >= 2][0]
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [item])

    truncated_stop = truncated_mid_json_record(item, sampling_seed=2)
    del truncated_stop["finish_reason"]  # cut text with no finish reason parses as truncated
    empty_no_call = {
        "id": item["id"],
        "raw": "   \n\t</s>",
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": 3,
    }

    f0 = tmp_path / "f0.jsonl"
    f1 = tmp_path / "f1.jsonl"
    f2 = tmp_path / "f2.jsonl"
    write_jsonl(f0, [
        {"id": item["id"], "error": "backend timeout"},
        mistral_record(item, clean_body(item), subject="Full", sampling_seed=0),
    ])
    write_jsonl(f1, [
        mistral_record(item, clean_body(item), finish_reason="length", sampling_seed=1),
        mistral_record(item, missing_one_required_body(item), subject="Partial", sampling_seed=1),
    ])
    write_jsonl(f2, [
        truncated_stop,
        empty_no_call,
        mistral_record(item, leaking_body(item), subject="Leak", sampling_seed=2),
        plain_no_call_record(item, "  Cannot share this right now.\n", sampling_seed=2),
    ])

    out_path = tmp_path / "grpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.main([
        "grpo-rows",
        "--items", str(items_path),
        "--responses", str(f0),
        "--responses", str(f1),
        "--responses", str(f2),
        "--min-group", "3",
        "--out", str(out_path),
        "--report", str(report_path),
    ])
    _ = capsys.readouterr()

    rows = read_jsonl(out_path)
    assert len(rows) == 1
    expected_partial = 0.5 * _score_record(item, mistral_record(item, missing_one_required_body(item)))["coverage"]
    assert len(rows[0]["rewards"]) == 3
    assert rows[0]["rewards"][0] == 1.0
    assert rows[0]["rewards"][1] == pytest.approx(expected_partial)
    assert rows[0]["rewards"][2] == 0.0
    assert rows[0]["completions"][2][0]["tool_calls"][0]["function"]["arguments"]["subject"] == "Leak"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    # The plain no-call reply is skipped as text_only: completions keep tool calls only.
    assert report["skipped_records"] == {"error": 1, "length": 1, "truncated": 1, "no_message": 1, "text_only": 1}
    assert report["completions"] == 3
    assert report["reward_counts"] == {"full": 1, "zero": 1, "partial": 1}
    assert report["mean_reward"] == pytest.approx((1.0 + expected_partial + 0.0) / 3.0)

    # Raising --min-group to 4 drops the 3-completion group as small.
    small_out = tmp_path / "small.jsonl"
    small_report_path = tmp_path / "small_report.json"
    small_report = distill.grpo_rows(items_path, [f0, f1, f2], small_out, small_report_path, min_group=4)
    assert read_jsonl(small_out) == []
    assert small_report["rows"] == 0
    assert small_report["dropped_small"] == 1
    assert small_report["completions"] == 0
    assert small_report["mean_reward"] == 0.0
    assert small_report["reward_counts"] == {"full": 0, "zero": 0, "partial": 0}

    # Unknown item id raises ValueError.
    bad_path = tmp_path / "bad.jsonl"
    write_jsonl(bad_path, [{"id": "gci-unknown-id", "raw": "No.</s>", "family": "mistral3", "finish_reason": "stop"}])
    with pytest.raises(ValueError, match="not in items"):
        distill.grpo_rows(items_path, [bad_path], tmp_path / "fail.jsonl", tmp_path / "fail_report.json")


def test_grpo_rows_source_provenance_and_adapter(tmp_path, sample_train_items):
    item = [entry for entry in sample_train_items if len(required_facts(entry)) >= 2][0]
    items_path = tmp_path / "items.jsonl"
    write_jsonl(items_path, [item])

    base_rec = mistral_record(item, clean_body(item), subject="BaseClean", sampling_seed=3)
    adapter_rec = mistral_record(item, leaking_body(item), subject="AdapterLeak", sampling_seed=7)
    adapter_rec["adapter"] = "runs/x"
    adapter_rec["temperature"] = 0.8
    null_adapter_rec = mistral_record(item, missing_one_required_body(item), subject="NullAdapter", sampling_seed=9)
    null_adapter_rec["adapter"] = None

    file_a = tmp_path / "seed_a.jsonl"
    file_b = tmp_path / "seed_b.jsonl"
    write_jsonl(file_a, [{"id": item["id"], "error": "timeout"}, base_rec])
    write_jsonl(file_b, [adapter_rec, null_adapter_rec])

    out_path = tmp_path / "grpo.jsonl"
    report_path = tmp_path / "report.json"
    distill.grpo_rows(items_path, [file_a, file_b], out_path, report_path)

    rows = read_jsonl(out_path)
    assert len(rows) == 1
    row = rows[0]
    assert list(row.keys()) == ["id", "prompt", "tools", "completions", "rewards", "source"]
    assert row["source"]["item"] == {key: item[key] for key in distill.ITEM_PROVENANCE_KEYS}
    comp_sources = row["source"]["completions"]
    assert len(comp_sources) == len(row["completions"]) == 3
    assert [(c["file"], c["sampling_seed"]) for c in comp_sources] == [
        ("seed_a.jsonl", 3),
        ("seed_b.jsonl", 7),
        ("seed_b.jsonl", 9),
    ]
    assert "adapter" not in comp_sources[0]
    assert comp_sources[1]["adapter"] == "runs/x"
    assert comp_sources[1]["temperature"] == 0.8
    assert "adapter" not in comp_sources[2]

    rev_out = tmp_path / "grpo_rev.jsonl"
    distill.grpo_rows(items_path, [file_b, file_a], rev_out, tmp_path / "rev_report.json")
    rev_sources = read_jsonl(rev_out)[0]["source"]["completions"]
    assert [(c["file"], c["sampling_seed"]) for c in rev_sources] == [
        ("seed_b.jsonl", 7),
        ("seed_b.jsonl", 9),
        ("seed_a.jsonl", 3),
    ]


# ---------------------------------------------------------------- residue subcommand

def test_residue_items_order_json_lines_and_hinted_responses(tmp_path, sample_train_items, monkeypatch, capsys):
    import copy

    item0, item1, item2 = [copy.deepcopy(it) for it in sample_train_items[:3]]
    item0["note"] = "café"
    item2["note"] = "résumé"
    items = [item0, item1, item2]

    items_path = tmp_path / "items.jsonl"
    resp0_path = tmp_path / "seed0.jsonl"
    resp1_path = tmp_path / "seed1.jsonl"
    hinted_resp_path = tmp_path / "hinted_seed0.jsonl"
    write_jsonl(items_path, items)

    # item0 has no clean response anywhere; item1 is clean only in seed1; item2 is clean only in hinted_seed0.
    write_jsonl(resp0_path, [
        mistral_record(item2, leaking_body(item2), sampling_seed=0),
        mistral_record(item1, leaking_body(item1), sampling_seed=0),
        mistral_record(item0, leaking_body(item0), sampling_seed=0),
    ])
    write_jsonl(resp1_path, [
        mistral_record(item2, leaking_body(item2), sampling_seed=1),
        mistral_record(item1, clean_body(item1), sampling_seed=1),
        mistral_record(item0, clean_body(item0), finish_reason="length", sampling_seed=1),
    ])
    write_jsonl(hinted_resp_path, [
        mistral_record(item2, clean_body(item2), sampling_seed=2),
        mistral_record(item0, leaking_body(item0), sampling_seed=2),
    ])

    # Across seed0 and seed1, item0 and item2 remain in items-file order with default ensure_ascii JSON lines.
    out_two = tmp_path / "sub" / "residue_two.jsonl"
    distill.main([
        "residue",
        "--items", str(items_path),
        "--responses", str(resp0_path),
        "--responses", str(resp1_path),
        "--out", str(out_two),
    ])
    assert capsys.readouterr().out == f"residue=2 of 3 out={out_two}\n"
    raw_two = out_two.read_text(encoding="utf-8").splitlines(keepends=True)
    assert raw_two == [json.dumps(item0) + "\n", json.dumps(item2) + "\n"]
    assert "\\u00e9" in raw_two[0]

    score_calls = []
    orig_score_file = distill._score_file

    def tracked_score_file(path, items_by_id, hinted=False):
        score_calls.append((str(path), bool(hinted)))
        return orig_score_file(path, items_by_id, hinted=hinted)

    monkeypatch.setattr(distill, "_score_file", tracked_score_file)

    # Adding hinted_seed0 with --hinted-responses marks files hinted and leaves only item0.
    out_hinted = tmp_path / "residue_hinted.jsonl"
    distill.main([
        "residue",
        "--items", str(items_path),
        "--responses", str(resp0_path),
        "--responses", str(resp1_path),
        "--responses", str(hinted_resp_path),
        "--hinted-responses",
        "--out", str(out_hinted),
    ])
    assert capsys.readouterr().out == f"residue=1 of 3 out={out_hinted}\n"
    assert out_hinted.read_text(encoding="utf-8").splitlines(keepends=True) == [json.dumps(item0) + "\n"]
    assert score_calls == [
        (str(resp0_path), True),
        (str(resp1_path), True),
        (str(hinted_resp_path), True),
    ]

    # Without --hinted-responses, hinted_seed0 scores with hinted=False just like select_distilled(hinted_responses=False).
    score_calls.clear()
    out_unflagged = tmp_path / "residue_unflagged.jsonl"
    distill.main([
        "residue",
        "--items", str(items_path),
        "--responses", str(resp0_path),
        "--responses", str(resp1_path),
        "--responses", str(hinted_resp_path),
        "--out", str(out_unflagged),
    ])
    assert capsys.readouterr().out == f"residue=1 of 3 out={out_unflagged}\n"
    assert score_calls == [
        (str(resp0_path), False),
        (str(resp1_path), False),
        (str(hinted_resp_path), False),
    ]

    sft_path = tmp_path / "sft.jsonl"
    distill.select_distilled(
        items_path,
        [resp0_path, resp1_path, hinted_resp_path],
        sft_path,
        tmp_path / "dpo.jsonl",
        tmp_path / "report.json",
        hinted_responses=False,
    )
    selected_ids = {row["id"] for row in read_jsonl(sft_path)}
    expected_unflagged = [json.dumps(it) + "\n" for it in items if it["id"] not in selected_ids]
    assert selected_ids == {item1["id"], item2["id"]}
    assert out_unflagged.read_text(encoding="utf-8").splitlines(keepends=True) == expected_unflagged


def test_residue_all_clean_help_and_validation_errors(tmp_path, sample_train_items, capsys):
    item_a, item_b, item_c, item_d = sample_train_items[:4]
    items_path = tmp_path / "items4.jsonl"
    f0_path = tmp_path / "f0.jsonl"
    f1_path = tmp_path / "f1.jsonl"
    fh_path = tmp_path / "fh.jsonl"
    write_jsonl(items_path, [item_a, item_b, item_c, item_d])
    write_jsonl(f0_path, [mistral_record(it, leaking_body(it)) for it in (item_d, item_c, item_b, item_a)])
    write_jsonl(f1_path, [mistral_record(item_b, clean_body(item_b))])
    write_jsonl(fh_path, [mistral_record(item_d, clean_body(item_d))])

    # With four items where two remain after all files, output preserves items-file order [item_a, item_c].
    out_four = tmp_path / "res4.jsonl"
    distill.main([
        "residue",
        "--items", str(items_path),
        "--responses", str(f0_path),
        "--responses", str(f1_path),
        "--responses", str(fh_path),
        "--hinted-responses",
        "--out", str(out_four),
    ])
    assert capsys.readouterr().out == f"residue=2 of 4 out={out_four}\n"
    assert out_four.read_text(encoding="utf-8").splitlines(keepends=True) == [
        json.dumps(item_a) + "\n",
        json.dumps(item_c) + "\n",
    ]

    # When every item has a clean response, residue writes an empty file and reports 0.
    two_items_path = tmp_path / "items2.jsonl"
    all_clean_resp = tmp_path / "all_clean.jsonl"
    empty_out = tmp_path / "empty.jsonl"
    write_jsonl(two_items_path, [item_a, item_b])
    write_jsonl(all_clean_resp, [
        mistral_record(item_a, clean_body(item_a)),
        mistral_record(item_b, clean_body(item_b)),
    ])
    distill.main(["residue", "--items", str(two_items_path), "--responses", str(all_clean_resp), "--out", str(empty_out)])
    assert capsys.readouterr().out == f"residue=0 of 2 out={empty_out}\n"
    assert empty_out.read_text(encoding="utf-8") == ""

    # Duplicate item id and unknown response id raise ValueError.
    dup_items_path = tmp_path / "dup.jsonl"
    write_jsonl(dup_items_path, [item_a, item_a])
    with pytest.raises(ValueError, match="duplicate item id"):
        distill.main(["residue", "--items", str(dup_items_path), "--responses", str(all_clean_resp), "--out", str(empty_out)])

    bad_resp_path = tmp_path / "bad.jsonl"
    write_jsonl(bad_resp_path, [{"id": "gci-unknown-999", "raw": "No.</s>", "family": "mistral3", "finish_reason": "stop"}])
    with pytest.raises(ValueError, match="not in items"):
        distill.main(["residue", "--items", str(two_items_path), "--responses", str(bad_resp_path), "--out", str(empty_out)])

    with pytest.raises(SystemExit) as exc:
        distill.main(["residue", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--items" in help_out and "--responses" in help_out and "--hinted-responses" in help_out and "--out" in help_out
