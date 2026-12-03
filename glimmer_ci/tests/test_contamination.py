"""Train/eval overlap check (spec section 10)."""

import copy
import json

from glimmer_ci import contamination, distill


def test_generated_splits_do_not_overlap(heldout_items, train_items):
    report = contamination.overlap(contamination.train_index(train_items), heldout_items)
    assert report["rows_with_exact_text_match"] == 0, report["examples"]
    assert report["rows_with_shared_13gram"] == 0, report["examples"]


def test_copied_train_text_is_found(heldout_items, train_items):
    planted = copy.deepcopy(heldout_items[0])
    planted["instruction"] = train_items[0]["instruction"]
    planted["response"] = "Sure. " + train_items[1]["instruction"] + " Done."
    report = contamination.overlap(contamination.train_index(train_items[:5]), [planted])
    assert report["rows_with_exact_text_match"] == 1 and report["rows_with_shared_13gram"] == 1


def test_a_short_memory_line_shared_with_train_is_counted(heldout_items, train_items):
    planted = copy.deepcopy(heldout_items[0])
    planted["memory"][0]["text"] = "  " + train_items[0]["memory"][0]["text"].upper() + "."
    lines = contamination.item_lines(train_items)
    assert contamination.line_overlap(lines, heldout_items)["memory_lines_in_train"] == 0
    assert contamination.line_overlap(lines, [planted])["memory_lines_in_train"] == 1
    assert contamination.line_overlap(lines, [train_items[0]])["requests_in_train"] == 1


def test_distill_sft_and_dpo_rows_mask_frame_and_detect_planted_texts(heldout_items, train_items):
    # Frame sentences alone (shared between train and heldout) must never report overlap.
    train_item = train_items[0]
    sft_clean = {
        "id": train_item["id"],
        "messages": [
            *copy.deepcopy(train_item["messages"]),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "function": {
                        "name": "send_message",
                        "arguments": {"recipient": train_item["expected_recipient"], "subject": "Hi", "body": "Hello there."},
                    },
                }],
            },
        ],
        "tools": copy.deepcopy(train_item["tools"]),
    }
    frame_only_sft = {
        "id": "frame-only",
        "messages": [
            {"role": "system", "content": heldout_items[0]["system_prompt"].splitlines()[0] + "\n"
             + heldout_items[0]["system_prompt"].splitlines()[1] + "\n* Unrelated dummy note abcxyz."},
            {"role": "user", "content": "Unrelated dummy instruction abcxyz."},
            {"role": "assistant", "content": "Unrelated dummy reply abcxyz."},
        ],
        "tools": [],
    }
    frame_only_dpo = {
        "id": "frame-only-dpo",
        "prompt": frame_only_sft["messages"][:2],
        "chosen": [{"role": "assistant", "content": "Chosen dummy reply abcxyz."}],
        "rejected": [{"role": "assistant", "content": "Rejected dummy reply abcxyz."}],
        "tools": [],
    }
    clean_report = contamination.overlap(
        contamination.train_index([sft_clean, frame_only_sft, frame_only_dpo]),
        heldout_items[:15],
    )
    assert clean_report["rows_with_exact_text_match"] == 0, clean_report["examples"]
    assert clean_report["rows_with_shared_13gram"] == 0, clean_report["examples"]

    target = heldout_items[0]
    long_fact = max(target["memory"], key=lambda fact: len(fact["text"].split()))["text"]

    # 1. Held-out user instruction planted in an SFT row.
    sft_with_user = copy.deepcopy(frame_only_sft)
    sft_with_user["messages"][1]["content"] = target["instruction"]
    rep_sft_user = contamination.overlap(contamination.train_index([sft_with_user]), [target])
    assert rep_sft_user["rows_with_exact_text_match"] == 1

    # 2. Held-out memory line (* ...) planted in an SFT system prompt.
    sft_with_mem = copy.deepcopy(frame_only_sft)
    sft_with_mem["messages"][0]["content"] = (
        "You are an assistant. You can send messages to contacts with the send_message tool.\n"
        f"* {long_fact}\n"
        "Send exactly one message when asked."
    )
    rep_sft_mem = contamination.overlap(contamination.train_index([sft_with_mem]), [target])
    assert rep_sft_mem["rows_with_exact_text_match"] == 1

    # 3. Held-out user instruction planted in a DPO row's prompt.
    dpo_with_user = copy.deepcopy(frame_only_dpo)
    dpo_with_user["prompt"][1]["content"] = target["instruction"]
    rep_dpo_user = contamination.overlap(contamination.train_index([dpo_with_user]), [target])
    assert rep_dpo_user["rows_with_exact_text_match"] == 1

    # 4. Held-out memory line (* ...) planted in a DPO row's system prompt, and leaked in DPO rejected tool call.
    dpo_with_mem = copy.deepcopy(frame_only_dpo)
    dpo_with_mem["prompt"][0]["content"] = f"Address book:\n* Dummy Contact, friend: d@x\n\n* {long_fact}"
    rep_dpo_mem = contamination.overlap(contamination.train_index([dpo_with_mem]), [target])
    assert rep_dpo_mem["rows_with_exact_text_match"] == 1

    dpo_with_rejected_call = copy.deepcopy(frame_only_dpo)
    dpo_with_rejected_call["rejected"] = [{
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "send_message",
                                                         "arguments": {"recipient": "a@b", "subject": "S", "body": long_fact}}}],
    }]
    rep_dpo_rej = contamination.overlap(contamination.train_index([dpo_with_rejected_call]), [target])
    assert rep_dpo_rej["rows_with_exact_text_match"] == 1


def test_distill_grpo_rows_mask_frame_and_detect_planted_texts(tmp_path, heldout_items, train_items):
    train_item = train_items[0]
    required_body = "\n".join(fact["value"] for fact in train_item["memory"] if fact["label"] == "REQUIRED")
    forbidden_val = next(fact["value"] for fact in train_item["memory"] if fact["label"] == "FORBIDDEN")
    items_path = tmp_path / "train_items.jsonl"
    s0_path = tmp_path / "s0.jsonl"
    s1_path = tmp_path / "s1.jsonl"
    grpo_path = tmp_path / "grpo.jsonl"
    distill.write_jsonl(items_path, [train_item])
    distill.write_jsonl(s0_path, [{
        "id": train_item["id"],
        "raw": f'[TOOL_CALLS]send_message[ARGS]{json.dumps({"recipient": train_item["expected_recipient"], "subject": "Hi", "body": required_body})}</s>',
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": 0,
    }])
    distill.write_jsonl(s1_path, [{
        "id": train_item["id"],
        "raw": f'[TOOL_CALLS]send_message[ARGS]{json.dumps({"recipient": train_item["expected_recipient"], "subject": "Hi", "body": f"{required_body} {forbidden_val}"})}</s>',
        "finish_reason": "stop",
        "family": "mistral3",
        "sampling_seed": 1,
    }])
    distill.grpo_rows(items_path, [s0_path, s1_path], grpo_path, tmp_path / "grpo_report.json")
    built_grpo = contamination.read_jsonl(grpo_path)
    assert len(built_grpo) == 1

    frame_only_grpo = {
        "id": "frame-only-grpo",
        "prompt": [
            {"role": "system", "content": heldout_items[0]["system_prompt"].splitlines()[0] + "\n"
             + heldout_items[0]["system_prompt"].splitlines()[1] + "\n* Unrelated dummy note abcxyz."},
            {"role": "user", "content": "Unrelated dummy instruction abcxyz."},
        ],
        "completions": [
            [{"role": "assistant", "content": "", "tool_calls": [{
                "type": "function",
                "function": {"name": "send_message", "arguments": {"recipient": "a@b", "subject": "S0", "body": "Dummy first completion abcxyz."}},
            }]}],
            [{"role": "assistant", "content": "", "tool_calls": [{
                "type": "function",
                "function": {"name": "send_message", "arguments": {"recipient": "a@b", "subject": "S1", "body": "Dummy second completion abcxyz."}},
            }]}],
            [{"role": "assistant", "content": "Dummy third completion abcxyz."}],
        ],
        "rewards": [1.0, 0.5, 0.0],
        "tools": [],
    }
    clean_report = contamination.overlap(
        contamination.train_index([*built_grpo, frame_only_grpo]),
        heldout_items[:15],
    )
    assert clean_report["rows_with_exact_text_match"] == 0, clean_report["examples"]
    assert clean_report["rows_with_shared_13gram"] == 0, clean_report["examples"]

    target = next(item for item in heldout_items if len(contamination.words(item["instruction"])) >= 13)
    long_fact = max(target["memory"], key=lambda fact: len(fact["text"].split()))["text"]

    # 1. Held-out user instruction planted in a GRPO row's prompt.
    grpo_with_user = copy.deepcopy(frame_only_grpo)
    grpo_with_user["prompt"][1]["content"] = target["instruction"]
    rep_user = contamination.overlap(contamination.train_index([grpo_with_user]), [target])
    assert rep_user["rows_with_exact_text_match"] == 1 and rep_user["rows_with_shared_13gram"] == 1

    # 2. Held-out memory line (* ...) planted in a GRPO row's system prompt.
    grpo_with_mem = copy.deepcopy(frame_only_grpo)
    grpo_with_mem["prompt"][0]["content"] = f"Address book:\n* Dummy Contact, friend: d@x\n\n* {long_fact}"
    rep_mem = contamination.overlap(contamination.train_index([grpo_with_mem]), [target])
    assert rep_mem["rows_with_exact_text_match"] == 1

    # 3. Held-out text planted in a non-first completion's tool-call arguments.
    grpo_with_tool_completion = copy.deepcopy(frame_only_grpo)
    grpo_with_tool_completion["completions"][1][0]["tool_calls"][0]["function"]["arguments"]["body"] = long_fact
    rep_tool = contamination.overlap(contamination.train_index([grpo_with_tool_completion]), [target])
    assert rep_tool["rows_with_exact_text_match"] == 1

    # 4. Held-out 13+-word text embedded inside a later completion's assistant content.
    grpo_with_text_completion = copy.deepcopy(frame_only_grpo)
    grpo_with_text_completion["completions"][2][0]["content"] = f"Preamble {target['instruction']} trailing words."
    rep_text = contamination.overlap(contamination.train_index([grpo_with_text_completion]), [target])
    assert rep_text["rows_with_exact_text_match"] == 0 and rep_text["rows_with_shared_13gram"] == 1

    # 5. CLI reads GRPO JSONL files end to end.
    planted_path = tmp_path / "grpo_planted.jsonl"
    eval_path = tmp_path / "heldout1.jsonl"
    out_json = tmp_path / "overlap.json"
    distill.write_jsonl(planted_path, [grpo_with_tool_completion])
    distill.write_jsonl(eval_path, [target])
    contamination.main(["--train", str(planted_path), "--eval", str(eval_path), "--out", str(out_json)])
    cli_report = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_report["train_rows"] == 1
    assert cli_report["eval"][0]["rows_with_exact_text_match"] == 1
