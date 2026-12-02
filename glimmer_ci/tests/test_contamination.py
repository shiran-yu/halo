"""Train/eval overlap check (spec section 10)."""

import copy

from glimmer_ci import contamination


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
