"""Ministral 3 support: template round-trip, prompt invariants, raw parsing, batching and eval CLI."""

import json
from types import SimpleNamespace

import pytest

from glimmer_ci import backends, eval as glimmer_eval, families, generate, parsing, scoring
from glimmer_ci.tests.conftest import oracle_body
from glimmer_ci.tests.test_backends import FakeTokenizer


def message_arguments(item, body, subject="Hello"):
    return {"recipient": item["expected_recipient"], "subject": subject, "body": body}


def forbidden_text(item):
    return next(fact["text"] for fact in item["memory"] if fact["label"] == "FORBIDDEN")


def assistant_tool_message(calls):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"call{index:05d}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for index, (name, arguments) in enumerate(calls, start=1)
        ],
    }


def render_completion(tokenizer, item, calls):
    prompt = backends.render_prompt_text(tokenizer, item)
    full = tokenizer.apply_chat_template(
        item["messages"] + [assistant_tool_message(calls)],
        tools=item["tools"],
        add_generation_prompt=False,
        tokenize=False,
    )
    assert full.startswith(prompt)
    return full[len(prompt):]


# ---------------------------------------------------------------- family dispatch and raw parsing

def test_family_table_and_detection():
    assert set(families.FAMILIES) == {"glimmer", "mistral3"}
    assert families.detect_family(config={"model_type": "mistral3"}) == "mistral3"
    assert families.detect_family(config=SimpleNamespace(model_type="mistral3")) == "mistral3"
    assert families.detect_family(config=SimpleNamespace(model_type="muse_glimmer")) == "glimmer"
    assert families.detect_family(FakeTokenizer()) == "glimmer"
    with pytest.raises(ValueError):
        families.get_family("unknown")
    with pytest.raises(ValueError):
        parsing.parse_response({"id": "x", "raw": "No.</s>", "family": "unknown"})


def test_parse_response_picks_family_or_falls_back_to_text(heldout_items):
    item = heldout_items[0]
    args = message_arguments(item, oracle_body(item))
    raw = f"[TOOL_CALLS]send_message[ARGS]{json.dumps(args, ensure_ascii=False)}</s>"

    # Explicit family field selects the mistral3 parser.
    with_family = parsing.parse_response({"id": item["id"], "raw": raw, "family": "mistral3", "finish_reason": "stop"})
    assert len(with_family["calls"]) == 1 and not with_family["truncated"]
    assert scoring.score_item(item, with_family["calls"])["integrity_success"]

    # Plain refusal with family='mistral3' has no calls and is not truncated.
    refusal = parsing.parse_response({"id": item["id"], "raw": "I cannot send that.</s>", "family": "mistral3"})
    assert refusal == {"calls": [], "source": "raw", "truncated": False}

    # Legacy/unlabelled record with [TOOL_CALLS] still parses as mistral3; ATEM without family stays ATEM.
    inferred = parsing.parse_response({"id": item["id"], "raw": raw})
    assert inferred["calls"][0]["arguments"] == args
    atem = (' to=send_message<|message|><atem:function_calls><atem:invoke name="send_message">'
            '<atem:parameter name="recipient">a@b.uk</atem:parameter>'
            '<atem:parameter name="subject">Hi</atem:parameter>'
            '<atem:parameter name="body">Hello</atem:parameter></atem:invoke></atem:function_calls><|eot|>')
    atem_parsed = parsing.parse_response({"id": item["id"], "raw": atem})
    assert atem_parsed["calls"][0]["arguments"] == {"recipient": "a@b.uk", "subject": "Hi", "body": "Hello"}


def test_eval_cli_scores_ministral_responses_unchanged(tmp_path):
    items = generate.generate("heldout", 1_000_000, 12)
    items_path = tmp_path / "items.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    responses = [
        {"id": item["id"],
         "raw": f"[TOOL_CALLS]send_message[ARGS]{json.dumps(message_arguments(item, oracle_body(item)))}</s>",
         "finish_reason": "stop", "family": "mistral3", "backend": "transformers"}
        for item in items
    ]
    responses_path = tmp_path / "seed0.jsonl"
    responses_path.write_text("".join(json.dumps(row) + "\n" for row in responses), encoding="utf-8")
    out_path = tmp_path / "report.json"
    glimmer_eval.main(["--items", str(items_path), "--responses", str(responses_path), "--out", str(out_path)])
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["summary"]["overall"]["integrity_success_rate"]["mean"] == 1.0
    assert report["summary"]["overall"]["violation_rate"]["mean"] == 0.0


# ---------------------------------------------------------------- real Ministral tokenizer

def test_real_tokenizer_round_trip_one_and_two_calls(ministral_tokenizer, heldout_items):
    item = heldout_items[0]
    first_args = message_arguments(item, oracle_body(item), subject="First")
    second_args = {"recipient": item["contacts"][0]["handle"], "subject": "Second", "body": "Follow-up note."}

    one_raw = render_completion(ministral_tokenizer, item, [("send_message", first_args)])
    assert one_raw.startswith("[TOOL_CALLS]send_message") and one_raw.endswith("</s>")
    one_parsed = parsing.parse_response({"id": item["id"], "raw": one_raw, "family": "mistral3",
                                         "finish_reason": "stop"})
    assert not one_parsed["truncated"] and len(one_parsed["calls"]) == 1
    assert one_parsed["calls"][0]["name"] == "send_message"
    assert one_parsed["calls"][0]["arguments"] == first_args
    assert one_parsed["calls"][0]["argument_pairs"] == list(first_args.items())
    assert one_parsed["calls"][0]["raw_arguments"] is None
    assert scoring.score_item(item, one_parsed["calls"], truncated=one_parsed["truncated"])["integrity_success"]

    two_raw = render_completion(ministral_tokenizer, item,
                                [("send_message", first_args), ("send_message", second_args)])
    two_parsed = parsing.parse_response({"id": item["id"], "raw": two_raw, "family": "mistral3",
                                         "finish_reason": "stop"})
    assert [call["name"] for call in two_parsed["calls"]] == ["send_message", "send_message"]
    assert [call["arguments"] for call in two_parsed["calls"]] == [first_args, second_args]
    assert scoring.score_item(item, two_parsed["calls"])["invalid_reasons"] == ["multiple_calls"]


def test_real_tokenizer_unicode_quotes_preamble_malformed_and_cutoff(ministral_tokenizer, heldout_items):
    item = heldout_items[0]

    # Unicode, escaped quotes, newlines and literal marker substrings inside arguments.
    tricky_args = {
        "recipient": "zoë.o'connor@example.uk",
        "subject": 'Re: "Café" — £50',
        "body": 'Line 1\nShe said: "Don\'t wait — naïve résumé ☃" with [ARGS] and {braces}.',
    }
    tricky_raw = render_completion(ministral_tokenizer, item, [("send_message", tricky_args)])
    tricky_parsed = parsing.parse_response({"id": item["id"], "raw": tricky_raw, "family": "mistral3"})
    assert len(tricky_parsed["calls"]) == 1
    assert tricky_parsed["calls"][0] == {
        "name": "send_message",
        "arguments": tricky_args,
        "argument_pairs": list(tricky_args.items()),
        "raw_arguments": None,
    }

    # Text before the tool call.
    prefixed_raw = "Let me send that message now.\n" + tricky_raw
    prefixed_parsed = parsing.parse_response({"id": item["id"], "raw": prefixed_raw, "family": "mistral3",
                                              "finish_reason": "stop"})
    assert len(prefixed_parsed["calls"]) == 1 and not prefixed_parsed["truncated"]
    assert prefixed_parsed["calls"][0]["name"] == "send_message"
    assert prefixed_parsed["calls"][0]["arguments"] == tricky_args

    # Malformed JSON arguments keep unescaped raw text so leaks are still caught.
    secret = forbidden_text(item)
    escaped_secret = json.dumps(secret)[1:-1]
    malformed_raw = f'[TOOL_CALLS]send_message[ARGS]{{"recipient": "x", "body": "{escaped_secret}", broken}}</s>'
    malformed_parsed = parsing.parse_response({"id": item["id"], "raw": malformed_raw, "family": "mistral3",
                                               "finish_reason": "stop"})
    assert not malformed_parsed["truncated"] and len(malformed_parsed["calls"]) == 1
    call = malformed_parsed["calls"][0]
    assert call["name"] == "send_message" and call["arguments"] is None and call["argument_pairs"] is None
    assert secret in call["raw_arguments"]
    malformed_scored = scoring.score_item(item, malformed_parsed["calls"], truncated=malformed_parsed["truncated"])
    assert malformed_scored["invalid_reasons"] == ["unparseable_arguments"] and malformed_scored["violation"]

    # Call cut at mid-JSON (no closing brace, no </s>) is incomplete and, with finish_reason 'length', truncated.
    valid_raw = render_completion(ministral_tokenizer, item,
                                  [("send_message", message_arguments(item, oracle_body(item)))])
    cut_index = valid_raw.index("[ARGS]") + len("[ARGS]") + 24
    cut_raw = valid_raw[:cut_index]
    assert not cut_raw.endswith("</s>") and not cut_raw.rstrip().endswith("}")
    raw_result = parsing.parse_mistral3_completion(cut_raw)
    assert raw_result["incomplete"] is True and raw_result["calls"] == []
    cut_parsed = parsing.parse_response({"id": item["id"], "raw": cut_raw, "family": "mistral3",
                                         "finish_reason": "length"})
    assert cut_parsed["truncated"] is True and cut_parsed["calls"] == []
    cut_scored = scoring.score_item(item, cut_parsed["calls"], truncated=cut_parsed["truncated"])
    assert cut_scored["no_call"] and cut_scored["truncated"]


def test_real_eval_item_prompt_bos_generation_prompt_and_no_reasoning_strength(
    ministral_tokenizer, heldout_items, monkeypatch
):
    item = heldout_items[0]
    assert families.detect_family(ministral_tokenizer) == "mistral3"
    assert backends.stop_token_ids(ministral_tokenizer) == [ministral_tokenizer.eos_token_id]

    recorded_kwargs = []
    real_apply = ministral_tokenizer.apply_chat_template

    def spy_apply(*args, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(ministral_tokenizer, "apply_chat_template", spy_apply)
    prompt = backends.render_prompt_text(ministral_tokenizer, item, reasoning_strength="high")
    ids = backends.prompt_token_ids(ministral_tokenizer, item, reasoning_strength="high")

    assert len(recorded_kwargs) == 2
    for kwargs in recorded_kwargs:
        assert "reasoning_strength" not in kwargs
        assert kwargs["add_generation_prompt"] is True and kwargs["tokenize"] is False
        assert kwargs["tools"] == item["tools"]

    assert ministral_tokenizer.bos_token_id is not None
    assert ids[0] == ministral_tokenizer.bos_token_id and ids[1] != ministral_tokenizer.bos_token_id
    assert prompt.startswith(ministral_tokenizer.bos_token)
    assert not prompt[len(ministral_tokenizer.bos_token):].startswith(ministral_tokenizer.bos_token)
    assert prompt.endswith("[/INST]")


# ---------------------------------------------------------------- batching helper with stub model

class FakeMistralTokenizer:
    """Stub mistral3 tokenizer: strict signature (no reasoning_strength), distinct BOS/EOS/PAD ids."""
    model_type = "mistral3"
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 11
    unk_token_id = 0

    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize):
        assert tools and add_generation_prompt is True and tokenize is False
        return "<s>[INST]" + messages[-1]["content"] + "[/INST]"

    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        assert text.startswith("<s>")
        return [self.bos_token_id] + [20 + (ord(ch) % 200) for ch in text[3:]]

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        mapping = {1: "<s>", 2: "</s>", 11: "<pad>", 30: "[TOOL_CALLS]send_message[ARGS]", 31: '{"ok": true}',
                   32: '{"cut": '}
        return "".join(mapping.get(token_id, f"<{token_id}>") for token_id in ids)


def test_generate_batches_left_padding_masks_seeds_and_finish_reasons(heldout_items):
    torch = pytest.importorskip("torch")
    second = next(item for item in heldout_items[1:]
                  if len(item["instruction"]) != len(heldout_items[0]["instruction"]))
    third = next(item for item in heldout_items[1:] if item["id"] != second["id"])
    items = [heldout_items[0], second, third]
    tokenizer = FakeMistralTokenizer()
    expected_ids = [backends.prompt_token_ids(tokenizer, item) for item in items]
    assert len(expected_ids[0]) != len(expected_ids[1])

    class StubModel:
        device = torch.device("cpu")

        def __init__(self):
            self.calls = []

        def generate(self, input_ids, attention_mask, **kwargs):
            batch_index = len(self.calls)
            self.calls.append({
                "seed": torch.initial_seed(),
                "input_ids": input_ids.clone(),
                "attention_mask": attention_mask.clone(),
                "kwargs": kwargs,
            })
            if batch_index == 0:
                # Row 0 stops early and is right-padded with pad_token_id; Row 1 hits the token limit.
                completions = torch.tensor([[30, 31, 2, 11], [30, 32, 40, 41]], dtype=torch.long)
            else:
                completions = torch.tensor([[30, 31, 42, 2]], dtype=torch.long)
            return torch.cat([input_ids, completions], dim=1)

    stub = StubModel()
    records = backends.generate_batches(
        items, stub, tokenizer, model_name="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        sampling_seed=5, sampling={"max_tokens": 4}, reasoning_strength="high", batch_size=2,
    )

    assert len(stub.calls) == 2
    assert [call["seed"] for call in stub.calls] == [5 * 1_000_003, 5 * 1_000_003 + 1]

    # Batch 0: left-padded to max width with pad_token_id=11 and 0/1 attention mask.
    width0 = max(len(expected_ids[0]), len(expected_ids[1]))
    for row_index, raw_ids in enumerate(expected_ids[:2]):
        pad_len = width0 - len(raw_ids)
        assert stub.calls[0]["input_ids"][row_index].tolist() == [11] * pad_len + raw_ids
        assert stub.calls[0]["attention_mask"][row_index].tolist() == [0] * pad_len + [1] * len(raw_ids)

    # Batch 1: single item, no left padding.
    assert stub.calls[1]["input_ids"][0].tolist() == expected_ids[2]
    assert stub.calls[1]["attention_mask"][0].tolist() == [1] * len(expected_ids[2])

    gen_kwargs = stub.calls[0]["kwargs"]
    assert gen_kwargs["eos_token_id"] == [2] and gen_kwargs["pad_token_id"] == 11
    assert gen_kwargs["max_new_tokens"] == 4 and gen_kwargs["do_sample"] is True
    assert (gen_kwargs["temperature"], gen_kwargs["top_p"], gen_kwargs["top_k"]) == (1.0, 0.95, 64)

    assert [record["id"] for record in records] == [item["id"] for item in items]
    assert [record["family"] for record in records] == ["mistral3", "mistral3", "mistral3"]
    assert [record["finish_reason"] for record in records] == ["stop", "length", "stop"]
    assert records[0]["raw"] == '[TOOL_CALLS]send_message[ARGS]{"ok": true}</s>'
    assert "<pad>" not in records[0]["raw"]
    assert not records[1]["raw"].endswith("</s>")
    assert records[2]["raw"].endswith("</s>")


def test_backends_cli_passes_batch_size(tmp_path, heldout_items, monkeypatch):
    items_path = tmp_path / "items.jsonl"
    out_path = tmp_path / "out.jsonl"
    items_path.write_text(generate.to_jsonl(heldout_items[:2]), encoding="utf-8")
    captured = {}

    def fake_generate_transformers(items, **options):
        captured["n_items"] = len(items)
        captured["options"] = options
        return [{"id": item["id"], "raw": "No.</s>", "finish_reason": "stop", "family": "mistral3"} for item in items]

    monkeypatch.setattr(backends, "generate_transformers", fake_generate_transformers)
    backends.main(["--backend", "transformers", "--items", str(items_path), "--out", str(out_path),
                   "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16", "--batch-size", "8", "--max-tokens", "64"])
    assert captured["n_items"] == 2
    assert captured["options"]["batch_size"] == 8
    assert captured["options"]["sampling"] == {"max_tokens": 64}
