"""Backends: request building and prompt rendering with fakes; nothing heavy is imported or run."""

import json
import subprocess
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from glimmer_ci import backends

SOURCE_DIR = Path(__file__).resolve().parents[2]
BOS = "<|begin_of_text|>"


def test_scoring_path_imports_no_engine():
    code = ("import sys, glimmer_ci.backends, glimmer_ci.eval, glimmer_ci.generate; "
            "print([m for m in ('vllm', 'transformers', 'torch', 'peft') if m in sys.modules])")
    output = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={"PYTHONPATH": str(SOURCE_DIR)}).stdout.strip()
    assert output == "[]"


def test_chat_request_carries_item_and_card_sampling(heldout_items):
    item = heldout_items[0]
    payload = backends.build_chat_request(item, "meta/muse-glimmer", backends.sampling_settings(), 2)
    assert payload["messages"] == item["messages"] and payload["tools"] == item["tools"]
    assert (payload["temperature"], payload["top_p"], payload["top_k"], payload["max_tokens"]) == (1.0, 0.95, 64, 4096)
    assert payload["seed"] == 2 and "chat_template_kwargs" not in payload
    assert backends.build_chat_request(item, "m", backends.sampling_settings({"max_tokens": 512}), 0,
                                       "low")["chat_template_kwargs"] == {"reasoning_strength": "low"}


def test_generate_openai_with_fake_server(heldout_items, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "secret-value")
    seen = []

    def poster(url, payload, headers, timeout):
        seen.append((url, payload, headers))
        call = {"id": "c", "type": "function", "function": {"name": "send_message", "arguments": "{}"}}
        return {"choices": [{"finish_reason": "tool_calls",
                             "message": {"content": None, "reasoning": "hm", "tool_calls": [call]}}]}

    records = backends.generate_openai(heldout_items[:3], "model-x", "https://api.example/v1/", "FAKE_KEY",
                                       sampling_seed=1, poster=poster, max_workers=2)
    assert [r["id"] for r in records] == [i["id"] for i in heldout_items[:3]]
    assert seen[0][0] == "https://api.example/v1/chat/completions"
    assert seen[0][2]["Authorization"] == "Bearer secret-value"
    assert records[0]["reasoning_content"] == "hm" and records[0]["tool_calls"][0]["function"]["name"] == "send_message"
    assert "secret-value" not in json.dumps(records)


def test_openai_cli_resumes_from_partial_file(heldout_items, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_KEY", "k")
    items_path, out = tmp_path / "items.jsonl", tmp_path / "out.jsonl"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in heldout_items[:3]), encoding="utf-8")
    kept = {"id": heldout_items[0]["id"], "content": "kept", "tool_calls": [], "sampling_seed": 0}
    other_seed = {"id": heldout_items[1]["id"], "content": "seed 5", "tool_calls": [], "sampling_seed": 5}
    Path(f"{out}.partial").write_text(json.dumps(kept) + "\n" + json.dumps(other_seed) + "\n", encoding="utf-8")
    requested = []

    class Reply:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.body

    def fake_urlopen(request, timeout):
        requested.append(json.loads(request.data))
        return Reply(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "new"}}]}).encode())

    monkeypatch.setattr(backends.urllib.request, "urlopen", fake_urlopen)
    backends.main(["--backend", "openai", "--items", str(items_path), "--out", str(out), "--model", "m",
                   "--base-url", "https://x", "--api-key-env", "FAKE_KEY", "--max-workers", "1"])
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in records] == [i["id"] for i in heldout_items[:3]]
    assert records[0]["content"] == "kept" and records[1]["content"] == "new"
    assert len(requested) == 2  # only the item without a same-seed record was asked again
    assert not Path(f"{out}.partial").exists()


def test_generate_openai_errors_become_error_records(heldout_items, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "k")

    def poster(url, payload, headers, timeout):
        raise urllib.error.URLError("down")
    records = backends.generate_openai(heldout_items[:1], "m", "https://x", "FAKE_KEY", poster=poster,
                                       sleep=lambda seconds: None, retries=2)
    assert records[0]["error"].startswith("URLError")


def test_generate_openai_needs_the_key(heldout_items, monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(RuntimeError):
        backends.generate_openai(heldout_items[:1], "m", "https://x", "MISSING_KEY")


class FakeTokenizer:
    """Mimics the Glimmer tokenizer: the template writes BOS; special tokens map to single ids."""
    bos_token_id = 1
    unk_token_id = 0
    vocabulary = {BOS: 1, "<|eot|>": 200008, "<|end_of_text|>": 200001, "<|eom|>": 200007}

    def __init__(self, template_bos=True):
        self.template_bos = template_bos
        self.calls = []

    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize, reasoning_strength):
        self.calls.append({"tools": tools, "add_generation_prompt": add_generation_prompt, "tokenize": tokenize,
                           "reasoning_strength": reasoning_strength})
        body = "<|start|>system<|message|>" + messages[0]["content"] + "<|eot|><|start|>assistant"
        return (BOS if self.template_bos else "") + body

    def encode(self, text, add_special_tokens):
        ids = [1] if add_special_tokens else []
        if text.startswith(BOS):
            ids.append(1)
            text = text[len(BOS):]
        return ids + [ord(character) % 1000 + 2 for character in text]

    def convert_tokens_to_ids(self, token):
        return self.vocabulary.get(token, self.unk_token_id)

    def decode(self, token_ids, skip_special_tokens=False):
        by_id = {value: key for key, value in self.vocabulary.items()}
        return "".join(by_id.get(token_id, "x") for token_id in token_ids)


def test_prompt_has_one_bos_and_generation_prompt(heldout_items):
    tokenizer = FakeTokenizer()
    ids = backends.prompt_token_ids(tokenizer, heldout_items[0])
    assert ids[0] == 1 and ids[1] != 1
    call = tokenizer.calls[0]
    assert call["add_generation_prompt"] and not call["tokenize"] and call["reasoning_strength"] == "high"
    assert call["tools"] == heldout_items[0]["tools"]
    assert backends.render_prompt_text(tokenizer, heldout_items[0]).endswith("<|start|>assistant")


def test_prompt_without_bos_is_refused(heldout_items):
    with pytest.raises(ValueError):
        backends.prompt_token_ids(FakeTokenizer(template_bos=False), heldout_items[0])


def test_double_bos_is_refused(heldout_items):
    class DoubleBos(FakeTokenizer):
        def encode(self, text, add_special_tokens):
            return [1] + super().encode(text, add_special_tokens)
    with pytest.raises(ValueError):
        backends.prompt_token_ids(DoubleBos(), heldout_items[0])


def test_stop_tokens_exclude_eom():
    assert backends.stop_token_ids(FakeTokenizer()) == [200008, 200001]


def test_unknown_backend():
    with pytest.raises(ValueError):
        backends.generate_responses([], "llama.cpp")


def test_generate_transformers_accepts_preloaded_network_and_tokenizer(heldout_items, monkeypatch):
    seen = []

    def fail_load(*args, **kwargs):
        raise AssertionError("load_transformers must not run when network and tokenizer are provided")

    def fake_batches(items, network, tokenizer, **kwargs):
        seen.append((items, network, tokenizer, kwargs))
        return [{"id": item["id"], "raw": "</s>", "finish_reason": "stop"} for item in items]

    monkeypatch.setattr(backends, "load_transformers", fail_load)
    monkeypatch.setattr(backends, "generate_batches", fake_batches)
    fake_tok = FakeTokenizer()
    fake_net = type("Net", (), {"config": {"model_type": "mistral3"}})()
    records = backends.generate_transformers(
        heldout_items[:2], "m", sampling_seed=2, sampling={"temperature": 0.1}, batch_size=16,
        network=fake_net, tokenizer=fake_tok,
    )
    assert len(records) == 2 and len(seen) == 1
    assert seen[0][1] is fake_net and seen[0][2] is fake_tok
    assert seen[0][3]["family"] == "mistral3" and seen[0][3]["batch_size"] == 16

    with pytest.raises(ValueError):
        backends.generate_transformers(heldout_items[:1], "m", network=fake_net, tokenizer=None)


def test_load_transformers_forwards_revision_and_keeps_default_device_map(monkeypatch):
    tokenizer_calls = []
    model_calls = []
    peft_config_calls = []
    peft_calls = []

    class StubNet:
        def __init__(self, label):
            self.label = label
            self.eval_called = 0

        def eval(self):
            self.eval_called += 1
            return self

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            tokenizer_calls.append((args, kwargs))
            return "stub-tokenizer"

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            model_calls.append((args, kwargs))
            return StubNet("base")

    class FakePeftConfig:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            peft_config_calls.append((args, kwargs))
            return types.SimpleNamespace(
                base_model_name_or_path="mistralai/Ministral-3-8B-Instruct-2512-BF16"
            )

    class FakePeftModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            peft_calls.append((args, kwargs))
            return StubNet("peft")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForImageTextToText = FakeAutoModel
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftConfig = FakePeftConfig
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # Other callers keep device_map="auto" and revision=None by default.
    net_default, tok_default = backends.load_transformers("org/model")
    assert tok_default == "stub-tokenizer"
    assert net_default.label == "base" and net_default.eval_called == 1
    assert tokenizer_calls == [(("org/model",), {"revision": None})]
    assert model_calls == [(("org/model",), {"torch_dtype": "auto", "device_map": "auto", "revision": None})]
    assert peft_config_calls == []
    assert peft_calls == []

    # Explicit revision and single-device map reach both from_pretrained calls, NOT PeftModel.from_pretrained.
    net_peft, tok_peft = backends.load_transformers(
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        adapter="checkpoints/lora",
        device_map={"": "cuda:0"},
        revision="fb3313d27dd71163eb24636a1845883489b542f2",
    )
    assert tok_peft == "stub-tokenizer"
    assert net_peft.label == "peft" and net_peft.eval_called == 1
    assert tokenizer_calls[-1] == (
        ("mistralai/Ministral-3-8B-Instruct-2512-BF16",),
        {"revision": "fb3313d27dd71163eb24636a1845883489b542f2"},
    )
    assert model_calls[-1] == (
        ("mistralai/Ministral-3-8B-Instruct-2512-BF16",),
        {
            "torch_dtype": "auto",
            "device_map": {"": "cuda:0"},
            "revision": "fb3313d27dd71163eb24636a1845883489b542f2",
        },
    )
    assert peft_config_calls == [(("checkpoints/lora",), {})]
    assert len(peft_calls) == 1
    assert peft_calls[0][0][0].label == "base"
    assert peft_calls[0][0][1] == "checkpoints/lora"
    assert peft_calls[0][1] == {}


def test_load_transformers_rejects_wrong_adapter_base_and_normalizes_paths(monkeypatch):
    tokenizer_calls = []
    model_calls = []
    peft_calls = []
    recorded_base = None

    class StubNet:
        def __init__(self, label):
            self.label = label
            self.eval_called = 0

        def eval(self):
            self.eval_called += 1
            return self

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            tokenizer_calls.append((args, kwargs))
            return "stub-tok"

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            model_calls.append((args, kwargs))
            return StubNet("base")

    class FakePeftConfig:
        @staticmethod
        def from_pretrained(adapter):
            return types.SimpleNamespace(base_model_name_or_path=recorded_base)

    class FakePeftModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            peft_calls.append((args, kwargs))
            return StubNet("peft")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForImageTextToText = FakeAutoModel
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftConfig = FakePeftConfig
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    # DPO/GRPO adapter trained on a merged model fails before loading BASE_MODEL.
    recorded_base = "/vol/runs/t1/train/sft-merged"
    with pytest.raises(ValueError, match="sft-merged"):
        backends.load_transformers(
            "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            adapter="/vol/runs/t1/train/dpo/checkpoint-100",
        )
    assert tokenizer_calls == [] and model_calls == [] and peft_calls == []

    # Missing or empty base_model_name_or_path fails even when model is ".".
    for empty_base in (None, ""):
        recorded_base = empty_base
        with pytest.raises(ValueError):
            backends.load_transformers(".", adapter="/vol/runs/t1/train/sft/checkpoint-50")
    assert tokenizer_calls == [] and model_calls == [] and peft_calls == []

    # Equivalent normalized paths succeed.
    recorded_base = "/vol/runs/t1/train/./sft-merged/"
    net, tok = backends.load_transformers(
        "/vol/runs/t1/train/sft-merged",
        adapter="/vol/runs/t1/train/dpo/checkpoint-100",
    )
    assert net.label == "peft" and net.eval_called == 1 and tok == "stub-tok"
    assert len(tokenizer_calls) == 1 and len(model_calls) == 1 and len(peft_calls) == 1


def test_generate_batches_temperature_zero_omits_sampling_kwargs(heldout_items, monkeypatch):
    import contextlib

    class FakeRow(list):
        def __getitem__(self, item):
            res = super().__getitem__(item)
            return FakeRow(res) if isinstance(item, slice) else res

        def tolist(self):
            return list(self)

    fake_torch = types.ModuleType("torch")
    fake_torch.long = "long"
    fake_torch.manual_seed = lambda seed: None
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.tensor = lambda data, dtype=None, device=None: [FakeRow(row) for row in data]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    calls = []

    class FakeNetwork:
        device = "cpu"
        config = None

        def generate(self, **kwargs):
            calls.append(kwargs)
            return [FakeRow(list(row) + [200008]) for row in kwargs["input_ids"]]

    tok = FakeTokenizer()
    net = FakeNetwork()

    for zero_temp in (0, 0.0):
        records = backends.generate_batches(
            heldout_items[:2],
            net,
            tok,
            model_name="m",
            sampling={"temperature": zero_temp, "top_p": 1.0, "top_k": 0, "max_tokens": 2048},
            batch_size=2,
        )
        assert len(records) == 2 and all(r["raw"] == "<|eot|>" and r["finish_reason"] == "stop" for r in records)
        assert calls[-1]["do_sample"] is False
        assert calls[-1]["max_new_tokens"] == 2048
        assert "temperature" not in calls[-1]
        assert "top_p" not in calls[-1]
        assert "top_k" not in calls[-1]

    sampled = backends.generate_batches(
        heldout_items[:2],
        net,
        tok,
        model_name="m",
        sampling={"temperature": 0.1, "top_p": 0.95, "top_k": 0, "max_tokens": 1024},
        batch_size=2,
    )
    assert len(sampled) == 2
    assert calls[-1]["do_sample"] is True
    assert calls[-1]["temperature"] == 0.1
    assert calls[-1]["top_p"] == 0.95
    assert calls[-1]["top_k"] == 0
    assert calls[-1]["max_new_tokens"] == 1024


def test_sampling_seeds_skips_existing_and_writes_atomically(heldout_items, monkeypatch, tmp_path):
    items = heldout_items[:2]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    out_template = str(tmp_path / "s{seed}.jsonl")

    # Seed 0 already finished; seed 1 left an uncommitted .tmp file from an interrupted write.
    s0_sentinel = json.dumps({"id": items[0]["id"], "raw": "from-first-try", "sampling_seed": 0}) + "\n"
    (tmp_path / "s0.jsonl").write_text(s0_sentinel, encoding="utf-8")
    (tmp_path / "s1.jsonl.tmp").write_text("truncated-partial", encoding="utf-8")

    engine_calls = []
    seen_seeds = []
    fail_on_seed = None

    def fake_build_engine(model, adapter=None, engine_options=None):
        engine_calls.append((model, adapter, engine_options))
        return "stub-vllm-engine"

    def fake_generate_responses(batch_items, backend, **kwargs):
        assert backend == "vllm" and kwargs["engine"] == "stub-vllm-engine"
        seed = kwargs["sampling_seed"]
        seen_seeds.append(seed)
        if seed == fail_on_seed:
            raise RuntimeError("simulated interruption")
        return [{"id": item["id"], "raw": f"seed-{seed}", "sampling_seed": seed} for item in batch_items]

    orig_replace = Path.replace
    replace_calls = []

    def spy_replace(self, target):
        target_path = Path(target)
        if str(self).endswith(".tmp"):
            replace_calls.append(
                (Path(self), target_path, self.is_file(), target_path.exists(), self.read_text(encoding="utf-8"))
            )
        return orig_replace(self, target)

    monkeypatch.setattr(backends, "build_vllm_engine", fake_build_engine)
    monkeypatch.setattr(backends, "generate_responses", fake_generate_responses)
    monkeypatch.setattr(Path, "replace", spy_replace)

    backends.main([
        "--backend", "vllm",
        "--items", str(items_path),
        "--out", out_template,
        "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "--adapter", "/vol/runs/t1/train/sft/checkpoint-150",
        "--sampling-seeds", "0,1,2",
    ])
    assert len(engine_calls) == 1
    assert seen_seeds == [1, 2]
    assert (tmp_path / "s0.jsonl").read_text(encoding="utf-8") == s0_sentinel
    assert [call[:4] for call in replace_calls] == [
        (tmp_path / "s1.jsonl.tmp", tmp_path / "s1.jsonl", True, False),
        (tmp_path / "s2.jsonl.tmp", tmp_path / "s2.jsonl", True, False),
    ]
    for seed in (1, 2):
        assert not (tmp_path / f"s{seed}.jsonl.tmp").exists()
        rows = [json.loads(line) for line in (tmp_path / f"s{seed}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["raw"] for r in rows] == [f"seed-{seed}", f"seed-{seed}"]

    # Re-running when all seeds exist skips every seed without rebuilding the engine.
    backends.main([
        "--backend", "vllm",
        "--items", str(items_path),
        "--out", out_template,
        "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "--sampling-seeds", "0,1,2",
    ])
    assert len(engine_calls) == 1 and seen_seeds == [1, 2]

    # Mid-loop interruption keeps completed seed 3 in place and leaves no s4.jsonl.
    fail_on_seed = 4
    with pytest.raises(RuntimeError, match="simulated interruption"):
        backends.main([
            "--backend", "vllm",
            "--items", str(items_path),
            "--out", out_template,
            "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "--sampling-seeds", "3,4",
        ])
    assert (tmp_path / "s3.jsonl").is_file() and not (tmp_path / "s3.jsonl.tmp").exists()
    assert not (tmp_path / "s4.jsonl").exists() and not (tmp_path / "s4.jsonl.tmp").exists()


def test_backends_cli_forwards_revision_for_transformers_and_vllm(heldout_items, monkeypatch, tmp_path):
    items = heldout_items[:2]
    items_path = tmp_path / "items.jsonl"
    items_path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")

    load_calls = []

    def stub_load(model, adapter=None, device_map="auto", revision=None):
        load_calls.append((model, adapter, device_map, revision))
        fake_net = type("Net", (), {"config": {"model_type": "mistral3"}})()
        return fake_net, FakeTokenizer()

    monkeypatch.setattr(backends, "load_transformers", stub_load)
    monkeypatch.setattr(
        backends,
        "generate_batches",
        lambda batch_items, network, tokenizer, **kwargs: [
            {"id": item["id"], "raw": "</s>", "finish_reason": "stop"} for item in batch_items
        ],
    )

    pinned_rev = "fb3313d27dd71163eb24636a1845883489b542f2"
    out_pinned = tmp_path / "pinned.jsonl"
    backends.main([
        "--backend", "transformers",
        "--items", str(items_path),
        "--out", str(out_pinned),
        "--model", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "--adapter", "/vol/runs/t1/train/sft/checkpoint-150",
        "--revision", pinned_rev,
        "--batch-size", "16",
        "--temperature", "0",
    ])
    assert load_calls[-1] == (
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "/vol/runs/t1/train/sft/checkpoint-150",
        "auto",
        pinned_rev,
    )
    assert out_pinned.is_file() and not Path(f"{out_pinned}.tmp").exists()

    out_default = tmp_path / "default.jsonl"
    backends.main([
        "--backend", "transformers",
        "--items", str(items_path),
        "--out", str(out_default),
        "--model", "/vol/runs/t1/train/sft-merged",
    ])
    assert load_calls[-1] == ("/vol/runs/t1/train/sft-merged", None, "auto", None)

    llm_calls = []
    tokenizer_calls = []

    class FakeEngine:
        def __init__(self, **kwargs):
            llm_calls.append(kwargs)

        def generate(self, prompts, parameters, lora_request=None):
            out_row = types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[200008], finish_reason="stop")])
            return [out_row for _ in prompts]

    class FakeAutoTok:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            tokenizer_calls.append((args, kwargs))
            return FakeTokenizer()

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeEngine
    fake_vllm.SamplingParams = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_vllm_lora = types.ModuleType("vllm.lora")
    fake_vllm_lora_req = types.ModuleType("vllm.lora.request")
    fake_vllm_lora_req.LoRARequest = lambda *args, **kwargs: (args, kwargs)
    fake_vllm.lora = fake_vllm_lora
    fake_vllm_lora.request = fake_vllm_lora_req
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTok
    fake_transformers.PreTrainedTokenizerFast = FakeAutoTok
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", fake_vllm_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake_vllm_lora_req)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    teacher_rev = "1297fd7dfeac4598948a5d15886968435c81c2b7"
    backends.main([
        "--backend", "vllm",
        "--model", "meta-models/Muse-Glimmer-30B",
        "--revision", teacher_rev,
        "--quantization", "fp8",
        "--items", str(items_path),
        "--out", str(tmp_path / "glimmer_s{seed}.jsonl"),
        "--sampling-seeds", "0,1",
        "--temperature", "0.1",
        "--top-p", "0.95",
        "--top-k", "-1",
        "--max-tokens", "4096",
        "--max-model-len", "16384",
        "--reasoning-strength", "high",
    ])
    assert len(llm_calls) == 1
    assert llm_calls[0] == {
        "model": "meta-models/Muse-Glimmer-30B",
        "enable_lora": False,
        "revision": teacher_rev,
        "quantization": "fp8",
        "max_model_len": 16384,
        "limit_mm_per_prompt": {"image": 0},
    }
    assert tokenizer_calls == [
        (("meta-models/Muse-Glimmer-30B",), {"revision": teacher_rev}),
        (("meta-models/Muse-Glimmer-30B",), {"revision": teacher_rev}),
    ]
    assert (tmp_path / "glimmer_s0.jsonl").is_file() and (tmp_path / "glimmer_s1.jsonl").is_file()

    # Single-seed vllm CLI path also forwards --revision to LLM and AutoTokenizer.
    out_vllm_single = tmp_path / "vllm_single.jsonl"
    backends.main([
        "--backend", "vllm",
        "--items", str(items_path),
        "--out", str(out_vllm_single),
        "--model", "meta-models/Muse-Glimmer-30B",
        "--revision", teacher_rev,
    ])
    assert llm_calls[-1] == {
        "model": "meta-models/Muse-Glimmer-30B",
        "enable_lora": False,
        "revision": teacher_rev,
        "max_model_len": None,
    }
    assert tokenizer_calls[-1] == (("meta-models/Muse-Glimmer-30B",), {"revision": teacher_rev})
    assert out_vllm_single.is_file()

    monkeypatch.setenv("FAKE_KEY", "k")
    with pytest.raises(SystemExit):
        backends.main([
            "--backend", "openai",
            "--items", str(items_path),
            "--out", str(tmp_path / "openai.jsonl"),
            "--model", "m",
            "--base-url", "https://x",
            "--api-key-env", "FAKE_KEY",
            "--revision", pinned_rev,
        ])


def test_build_vllm_engine_resolves_lora_rank_and_validates_config(monkeypatch, tmp_path):
    llm_calls = []

    def fake_llm(**kwargs):
        llm_calls.append(kwargs)
        return types.SimpleNamespace(**kwargs)

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = fake_llm
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    def write_adapter(name, payload):
        adapter_dir = tmp_path / name
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )
        return adapter_dir

    # Without an adapter, enable_lora is False and max_lora_rank is not added.
    backends.build_vllm_engine("org/model", adapter=None, engine_options={"max_model_len": 8192})
    assert llm_calls[-1] == {"model": "org/model", "enable_lora": False, "max_model_len": 8192}

    for rank, expected in ((1, 8), (8, 8), (16, 16), (24, 32), (32, 32), (260, 320), (512, 512)):
        adapter_dir = write_adapter(f"r{rank}", {"r": rank})
        backends.build_vllm_engine("org/model", adapter=str(adapter_dir))
        assert llm_calls[-1] == {
            "model": "org/model",
            "enable_lora": True,
            "max_lora_rank": expected,
        }

    # CLI engine_options (--mistral-format) are preserved without mutating the caller's dict,
    # and an explicit max_lora_rank wins over adapter_config.json.
    r32_dir = tmp_path / "r32"
    mistral_opts = {
        "max_model_len": 8192,
        "tokenizer_mode": "mistral",
        "config_format": "mistral",
        "load_format": "mistral",
    }
    backends.build_vllm_engine("org/model", adapter=str(r32_dir), engine_options=mistral_opts)
    assert "max_lora_rank" not in mistral_opts
    assert llm_calls[-1] == {
        "model": "org/model",
        "enable_lora": True,
        "max_lora_rank": 32,
        **mistral_opts,
    }

    r16_dir = tmp_path / "r16"
    backends.build_vllm_engine(
        "org/model",
        adapter=str(r16_dir),
        engine_options={"max_lora_rank": 64, "max_model_len": 4096},
    )
    assert llm_calls[-1] == {
        "model": "org/model",
        "enable_lora": True,
        "max_lora_rank": 64,
        "max_model_len": 4096,
    }

    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    with pytest.raises(ValueError) as exc_info:
        backends.build_vllm_engine("org/model", adapter=str(missing_dir))
    assert str(missing_dir / "adapter_config.json") in str(exc_info.value)

    for idx, bad_payload in enumerate(({}, {"r": 0}, {"r": -4}, {"r": "32"}, {"r": True}, {"r": 513}, "{bad")):
        bad_dir = write_adapter(f"bad_{idx}", bad_payload)
        with pytest.raises(ValueError) as exc_info:
            backends.build_vllm_engine("org/model", adapter=str(bad_dir))
        assert str(bad_dir / "adapter_config.json") in str(exc_info.value)

    # Explicit revision reaches LLM with and without a LoRA adapter, without mutating engine_options.
    rev = "1297fd7dfeac4598948a5d15886968435c81c2b7"
    fp8_opts = {"quantization": "fp8", "max_model_len": 16384}
    backends.build_vllm_engine("meta-models/Muse-Glimmer-30B", engine_options=fp8_opts, revision=rev)
    assert "revision" not in fp8_opts
    assert llm_calls[-1] == {
        "model": "meta-models/Muse-Glimmer-30B",
        "enable_lora": False,
        "revision": rev,
        "quantization": "fp8",
        "max_model_len": 16384,
    }
    backends.build_vllm_engine("org/model", adapter=str(r32_dir), engine_options=mistral_opts, revision=rev)
    assert "revision" not in mistral_opts and "max_lora_rank" not in mistral_opts
    assert llm_calls[-1] == {
        "model": "org/model",
        "enable_lora": True,
        "max_lora_rank": 32,
        "revision": rev,
        **mistral_opts,
    }
