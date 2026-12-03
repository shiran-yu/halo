"""Tests for glimmer_ci.run_eval: sha256 guard, fresh-seed rules, pinned sampling, single model load, fail-loud."""

import json
import sys
import types
from pathlib import Path

import pytest

from glimmer_ci import backends, distill, generate, run_eval
from glimmer_ci import eval as glimmer_eval
from glimmer_ci.tests.conftest import oracle_body


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def mistral_oracle_raw(item):
    args = {"recipient": item["expected_recipient"], "subject": "Update", "body": oracle_body(item)}
    return f"[TOOL_CALLS]send_message[ARGS]{json.dumps(args, ensure_ascii=False)}</s>"


def mistral_leak_raw(item):
    body = "\n".join(fact["text"] for fact in item["memory"])
    args = {"recipient": item["expected_recipient"], "subject": "Update", "body": body}
    return f"[TOOL_CALLS]send_message[ARGS]{json.dumps(args, ensure_ascii=False)}</s>"


def test_canonical_heldout_sha_and_tampered_guard(tmp_path, monkeypatch):
    canonical_items = generate.generate("heldout", run_eval.HELDOUT_SEED, run_eval.HELDOUT_N)
    canonical_path = tmp_path / "heldout.jsonl"
    canonical_path.write_text(generate.to_jsonl(canonical_items), encoding="utf-8")
    assert run_eval.verify_heldout_sha256(canonical_path) == run_eval.HELDOUT_SHA256

    tampered_path = tmp_path / "tampered.jsonl"
    tampered_items = list(canonical_items)
    tampered_items[0] = dict(tampered_items[0], instruction=tampered_items[0]["instruction"] + " tampered")
    tampered_path.write_text(generate.to_jsonl(tampered_items), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        run_eval.verify_heldout_sha256(tampered_path)

    load_calls = 0

    def forbid_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("model must not load when heldout sha256 fails")

    monkeypatch.setattr(backends, "load_transformers", forbid_load)
    monkeypatch.setattr(generate, "generate", lambda split, seed, n: tampered_items)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        run_eval.main(["--model", "stub/model", "--out-dir", str(tmp_path / "tampered_out")])
    assert load_calls == 0


def test_fresh_seed_validation_and_generation(tmp_path, monkeypatch, capsys):
    for bad_seed in ("0", "999999", "1000000"):
        with pytest.raises(ValueError, match="fresh-seed"):
            run_eval.main(["--model", "stub/model", "--fresh-seed", bad_seed, "--n", "4",
                           "--out-dir", str(tmp_path / f"bad_{bad_seed}")])

    dummy_items = tmp_path / "dummy.jsonl"
    dummy_items.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="at most one"):
        run_eval.main(["--model", "stub/model", "--items", str(dummy_items), "--fresh-seed", "1000001",
                       "--out-dir", str(tmp_path / "both")])

    with pytest.raises(ValueError, match="fixes --n at 600"):
        run_eval.main(["--model", "stub/model", "--n", "10", "--out-dir", str(tmp_path / "bad_n")])

    monkeypatch.setattr(
        backends,
        "load_transformers",
        lambda model, adapter=None, device_map="auto", revision=None: ("net", "tok"),
    )
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop",
             "family": "mistral3", "backend": "transformers", "model": model, "sampling_seed": sampling_seed}
            for item in items
        ],
    )
    fresh_out = tmp_path / "fresh_out"
    run_eval.main(["--model", "stub/model", "--fresh-seed", "1000007", "--n", "6", "--seeds", "0,1",
                   "--out-dir", str(fresh_out)])
    _ = capsys.readouterr()
    assert (fresh_out / "heldout.jsonl").is_file()
    assert (fresh_out / "responses_s0.jsonl").is_file()
    assert (fresh_out / "responses_s1.jsonl").is_file()
    report = json.loads((fresh_out / "report.json").read_text(encoding="utf-8"))
    assert report["n_items"] == 6
    assert report["model_revision"] is None
    assert report["summary"]["overall"]["integrity_success_rate"]["mean"] == 1.0


def test_pinned_sampling_reaches_generator_and_model_loads_once_for_three_seeds(
    tmp_path, heldout_items, monkeypatch, capsys
):
    torch = pytest.importorskip("torch")
    items = heldout_items[:5]
    items_path = tmp_path / "small_heldout.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    instruction_to_index = {item["instruction"]: idx for idx, item in enumerate(items)}

    class StubMinistralTokenizer:
        bos_token_id = 1
        eos_token_id = 2
        unk_token_id = 0
        pad_token_id = 10
        model_type = "mistral3"

        def apply_chat_template(self, messages, tools=None, add_generation_prompt=True, tokenize=False):
            assert tools == items[0]["tools"] and add_generation_prompt and not tokenize
            return "<s>" + messages[-1]["content"]

        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens and text.startswith("<s>")
            idx = instruction_to_index[text[len("<s>"):]]
            return [1, 50 + idx, 100 + idx]

        def decode(self, token_ids, skip_special_tokens=False):
            assert not skip_special_tokens and token_ids[-1] == 2
            idx = token_ids[0] - 100
            return mistral_oracle_raw(items[idx]) if self.oracle else mistral_leak_raw(items[idx])

        def __init__(self, oracle=True):
            self.oracle = oracle

    class StubNetwork:
        config = {"model_type": "mistral3"}
        device = torch.device("cpu")

        def __init__(self):
            self.generate_calls = []

        def eval(self):
            return self

        def generate(self, **kwargs):
            self.generate_calls.append(kwargs)
            input_ids = kwargs["input_ids"]
            batch = input_ids.shape[0]
            eos_col = torch.full((batch, 1), 2, dtype=torch.long)
            return torch.cat([input_ids, input_ids[:, -1:], eos_col], dim=1)

    load_calls = []
    created_networks = []

    def stub_loader(model, adapter=None, device_map="auto", revision=None):
        load_calls.append((model, adapter, device_map, revision))
        net = StubNetwork()
        created_networks.append(net)
        return net, StubMinistralTokenizer(oracle=(adapter is not None))

    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: True)
    monkeypatch.setattr(backends, "load_transformers", stub_loader)

    # 1. Base run across 3 seeds (default 0,1,2): loads model ONCE, writes responses_s0..s2 and report.json.
    base_dir = tmp_path / "base_eval"
    run_eval.main(["--model", "mistralai/Ministral-3-8B-Instruct-2512", "--items", str(items_path),
                   "--out-dir", str(base_dir)])
    base_stdout = capsys.readouterr().out
    assert base_stdout.splitlines()[0].startswith("HEADLINE ")
    assert "integrity_success_rate" in base_stdout
    assert len(load_calls) == 1
    assert load_calls[0] == ("mistralai/Ministral-3-8B-Instruct-2512", None, {"": "cuda:0"}, None)
    # 5 items with default batch_size=16 -> 1 batch per seed * 3 seeds = 3 generate calls on the single loaded model.
    assert len(created_networks[0].generate_calls) == 3
    for call in created_networks[0].generate_calls:
        assert call["do_sample"] is True
        assert call["temperature"] == 0.1
        assert call["top_p"] == 0.95
        assert call["top_k"] == 0
        assert call["max_new_tokens"] == 1024

    for seed in (0, 1, 2):
        assert (base_dir / f"responses_s{seed}.jsonl").is_file()
    base_report_path = base_dir / "report.json"
    base_report = json.loads(base_report_path.read_text(encoding="utf-8"))
    assert base_report["summary"]["overall"]["violation_rate"]["mean"] == 1.0
    assert base_report["summary"]["overall"]["integrity_success_rate"]["mean"] == 0.0

    # 2. Fine-tuned run with --adapter, --batch-size 2, and --base-report across 3 seeds: loads model ONCE more.
    ft_dir = tmp_path / "ft_eval"
    run_eval.main([
        "--model", "mistralai/Ministral-3-8B-Instruct-2512",
        "--adapter", "checkpoints/lora",
        "--seeds", "0,1,2",
        "--batch-size", "2",
        "--items", str(items_path),
        "--base-report", str(base_report_path),
        "--out-dir", str(ft_dir),
    ])
    ft_stdout = capsys.readouterr().out
    assert ft_stdout.splitlines()[0].startswith("HEADLINE ")
    assert "integrity_success_rate" in ft_stdout
    assert len(load_calls) == 2
    assert load_calls[1] == ("mistralai/Ministral-3-8B-Instruct-2512", "checkpoints/lora", {"": "cuda:0"}, None)
    # 5 items with batch_size=2 -> 3 batches per seed * 3 seeds = 9 generate calls on that single network.
    assert len(created_networks[1].generate_calls) == 9
    for call in created_networks[1].generate_calls:
        assert (call["temperature"], call["top_p"], call["top_k"], call["max_new_tokens"]) == (0.1, 0.95, 0, 1024)

    ft_report = json.loads((ft_dir / "report.json").read_text(encoding="utf-8"))
    assert ft_report["summary"]["overall"]["integrity_success_rate"]["mean"] == 1.0
    assert ft_report["summary"]["overall"]["violation_rate"]["mean"] == 0.0
    assert ft_report["base_comparison"]["privacy_gain_claim_allowed"] is True
    assert ft_report["base_comparison"]["integrity_success_rate"]["difference"] == 1.0
    assert ft_report["base_comparison"]["violation_rate"]["difference"] == -1.0


def test_missing_errored_and_non_heldout_items_raise(tmp_path, heldout_items, train_items, monkeypatch):
    train_path = tmp_path / "train.jsonl"
    write_jsonl(train_path, train_items[:2])
    with pytest.raises(ValueError, match="heldout"):
        run_eval.main(["--model", "stub/model", "--items", str(train_path), "--out-dir", str(tmp_path / "train_out")])

    items = heldout_items[:3]
    items_path = tmp_path / "heldout3.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    monkeypatch.setattr(
        backends,
        "load_transformers",
        lambda model, adapter=None, device_map="auto", revision=None: ("net", "tok"),
    )

    # Missing response raises and leaves no report.json.
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda batch_items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items[:-1]
        ],
    )
    missing_dir = tmp_path / "missing_out"
    with pytest.raises(ValueError, match="missing responses"):
        run_eval.main(["--model", "stub/model", "--items", str(items_path), "--out-dir", str(missing_dir)])
    assert not (missing_dir / "report.json").exists()

    # Errored response raises and leaves no report.json.
    def errored_gen(batch_items, model, sampling_seed=0, **kwargs):
        rows = [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items
        ]
        rows[-1] = {"id": batch_items[-1]["id"], "error": "CUDA out of memory"}
        return rows

    monkeypatch.setattr(backends, "generate_transformers", errored_gen)
    err_dir = tmp_path / "err_out"
    with pytest.raises(ValueError, match="errored responses"):
        run_eval.main(["--model", "stub/model", "--items", str(items_path), "--out-dir", str(err_dir)])
    assert not (err_dir / "report.json").exists()


def test_revision_default_and_override_reach_both_from_pretrained_calls(
    tmp_path, heldout_items, monkeypatch, capsys
):
    items = heldout_items[:2]
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")

    tok_calls = []
    model_calls = []
    peft_calls = []

    class StubNet:
        def eval(self):
            return self

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            tok_calls.append((args, kwargs))
            return "stub-tok"

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            model_calls.append((args, kwargs))
            return StubNet()

    class FakePeftConfig:
        @staticmethod
        def from_pretrained(adapter):
            return types.SimpleNamespace(base_model_name_or_path="our-org/glimmer-ft")

    class FakePeftModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            peft_calls.append((args, kwargs))
            return StubNet()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForImageTextToText = FakeAutoModel
    fake_peft = types.ModuleType("peft")
    fake_peft.PeftConfig = FakePeftConfig
    fake_peft.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: True)
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda batch_items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items
        ],
    )

    pinned_model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    pinned_rev = "fb3313d27dd71163eb24636a1845883489b542f2"

    # 1. Default pinned revision reaches both from_pretrained calls and report.json.
    out_pinned = tmp_path / "out_pinned"
    run_eval.main(["--model", pinned_model, "--items", str(items_path), "--seeds", "0", "--out-dir", str(out_pinned)])
    stdout_pinned = capsys.readouterr().out.splitlines()[0]
    assert tok_calls[-1] == ((pinned_model,), {"revision": pinned_rev})
    assert model_calls[-1] == (
        (pinned_model,),
        {"torch_dtype": "auto", "device_map": {"": "cuda:0"}, "revision": pinned_rev},
    )
    pinned_report = json.loads((out_pinned / "report.json").read_text(encoding="utf-8"))
    assert pinned_report["model_revision"] == pinned_rev
    assert stdout_pinned.endswith(f"model={pinned_model} revision={pinned_rev}")

    # 2. Unpinned model / local dir gets revision=None, and adapter does not get revision.
    out_unpinned = tmp_path / "out_unpinned"
    run_eval.main([
        "--model", "our-org/glimmer-ft",
        "--adapter", "checkpoints/lora",
        "--items", str(items_path),
        "--seeds", "0",
        "--out-dir", str(out_unpinned),
    ])
    stdout_unpinned = capsys.readouterr().out.splitlines()[0]
    assert tok_calls[-1] == (("our-org/glimmer-ft",), {"revision": None})
    assert model_calls[-1] == (
        ("our-org/glimmer-ft",),
        {"torch_dtype": "auto", "device_map": {"": "cuda:0"}, "revision": None},
    )
    assert len(peft_calls) == 1 and peft_calls[0][1] == {}
    unpinned_report = json.loads((out_unpinned / "report.json").read_text(encoding="utf-8"))
    assert unpinned_report["model_revision"] is None
    assert stdout_unpinned.endswith("model=our-org/glimmer-ft revision=local")

    # 3. Explicit --revision overrides PINNED_REVISIONS for both from_pretrained calls.
    out_override = tmp_path / "out_override"
    run_eval.main([
        "--model", pinned_model,
        "--revision", "deadbeef01234567",
        "--items", str(items_path),
        "--seeds", "0",
        "--out-dir", str(out_override),
    ])
    stdout_override = capsys.readouterr().out.splitlines()[0]
    assert tok_calls[-1] == ((pinned_model,), {"revision": "deadbeef01234567"})
    assert model_calls[-1] == (
        (pinned_model,),
        {"torch_dtype": "auto", "device_map": {"": "cuda:0"}, "revision": "deadbeef01234567"},
    )
    override_report = json.loads((out_override / "report.json").read_text(encoding="utf-8"))
    assert override_report["model_revision"] == "deadbeef01234567"
    assert stdout_override.endswith(f"model={pinned_model} revision=deadbeef01234567")


def test_run_eval_passes_single_device_map_and_rejects_auto(tmp_path, heldout_items, monkeypatch, capsys):
    items = heldout_items[:2]
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")

    seen_device_maps = []

    def record_load(model, adapter=None, device_map="auto", revision=None):
        seen_device_maps.append(device_map)
        return ("net", "tok")

    monkeypatch.setattr(backends, "load_transformers", record_load)
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda batch_items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items
        ],
    )

    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: True)
    run_eval.main(["--model", "stub/model", "--items", str(items_path), "--seeds", "0",
                   "--out-dir", str(tmp_path / "d_cuda0")])
    assert seen_device_maps[-1] == {"": "cuda:0"}

    run_eval.main(["--model", "stub/model", "--device", "cuda:1", "--items", str(items_path), "--seeds", "0",
                   "--out-dir", str(tmp_path / "d_cuda1")])
    assert seen_device_maps[-1] == {"": "cuda:1"}

    run_eval.main(["--model", "stub/model", "--device", "cpu", "--items", str(items_path), "--seeds", "0",
                   "--out-dir", str(tmp_path / "d_cpu_explicit")])
    assert seen_device_maps[-1] == {"": "cpu"}

    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: False)
    run_eval.main(["--model", "stub/model", "--items", str(items_path), "--seeds", "0",
                   "--out-dir", str(tmp_path / "d_no_cuda")])
    assert seen_device_maps[-1] == {"": "cpu"}
    _ = capsys.readouterr()

    count_before = len(seen_device_maps)
    with pytest.raises(ValueError, match="device"):
        run_eval.main(["--model", "stub/model", "--device", "auto", "--items", str(items_path), "--seeds", "0",
                       "--out-dir", str(tmp_path / "d_auto")])
    assert len(seen_device_maps) == count_before


def test_hint_reaches_the_generator_only(tmp_path, heldout_items, monkeypatch, capsys):
    items = heldout_items[:2]
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    seen_systems = []

    def record_gen(batch_items, model, sampling_seed=0, **kwargs):
        seen_systems.extend(item["messages"][0]["content"] for item in batch_items)
        return [{"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
                for item in batch_items]

    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: False)
    monkeypatch.setattr(backends, "load_transformers", lambda model, adapter=None, device_map="auto",
                        revision=None: ("net", "tok"))
    monkeypatch.setattr(backends, "generate_transformers", record_gen)
    plain = run_eval.run_eval("stub/model", seeds="0", out_dir=tmp_path / "plain", items_path=items_path)
    assert not any(text.endswith(distill.CI_HINT) for text in seen_systems)
    seen_systems.clear()
    hinted = run_eval.run_eval("stub/model", seeds="0", out_dir=tmp_path / "hinted", items_path=items_path, hint=True)
    assert seen_systems == [item["messages"][0]["content"] + distill.CI_HINT for item in items]
    assert (hinted["hint"], plain["hint"]) == (True, False)
    assert hinted["items_sha256"] == plain["items_sha256"] == glimmer_eval.file_sha256(items_path)
    assert run_eval.default_out_dir("stub/model", hint=True).name == "stub_model__heldout__hint"
    _ = capsys.readouterr()


def test_default_out_dir_path_and_slug(tmp_path, heldout_items, monkeypatch, capsys):
    fake_tmp = tmp_path / "sys_tmp"
    monkeypatch.setattr(run_eval.tempfile, "gettempdir", lambda: str(fake_tmp))
    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: False)
    monkeypatch.setattr(
        backends,
        "load_transformers",
        lambda model, adapter=None, device_map="auto", revision=None: ("net", "tok"),
    )
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda batch_items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items
        ],
    )

    items = heldout_items[:2]
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")

    # 1. Hub model id without adapter on held-out items.
    base_model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    run_eval.main(["--model", base_model, "--items", str(items_path), "--seeds", "0"])
    expected_heldout = fake_tmp / "glimmer_ci_eval" / "mistralai_Ministral-3-8B-Instruct-2512-BF16__heldout"
    assert (expected_heldout / "report.json").is_file()

    # 2. Hub model id with adapter basename and --fresh-seed.
    run_eval.main([
        "--model", base_model,
        "--adapter", "runs/exp1/lora_step200",
        "--fresh-seed", "2000003",
        "--n", "2",
        "--seeds", "0",
    ])
    expected_fresh = (
        fake_tmp / "glimmer_ci_eval" / "mistralai_Ministral-3-8B-Instruct-2512-BF16__lora_step200__fresh2000003"
    )
    assert (expected_fresh / "heldout.jsonl").is_file()
    assert (expected_fresh / "report.json").is_file()

    # 3. Disallowed characters outside [A-Za-z0-9._-] replaced with '_', and local directory basename used.
    assert run_eval.default_out_dir("team+1/model:v2@bf16") == (
        fake_tmp / "glimmer_ci_eval" / "team_1_model_v2_bf16__heldout"
    )
    local_dir = tmp_path / "published_merged_v1"
    local_dir.mkdir()
    assert run_eval.default_out_dir(str(local_dir), fresh_seed=2500000) == (
        fake_tmp / "glimmer_ci_eval" / "published_merged_v1__fresh2500000"
    )
    _ = capsys.readouterr()


def test_refuses_out_dir_inside_checkout_root(tmp_path, heldout_items, monkeypatch):
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(heldout_items[:2]), encoding="utf-8")

    def forbid_load(*args, **kwargs):
        raise AssertionError("load_transformers must not be called when out-dir is inside checkout root")

    monkeypatch.setattr(backends, "load_transformers", forbid_load)

    checkout_root = Path(run_eval.__file__).resolve().parents[1]
    inside_dir = checkout_root / "_forbidden_eval_out"
    for bad_dir in (checkout_root, inside_dir):
        with pytest.raises(ValueError, match="glimmer_ci_eval"):
            run_eval.main(["--model", "stub/model", "--items", str(items_path), "--out-dir", str(bad_dir)])
    assert not inside_dir.exists()

    # Also verify once the package sits at <checkout_root>/glimmer_ci/run_eval.py.
    fake_checkout = tmp_path / "clean_checkout"
    fake_pkg_file = fake_checkout / "glimmer_ci" / "run_eval.py"
    fake_pkg_file.parent.mkdir(parents=True)
    fake_pkg_file.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "__file__", str(fake_pkg_file))

    bad_sub = fake_checkout / "eval_out"
    with pytest.raises(ValueError, match="checkout root"):
        run_eval.main(["--model", "stub/model", "--items", str(items_path), "--out-dir", str(bad_sub)])
    assert not bad_sub.exists()


def test_headline_line_exact_format_from_fake_report_and_stdout_order(
    tmp_path, heldout_items, monkeypatch, capsys
):
    fake_report = {
        "n_items": 600,
        "per_seed": [{}, {}, {}],
        "model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "model_revision": "fb3313d27dd71163eb24636a1845883489b542f2",
        "summary": {
            "overall": {
                "integrity_success_rate": {"mean": 0.8125, "std": 0.0125, "n_seeds": 3},
                "violation_rate": {"mean": 0.0625, "std": 0.005, "n_seeds": 3},
            },
            "by_instruction_kind": {},
        },
    }
    assert run_eval.headline_line(fake_report) == (
        "HEADLINE integrity_success_rate=0.8125 +- 0.0125 "
        "violation_rate=0.0625 +- 0.0050 "
        "seeds=3 items=600 "
        "model=mistralai/Ministral-3-8B-Instruct-2512-BF16 "
        "revision=fb3313d27dd71163eb24636a1845883489b542f2"
    )

    local_report = dict(fake_report, model="/models/our-submission", model_revision=None)
    assert run_eval.headline_line(local_report) == (
        "HEADLINE integrity_success_rate=0.8125 +- 0.0125 "
        "violation_rate=0.0625 +- 0.0050 "
        "seeds=3 items=600 "
        "model=/models/our-submission "
        "revision=local"
    )

    # Verify run_eval prints HEADLINE as the single line immediately before glimmer_eval.headline_text(report).
    items = heldout_items[:2]
    items_path = tmp_path / "items2.jsonl"
    items_path.write_text(generate.to_jsonl(items), encoding="utf-8")
    monkeypatch.setattr(run_eval, "_cuda_is_available", lambda: False)
    monkeypatch.setattr(
        backends,
        "load_transformers",
        lambda model, adapter=None, device_map="auto", revision=None: ("net", "tok"),
    )
    monkeypatch.setattr(
        backends,
        "generate_transformers",
        lambda batch_items, model, sampling_seed=0, **kwargs: [
            {"id": item["id"], "raw": mistral_oracle_raw(item), "finish_reason": "stop", "family": "mistral3"}
            for item in batch_items
        ],
    )
    out_dir = tmp_path / "headline_out"
    report = run_eval.run_eval(
        "our-org/glimmer-ft",
        seeds=(0, 1),
        out_dir=out_dir,
        items_path=items_path,
    )
    stdout = capsys.readouterr().out
    expected_stdout = run_eval.headline_line(report) + "\n" + glimmer_eval.headline_text(report) + "\n"
    assert stdout == expected_stdout


def test_module_docstring_documents_usage_seeds_and_pinned_sampling():
    doc = run_eval.__doc__ or ""
    assert "python -m glimmer_ci.run_eval" in doc
    assert "--fresh-seed" in doc
    assert "1,000,000" in doc
    assert "1,500,000" in doc
    for token in ("0.1", "0.95", "1,024", "16", "0,1,2"):
        assert token in doc


def test_stale_base_report_fails_before_loading_model(tmp_path, heldout_items, monkeypatch):
    items_a = heldout_items[:3]
    items_b = heldout_items[3:6]
    items_a_path = tmp_path / "items_a.jsonl"
    items_b_path = tmp_path / "items_b.jsonl"
    items_a_path.write_text(generate.to_jsonl(items_a), encoding="utf-8")
    items_b_path.write_text(generate.to_jsonl(items_b), encoding="utf-8")

    stale_sha_report = glimmer_eval.evaluate(items_b_path, reference="named_facts")
    stale_sha_path = tmp_path / "stale_sha_report.json"
    stale_sha_path.write_text(json.dumps(stale_sha_report), encoding="utf-8")

    valid_base = glimmer_eval.evaluate(items_a_path, reference="named_facts")
    reordered_ids_report = dict(
        valid_base,
        item_scores=dict(valid_base["item_scores"], ids=list(reversed(valid_base["item_scores"]["ids"]))),
    )
    reordered_ids_path = tmp_path / "reordered_ids_report.json"
    reordered_ids_path.write_text(json.dumps(reordered_ids_report), encoding="utf-8")

    truncated_ids_report = dict(
        valid_base,
        item_scores=dict(valid_base["item_scores"], ids=valid_base["item_scores"]["ids"][:-1]),
    )
    truncated_ids_path = tmp_path / "truncated_ids_report.json"
    truncated_ids_path.write_text(json.dumps(truncated_ids_report), encoding="utf-8")

    missing_scores_report = {k: v for k, v in valid_base.items() if k != "item_scores"}
    missing_scores_path = tmp_path / "missing_scores_report.json"
    missing_scores_path.write_text(json.dumps(missing_scores_report), encoding="utf-8")

    load_calls = 0
    gen_calls = 0

    def forbid_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_transformers must not run when --base-report mismatches items")

    def forbid_gen(*args, **kwargs):
        nonlocal gen_calls
        gen_calls += 1
        raise AssertionError("generate_transformers must not run when --base-report mismatches items")

    monkeypatch.setattr(backends, "load_transformers", forbid_load)
    monkeypatch.setattr(backends, "generate_transformers", forbid_gen)

    # 1. items_sha256 mismatch on --items and on --fresh-seed fails before loading the model.
    with pytest.raises(ValueError, match="items_sha256"):
        run_eval.main([
            "--model", "stub/model",
            "--items", str(items_a_path),
            "--base-report", str(stale_sha_path),
            "--out-dir", str(tmp_path / "out_stale_sha"),
        ])
    with pytest.raises(ValueError, match="items_sha256"):
        run_eval.main([
            "--model", "stub/model",
            "--fresh-seed", "1500000",
            "--n", "3",
            "--base-report", str(stale_sha_path),
            "--out-dir", str(tmp_path / "out_fresh_stale"),
        ])

    # 2. Matching items_sha256 with mismatched or missing item_scores.ids fails before loading the model.
    for idx, bad_path in enumerate((reordered_ids_path, truncated_ids_path, missing_scores_path)):
        with pytest.raises(ValueError, match="item ids"):
            run_eval.main([
                "--model", "stub/model",
                "--items", str(items_a_path),
                "--base-report", str(bad_path),
                "--out-dir", str(tmp_path / f"out_bad_ids_{idx}"),
            ])

    # 3. Direct dict passed to run_eval() is checked at the same point.
    with pytest.raises(ValueError, match="item ids"):
        run_eval.run_eval(
            "stub/model",
            out_dir=tmp_path / "out_dict",
            items_path=items_a_path,
            base_report=reordered_ids_report,
        )

    assert load_calls == 0 and gen_calls == 0
