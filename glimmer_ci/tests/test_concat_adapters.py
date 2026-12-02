"""Tests for stacking sequential PEFT LoRA adapters in glimmer_ci.concat_adapters."""

import json
import struct

import numpy as np
import pytest

from glimmer_ci.concat_adapters import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    concat_adapters,
    main,
    read_safetensors,
    write_safetensors,
)

MODULES = (
    ("base_model.model.layers.0.self_attn.q_proj", 5, 4),
    ("base_model.model.layers.0.mlp.up_proj", 4, 6),
)


def _pack_raw_safetensors(entries, metadata=None):
    """Minimal independent safetensors packer: entries maps key -> (dtype_str, shape, raw_bytes)."""
    header = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    body = bytearray()
    for key, (dtype_name, shape, data) in entries.items():
        start = len(body)
        body.extend(data)
        header[key] = {"dtype": dtype_name, "shape": list(shape), "data_offsets": [start, len(body)]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body)


def _f32_to_bf16_u16(arr):
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    return (f32.view("<u4") >> 16).astype("<u2")


def _bf16_u16_to_f32(u16):
    return (np.ascontiguousarray(u16, dtype="<u2").astype("<u4") << 16).view("<f4")


def _make_config(**overrides):
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "org/base-model",
        "r": 2,
        "lora_alpha": 4,
        "lora_dropout": 0.05,
        "target_modules": r".*\.(q_proj|up_proj)$",
        "use_rslora": False,
        "use_dora": False,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    cfg.update(overrides)
    return cfg


def _make_f32_tensors(rng, r):
    tensors = {}
    for prefix, in_dim, out_dim in MODULES:
        a = rng.standard_normal((r, in_dim)).astype("<f4")
        b = rng.standard_normal((out_dim, r)).astype("<f4")
        tensors[f"{prefix}.lora_A.weight"] = ("F32", a)
        tensors[f"{prefix}.lora_B.weight"] = ("F32", b)
    return tensors


def _write_adapter(adapter_dir, cfg, tensors, metadata=None):
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    write_safetensors(adapter_dir / ADAPTER_WEIGHTS_NAME, tensors, metadata=metadata)


def test_f32_stacking_math_roundtrip_header_and_files(tmp_path, capsys):
    rng = np.random.default_rng(42)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    out_dir = tmp_path / "out"

    cfg1 = _make_config(r=2, lora_alpha=4, lora_dropout=0.05, base_model_name_or_path="org/base-model")
    cfg2 = _make_config(r=2, lora_alpha=4, lora_dropout=0.0, base_model_name_or_path="/tmp/merged-sft")
    tensors1 = _make_f32_tensors(rng, r=2)
    tensors2 = _make_f32_tensors(rng, r=2)

    _write_adapter(first_dir, cfg1, tensors1, metadata={"format": "pt", "stage": "sft"})
    _write_adapter(second_dir, cfg2, tensors2, metadata={"format": "pt", "stage": "dpo"})

    # Files that must be copied from first_dir vs excluded.
    (first_dir / "tokenizer.json").write_text('{"tok": 1}\n', encoding="utf-8")
    (first_dir / "tokenizer_config.json").write_text('{"bos": "<s>"}\n', encoding="utf-8")
    (first_dir / "special_tokens_map.json").write_text("{}\n", encoding="utf-8")
    (first_dir / "optimizer.pt").write_bytes(b"opt")
    (first_dir / "scheduler.pt").write_bytes(b"sched")
    (first_dir / "trainer_state.json").write_text('{"step": 10}\n', encoding="utf-8")
    (first_dir / "README.md").write_text("# checkpoint\n", encoding="utf-8")
    (first_dir / "adapter_extra.bin").write_bytes(b"extra")
    (second_dir / "second_only.json").write_text('{"second": true}\n', encoding="utf-8")

    report = concat_adapters(first_dir, second_dir, out_dir)
    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    assert captured[0] == f"tensors=4 r=4 lora_alpha=8 out={out_dir}"
    assert report == {"tensors": 4, "r": 4, "lora_alpha": 8, "out": str(out_dir)}

    # Config equals first config with updated r and lora_alpha.
    out_cfg = json.loads((out_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    expected_cfg = dict(cfg1, r=4, lora_alpha=8)
    assert out_cfg == expected_cfg
    s = cfg1["lora_alpha"] / cfg1["r"]
    s_out = out_cfg["lora_alpha"] / out_cfg["r"]
    assert s_out == pytest.approx(s)

    # Raw safetensors binary layout: 8-byte multiple header padded with spaces, sorted keys, contiguous offsets.
    raw = (out_dir / ADAPTER_WEIGHTS_NAME).read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    assert header_len > 0 and header_len % 8 == 0
    header_slice = raw[8 : 8 + header_len]
    stripped = header_slice.rstrip(b" ")
    assert len(header_slice) - len(stripped) < 8
    assert stripped.endswith(b"}")
    raw_header = json.loads(header_slice.decode("utf-8"))
    assert raw_header["__metadata__"] == {"format": "pt", "stage": "sft"}
    tensor_keys = [k for k in raw_header if k != "__metadata__"]
    assert tensor_keys == sorted(tensor_keys)
    cursor = 0
    for key in tensor_keys:
        start, end = raw_header[key]["data_offsets"]
        assert start == cursor
        cursor = end
    assert cursor == len(raw) - 8 - header_len

    # Round-trip read and exact LoRA stacking equation W0 + s*B1@A1 + s*B2@A2 == W0 + s'*Bcat@Acat.
    read_back, read_meta = read_safetensors(out_dir / ADAPTER_WEIGHTS_NAME)
    assert read_meta == {"format": "pt", "stage": "sft"}
    assert set(read_back.keys()) == set(tensors1.keys())

    for prefix, in_dim, out_dim in MODULES:
        w0 = rng.standard_normal((out_dim, in_dim)).astype("<f4")
        a1 = tensors1[f"{prefix}.lora_A.weight"][1]
        b1 = tensors1[f"{prefix}.lora_B.weight"][1]
        a2 = tensors2[f"{prefix}.lora_A.weight"][1]
        b2 = tensors2[f"{prefix}.lora_B.weight"][1]
        dtype_a, a_cat = read_back[f"{prefix}.lora_A.weight"]
        dtype_b, b_cat = read_back[f"{prefix}.lora_B.weight"]
        assert dtype_a == "F32" and dtype_b == "F32"
        assert a_cat.shape == (4, in_dim)
        assert b_cat.shape == (out_dim, 4)
        assert np.array_equal(a_cat, np.concatenate([a1, a2], axis=0))
        assert np.array_equal(b_cat, np.concatenate([b1, b2], axis=1))

        lhs = w0 + s * (b1 @ a1) + s * (b2 @ a2)
        rhs = w0 + s_out * (b_cat @ a_cat)
        assert np.allclose(lhs, rhs, rtol=1e-5, atol=1e-5)
        assert not np.allclose(w0 + s * (b1 @ a1), rhs, rtol=1e-3, atol=1e-3)

    # Extra file copy/skip rules.
    assert (out_dir / "tokenizer.json").read_text(encoding="utf-8") == '{"tok": 1}\n'
    assert (out_dir / "tokenizer_config.json").read_text(encoding="utf-8") == '{"bos": "<s>"}\n'
    assert (out_dir / "special_tokens_map.json").read_text(encoding="utf-8") == "{}\n"
    for forbidden in (
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "README.md",
        "adapter_extra.bin",
        "second_only.json",
    ):
        assert not (out_dir / forbidden).exists()


@pytest.mark.parametrize("r1,alpha1,r2,alpha2", [(2, 4, 2, 4), (2, 4, 3, 6)])
def test_bf16_stacking_math_and_roundtrip_with_independent_writer(tmp_path, r1, alpha1, r2, alpha2):
    rng = np.random.default_rng(7)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    out_dir = tmp_path / "out"
    first_dir.mkdir()
    second_dir.mkdir()

    cfg1 = _make_config(r=r1, lora_alpha=alpha1)
    cfg2 = _make_config(r=r2, lora_alpha=alpha2)
    (first_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg1), encoding="utf-8")
    (second_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg2), encoding="utf-8")

    entries1 = {}
    entries2 = {}
    u16_1 = {}
    u16_2 = {}
    # Intentionally unsorted insertion order in input files to check sorted output keys.
    for prefix, in_dim, out_dim in reversed(MODULES):
        b1_u16 = _f32_to_bf16_u16(rng.standard_normal((out_dim, r1)))
        a1_u16 = _f32_to_bf16_u16(rng.standard_normal((r1, in_dim)))
        b2_u16 = _f32_to_bf16_u16(rng.standard_normal((out_dim, r2)))
        a2_u16 = _f32_to_bf16_u16(rng.standard_normal((r2, in_dim)))

        u16_1[f"{prefix}.lora_A.weight"] = a1_u16
        u16_1[f"{prefix}.lora_B.weight"] = b1_u16
        u16_2[f"{prefix}.lora_A.weight"] = a2_u16
        u16_2[f"{prefix}.lora_B.weight"] = b2_u16

        entries1[f"{prefix}.lora_B.weight"] = ("BF16", b1_u16.shape, b1_u16.tobytes())
        entries1[f"{prefix}.lora_A.weight"] = ("BF16", a1_u16.shape, a1_u16.tobytes())
        entries2[f"{prefix}.lora_B.weight"] = ("BF16", b2_u16.shape, b2_u16.tobytes())
        entries2[f"{prefix}.lora_A.weight"] = ("BF16", a2_u16.shape, a2_u16.tobytes())

    (first_dir / ADAPTER_WEIGHTS_NAME).write_bytes(_pack_raw_safetensors(entries1, metadata={"format": "pt"}))
    (second_dir / ADAPTER_WEIGHTS_NAME).write_bytes(_pack_raw_safetensors(entries2))

    concat_adapters(first_dir, second_dir, out_dir)

    out_cfg = json.loads((out_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
    assert out_cfg["r"] == r1 + r2
    assert out_cfg["lora_alpha"] == alpha1 + alpha2
    s = alpha1 / r1
    s_out = out_cfg["lora_alpha"] / out_cfg["r"]
    assert s_out == pytest.approx(s)

    read_back, read_meta = read_safetensors(out_dir / ADAPTER_WEIGHTS_NAME)
    assert read_meta == {"format": "pt"}

    for prefix, in_dim, out_dim in MODULES:
        dtype_a, a_cat_u16 = read_back[f"{prefix}.lora_A.weight"]
        dtype_b, b_cat_u16 = read_back[f"{prefix}.lora_B.weight"]
        assert dtype_a == "BF16" and dtype_b == "BF16"
        assert a_cat_u16.dtype == np.dtype("<u2") and b_cat_u16.dtype == np.dtype("<u2")

        a1_u16 = u16_1[f"{prefix}.lora_A.weight"]
        b1_u16 = u16_1[f"{prefix}.lora_B.weight"]
        a2_u16 = u16_2[f"{prefix}.lora_A.weight"]
        b2_u16 = u16_2[f"{prefix}.lora_B.weight"]
        assert np.array_equal(a_cat_u16, np.concatenate([a1_u16, a2_u16], axis=0))
        assert np.array_equal(b_cat_u16, np.concatenate([b1_u16, b2_u16], axis=1))

        w0 = rng.standard_normal((out_dim, in_dim)).astype("<f4")
        a1_f = _bf16_u16_to_f32(a1_u16)
        b1_f = _bf16_u16_to_f32(b1_u16)
        a2_f = _bf16_u16_to_f32(a2_u16)
        b2_f = _bf16_u16_to_f32(b2_u16)
        a_cat_f = _bf16_u16_to_f32(a_cat_u16)
        b_cat_f = _bf16_u16_to_f32(b_cat_u16)

        lhs = w0 + s * (b1_f @ a1_f) + s * (b2_f @ a2_f)
        rhs = w0 + s_out * (b_cat_f @ a_cat_f)
        assert np.allclose(lhs, rhs, rtol=1e-5, atol=1e-5)


def test_f16_stacking_and_writer_roundtrip(tmp_path):
    rng = np.random.default_rng(99)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    out_dir = tmp_path / "out"

    cfg1 = _make_config(r=2, lora_alpha=4, target_modules=["q_proj", "up_proj"])
    cfg2 = _make_config(r=2, lora_alpha=4, target_modules=["up_proj", "q_proj"])
    t1 = {}
    t2 = {}
    for prefix, in_dim, out_dim in MODULES:
        t1[f"{prefix}.lora_A.weight"] = rng.standard_normal((2, in_dim)).astype("<f2")
        t1[f"{prefix}.lora_B.weight"] = rng.standard_normal((out_dim, 2)).astype("<f2")
        t2[f"{prefix}.lora_A.weight"] = rng.standard_normal((2, in_dim)).astype("<f2")
        t2[f"{prefix}.lora_B.weight"] = rng.standard_normal((out_dim, 2)).astype("<f2")

    _write_adapter(first_dir, cfg1, t1, metadata=None)
    _write_adapter(second_dir, cfg2, t2, metadata={"ignored": "second"})

    concat_adapters(first_dir, second_dir, out_dir)
    read_back, read_meta = read_safetensors(out_dir / ADAPTER_WEIGHTS_NAME)
    assert read_meta is None

    for prefix, in_dim, out_dim in MODULES:
        dtype_a, a_cat = read_back[f"{prefix}.lora_A.weight"]
        dtype_b, b_cat = read_back[f"{prefix}.lora_B.weight"]
        assert dtype_a == "F16" and dtype_b == "F16"
        assert np.array_equal(a_cat, np.concatenate([t1[f"{prefix}.lora_A.weight"], t2[f"{prefix}.lora_A.weight"]], axis=0))
        assert np.array_equal(b_cat, np.concatenate([t1[f"{prefix}.lora_B.weight"], t2[f"{prefix}.lora_B.weight"]], axis=1))

        w0 = rng.standard_normal((out_dim, in_dim)).astype("<f4")
        lhs = (
            w0
            + 2.0 * (t1[f"{prefix}.lora_B.weight"].astype("<f4") @ t1[f"{prefix}.lora_A.weight"].astype("<f4"))
            + 2.0 * (t2[f"{prefix}.lora_B.weight"].astype("<f4") @ t2[f"{prefix}.lora_A.weight"].astype("<f4"))
        )
        rhs = w0 + 2.0 * (b_cat.astype("<f4") @ a_cat.astype("<f4"))
        assert np.allclose(lhs, rhs, rtol=1e-5, atol=1e-5)


def test_cli_main_prints_summary_line(tmp_path, capsys):
    rng = np.random.default_rng(1)
    first_dir = tmp_path / "a1"
    second_dir = tmp_path / "a2"
    out_dir = tmp_path / "combined"

    _write_adapter(first_dir, _make_config(), _make_f32_tensors(rng, r=2))
    _write_adapter(second_dir, _make_config(), _make_f32_tensors(rng, r=2))

    main(["--first", str(first_dir), "--second", str(second_dir), "--out", str(out_dir)])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [f"tensors=4 r=4 lora_alpha=8 out={out_dir}"]
    assert (out_dir / ADAPTER_CONFIG_NAME).is_file()
    assert (out_dir / ADAPTER_WEIGHTS_NAME).is_file()


@pytest.mark.parametrize(
    "which,overrides,expected_field",
    [
        ("first", {"peft_type": "IA3"}, "peft_type"),
        ("second", {"peft_type": "ADALORA"}, "peft_type"),
        ("second", {"target_modules": r".*\.k_proj$"}, "target_modules"),
        ("second", {"target_modules": ["q_proj", "up_proj"]}, "target_modules"),
        ("second", {"r": 3, "lora_alpha": 4}, "scaling"),
        ("second", {"lora_alpha": 8}, "lora_alpha"),
        ("first", {"use_rslora": True}, "use_rslora"),
        ("second", {"use_dora": True}, "use_dora"),
        ("first", {"modules_to_save": ["lm_head"]}, "modules_to_save"),
        ("second", {"rank_pattern": {"q_proj": 4}}, "rank_pattern"),
        ("first", {"alpha_pattern": {"q_proj": 8}}, "alpha_pattern"),
        ("first", {"bias": "all"}, "bias"),
        ("second", {"bias": "lora_only"}, "bias"),
    ],
)
def test_refuse_invalid_configs(tmp_path, which, overrides, expected_field):
    rng = np.random.default_rng(0)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    out_dir = tmp_path / "out"

    cfg1 = _make_config(**(overrides if which == "first" else {}))
    cfg2 = _make_config(**(overrides if which == "second" else {}))
    _write_adapter(first_dir, cfg1, _make_f32_tensors(rng, r=cfg1["r"]))
    _write_adapter(second_dir, cfg2, _make_f32_tensors(rng, r=cfg2["r"]))

    with pytest.raises(ValueError, match=expected_field):
        concat_adapters(first_dir, second_dir, out_dir)
    assert not out_dir.exists()


def test_refuse_tensor_and_safetensors_errors(tmp_path):
    rng = np.random.default_rng(3)

    # 1. Mismatched tensor keys between first and second.
    d1, d2 = tmp_path / "k1", tmp_path / "k2"
    t1 = _make_f32_tensors(rng, r=2)
    t2 = dict(t1)
    t2["extra.lora_A.weight"] = ("F32", np.zeros((2, 5), dtype="<f4"))
    t2["extra.lora_B.weight"] = ("F32", np.zeros((4, 2), dtype="<f4"))
    _write_adapter(d1, _make_config(), t1)
    _write_adapter(d2, _make_config(), t2)
    with pytest.raises(ValueError, match=r"extra\.lora_A\.weight"):
        concat_adapters(d1, d2, tmp_path / "out_keys")

    # 2. Unexpected key suffix in both adapters.
    d1, d2 = tmp_path / "badkey1", tmp_path / "badkey2"
    t_bad = dict(t1)
    t_bad["base_model.model.q_proj.bias"] = ("F32", np.zeros((4,), dtype="<f4"))
    _write_adapter(d1, _make_config(), t_bad)
    _write_adapter(d2, _make_config(), t_bad)
    with pytest.raises(ValueError, match=r"base_model\.model\.q_proj\.bias"):
        concat_adapters(d1, d2, tmp_path / "out_badkey")

    # 3. Unpaired lora_A.weight without lora_B.weight.
    d1, d2 = tmp_path / "unpaired1", tmp_path / "unpaired2"
    t_unpaired = {"only_a.lora_A.weight": ("F32", np.zeros((2, 5), dtype="<f4"))}
    _write_adapter(d1, _make_config(), t_unpaired)
    _write_adapter(d2, _make_config(), t_unpaired)
    with pytest.raises(ValueError, match=r"only_a\.lora_A\.weight"):
        concat_adapters(d1, d2, tmp_path / "out_unpaired")

    # 4. Unsupported safetensors dtype (F64).
    d1, d2 = tmp_path / "f64_1", tmp_path / "f64_2"
    d1.mkdir()
    d2.mkdir()
    (d1 / ADAPTER_CONFIG_NAME).write_text(json.dumps(_make_config()), encoding="utf-8")
    (d2 / ADAPTER_CONFIG_NAME).write_text(json.dumps(_make_config()), encoding="utf-8")
    f64_raw = _pack_raw_safetensors(
        {
            "m.lora_A.weight": ("F64", [2, 5], np.zeros((2, 5), dtype="<f8").tobytes()),
            "m.lora_B.weight": ("F64", [4, 2], np.zeros((4, 2), dtype="<f8").tobytes()),
        }
    )
    (d1 / ADAPTER_WEIGHTS_NAME).write_bytes(f64_raw)
    (d2 / ADAPTER_WEIGHTS_NAME).write_bytes(f64_raw)
    with pytest.raises(ValueError, match="F64"):
        concat_adapters(d1, d2, tmp_path / "out_f64")

    # 5. Mismatched dtypes across first and second for same key.
    d1, d2 = tmp_path / "dt1", tmp_path / "dt2"
    _write_adapter(d1, _make_config(), t1)
    t_bf16 = {
        k: ("BF16", _f32_to_bf16_u16(arr))
        for k, (_, arr) in t1.items()
    }
    _write_adapter(d2, _make_config(), t_bf16)
    with pytest.raises(ValueError, match="dtype"):
        concat_adapters(d1, d2, tmp_path / "out_dt")

    # 6. Mismatched non-rank dim on lora_A.weight.
    d1, d2 = tmp_path / "dim_a1", tmp_path / "dim_a2"
    t_dim_a = dict(t1)
    a_key = f"{MODULES[0][0]}.lora_A.weight"
    t_dim_a[a_key] = ("F32", np.zeros((2, 99), dtype="<f4"))
    _write_adapter(d1, _make_config(), t1)
    _write_adapter(d2, _make_config(), t_dim_a)
    with pytest.raises(ValueError, match="non-rank dimension"):
        concat_adapters(d1, d2, tmp_path / "out_dim_a")

    # 7. Mismatched non-rank dim on lora_B.weight.
    d1, d2 = tmp_path / "dim_b1", tmp_path / "dim_b2"
    t_dim_b = dict(t1)
    b_key = f"{MODULES[0][0]}.lora_B.weight"
    t_dim_b[b_key] = ("F32", np.zeros((99, 2), dtype="<f4"))
    _write_adapter(d1, _make_config(), t1)
    _write_adapter(d2, _make_config(), t_dim_b)
    with pytest.raises(ValueError, match="non-rank dimension"):
        concat_adapters(d1, d2, tmp_path / "out_dim_b")

    # 8. Rank dim disagrees with adapter_config.json r.
    d1, d2 = tmp_path / "rank1", tmp_path / "rank2"
    _write_adapter(d1, _make_config(r=2, lora_alpha=4), _make_f32_tensors(rng, r=3))
    _write_adapter(d2, _make_config(r=2, lora_alpha=4), _make_f32_tensors(rng, r=2))
    with pytest.raises(ValueError, match="rank dimension"):
        concat_adapters(d1, d2, tmp_path / "out_rank")


def test_out_dir_refusal_and_empty_dir_allowed(tmp_path):
    rng = np.random.default_rng(5)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    _write_adapter(first_dir, _make_config(), _make_f32_tensors(rng, r=2))
    _write_adapter(second_dir, _make_config(), _make_f32_tensors(rng, r=2))

    # Non-empty out_dir is refused and left untouched.
    non_empty = tmp_path / "non_empty"
    non_empty.mkdir()
    marker = non_empty / "keep.txt"
    marker.write_text("do not overwrite", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        concat_adapters(first_dir, second_dir, non_empty)
    assert marker.read_text(encoding="utf-8") == "do not overwrite"
    assert not (non_empty / ADAPTER_CONFIG_NAME).exists()

    # Existing regular file at out_dir is refused.
    as_file = tmp_path / "as_file"
    as_file.write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        concat_adapters(first_dir, second_dir, as_file)

    # Pre-existing empty directory is allowed.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    report = concat_adapters(first_dir, second_dir, empty_dir)
    assert report["r"] == 4
    assert (empty_dir / ADAPTER_WEIGHTS_NAME).is_file()
