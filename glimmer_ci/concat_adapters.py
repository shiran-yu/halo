"""Stack two sequential PEFT LoRA adapters into one adapter on the original base model.

When adapter 2 was trained on the base model with adapter 1 already merged and both use the
same LoRA scaling s = lora_alpha / r, concatenating the low-rank factors is exact:

  W0 + s * B1 @ A1 + s * B2 @ A2 == W0 + s * [B1 B2] @ [A1; A2]

Usage:
  PYTHONPATH=src python -m glimmer_ci.concat_adapters \
      --first /path/to/first_adapter --second /path/to/second_adapter --out /path/to/out_adapter
"""

import argparse
import copy
import fnmatch
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"

LORA_A_SUFFIX = "lora_A.weight"
LORA_B_SUFFIX = "lora_B.weight"

EXCLUDED_FILE_PATTERNS = ("*.pt", "trainer_state.json", "README.md", "adapter_*")

SAFETENSORS_DTYPES = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
}

_NP_KIND_SIZE_TO_SAFETENSORS = {
    ("f", 4): "F32",
    ("f", 2): "F16",
    ("u", 2): "BF16",
}


# ---------------------------------------------------------------- safetensors I/O (numpy only)

def read_safetensors(path):
    """Parse a safetensors file into ({key: (dtype_str, ndarray)}, metadata_or_none)."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"safetensors file {path} is shorter than 8 bytes")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(f"invalid safetensors header length {header_len} in {path}")
    try:
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header in {path} must be a JSON object")

    metadata = None
    if "__metadata__" in header:
        raw_meta = header["__metadata__"]
        if raw_meta is not None:
            if not isinstance(raw_meta, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
            ):
                raise ValueError(f"invalid __metadata__ in {path}")
            metadata = dict(raw_meta)

    data_start = 8 + header_len
    data_len = len(raw) - data_start
    tensors = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"invalid header entry for {key!r} in {path}")
        dtype_name = info.get("dtype")
        if dtype_name not in SAFETENSORS_DTYPES:
            raise ValueError(f"unsupported safetensors dtype {dtype_name!r} for {key!r} in {path}")
        shape = info.get("shape")
        if not isinstance(shape, list) or not all(
            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
        ):
            raise ValueError(f"invalid shape {shape!r} for {key!r} in {path}")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(off, int) and not isinstance(off, bool) for off in offsets)
        ):
            raise ValueError(f"invalid data_offsets {offsets!r} for {key!r} in {path}")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"out-of-bounds data_offsets {offsets!r} for {key!r} in {path}")

        np_dtype = SAFETENSORS_DTYPES[dtype_name]
        n_elems = math.prod(shape)
        expected_bytes = n_elems * np_dtype.itemsize
        if end - start != expected_bytes:
            raise ValueError(
                f"byte length mismatch for {key!r} in {path}: "
                f"offsets give {end - start}, shape {shape} of {dtype_name} requires {expected_bytes}"
            )
        arr = np.frombuffer(raw, dtype=np_dtype, count=n_elems, offset=data_start + start).reshape(shape).copy()
        tensors[key] = (dtype_name, arr)

    return tensors, metadata


def _coerce_tensor_entry(key, value):
    if isinstance(value, tuple) and len(value) == 2:
        dtype_name, arr = value
        if dtype_name not in SAFETENSORS_DTYPES:
            raise ValueError(f"unsupported safetensors dtype {dtype_name!r} for {key!r}")
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"expected numpy ndarray for {key!r}")
        expected = SAFETENSORS_DTYPES[dtype_name]
        if arr.dtype.kind != expected.kind or arr.dtype.itemsize != expected.itemsize:
            raise ValueError(f"array dtype {arr.dtype} does not match declared {dtype_name!r} for {key!r}")
        return dtype_name, np.ascontiguousarray(arr, dtype=expected)

    if isinstance(value, np.ndarray):
        dtype_name = _NP_KIND_SIZE_TO_SAFETENSORS.get((value.dtype.kind, value.dtype.itemsize))
        if dtype_name is None:
            raise ValueError(f"unsupported numpy dtype {value.dtype} for {key!r}")
        return dtype_name, np.ascontiguousarray(value, dtype=SAFETENSORS_DTYPES[dtype_name])

    raise ValueError(f"expected (dtype_str, ndarray) or ndarray for {key!r}")


def write_safetensors(path, tensors, metadata=None):
    """Write sorted, contiguous tensors to a safetensors file with an 8-byte space-padded header."""
    header = {}
    if metadata is not None:
        if not isinstance(metadata, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
        ):
            raise ValueError("__metadata__ must be a dict of string keys and values")
        header["__metadata__"] = dict(metadata)

    chunks = []
    offset = 0
    for key in sorted(tensors.keys()):
        dtype_name, arr = _coerce_tensor_entry(key, tensors[key])
        raw_bytes = arr.tobytes(order="C")
        end = offset + len(raw_bytes)
        header[key] = {
            "dtype": dtype_name,
            "shape": [int(dim) for dim in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


# ---------------------------------------------------------------- adapter validation and stacking

def _read_adapter_config(adapter_dir):
    config_path = Path(adapter_dir) / ADAPTER_CONFIG_NAME
    with open(config_path, encoding="utf-8") as handle:
        cfg = json.load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"expected JSON object in {config_path}")
    return cfg


def _normalize_target_modules(cfg, label):
    target_modules = cfg.get("target_modules")
    if isinstance(target_modules, str):
        if not target_modules:
            raise ValueError(f"target_modules must be non-empty in {label} adapter")
        return ("str", target_modules)
    if (
        isinstance(target_modules, list)
        and target_modules
        and all(isinstance(name, str) and name for name in target_modules)
    ):
        return ("list", frozenset(target_modules))
    raise ValueError(
        f"target_modules must be a non-empty string or list of strings in {label} adapter, got {target_modules!r}"
    )


def _validate_configs(cfg1, cfg2):
    for label, cfg in (("first", cfg1), ("second", cfg2)):
        if cfg.get("peft_type") != "LORA":
            raise ValueError(f"peft_type must be 'LORA' in {label} adapter, got {cfg.get('peft_type')!r}")

    if _normalize_target_modules(cfg1, "first") != _normalize_target_modules(cfg2, "second"):
        raise ValueError(
            f"target_modules must be equal across adapters: "
            f"{cfg1.get('target_modules')!r} vs {cfg2.get('target_modules')!r}"
        )

    for label, cfg in (("first", cfg1), ("second", cfg2)):
        r_val = cfg.get("r")
        if not isinstance(r_val, int) or isinstance(r_val, bool) or r_val <= 0:
            raise ValueError(f"r must be a positive int in {label} adapter, got {r_val!r}")
        alpha_val = cfg.get("lora_alpha")
        if (
            not isinstance(alpha_val, (int, float))
            or isinstance(alpha_val, bool)
            or not math.isfinite(alpha_val)
            or alpha_val <= 0
        ):
            raise ValueError(f"lora_alpha must be a positive finite number in {label} adapter, got {alpha_val!r}")

    r1, r2 = cfg1["r"], cfg2["r"]
    alpha1, alpha2 = cfg1["lora_alpha"], cfg2["lora_alpha"]
    scaling1 = alpha1 / r1
    scaling2 = alpha2 / r2
    if isinstance(alpha1, int) and isinstance(alpha2, int):
        same_scaling = (alpha1 * r2 == alpha2 * r1)
    else:
        same_scaling = math.isclose(scaling1, scaling2, rel_tol=1e-9, abs_tol=0.0)
    if not same_scaling:
        raise ValueError(
            f"scaling (lora_alpha / r) must be equal across adapters: "
            f"{alpha1}/{r1} ({scaling1}) vs {alpha2}/{r2} ({scaling2})"
        )

    for label, cfg in (("first", cfg1), ("second", cfg2)):
        if cfg.get("use_rslora", False) is not False:
            raise ValueError(f"use_rslora must be false in {label} adapter, got {cfg.get('use_rslora')!r}")
        if cfg.get("use_dora", False) is not False:
            raise ValueError(f"use_dora must be false in {label} adapter, got {cfg.get('use_dora')!r}")
        if cfg.get("modules_to_save", None) is not None:
            raise ValueError(f"modules_to_save must be null in {label} adapter, got {cfg.get('modules_to_save')!r}")
        for pattern_field in ("rank_pattern", "alpha_pattern"):
            pattern_val = cfg.get(pattern_field)
            if pattern_val is not None and (not isinstance(pattern_val, (dict, list)) or len(pattern_val) != 0):
                raise ValueError(f"{pattern_field} must be empty in {label} adapter, got {pattern_val!r}")
        if cfg.get("bias", "none") != "none":
            raise ValueError(f"bias must be 'none' in {label} adapter, got {cfg.get('bias')!r}")

    r_out = r1 + r2
    if isinstance(alpha1, int) and isinstance(alpha2, int):
        alpha_out = alpha1 + alpha2
    else:
        alpha_out = scaling1 * r_out
    return r1, r2, r_out, alpha_out


def _concat_tensors(tensors1, tensors2, r1, r2):
    keys1 = set(tensors1.keys())
    keys2 = set(tensors2.keys())
    if keys1 != keys2:
        diff = sorted(keys1 ^ keys2)
        raise ValueError(f"safetensors tensor keys differ between adapters: {', '.join(diff)}")
    if not keys1:
        raise ValueError("adapter_model.safetensors contains no tensors")

    sorted_keys = sorted(keys1)
    for key in sorted_keys:
        if not (key.endswith(LORA_A_SUFFIX) or key.endswith(LORA_B_SUFFIX)):
            raise ValueError(
                f"unexpected tensor key {key!r}: every key must end in {LORA_A_SUFFIX!r} or {LORA_B_SUFFIX!r}"
            )

    for key in sorted_keys:
        if key.endswith(LORA_A_SUFFIX):
            partner = key[: -len(LORA_A_SUFFIX)] + LORA_B_SUFFIX
        else:
            partner = key[: -len(LORA_B_SUFFIX)] + LORA_A_SUFFIX
        if partner not in keys1:
            raise ValueError(f"unpaired LoRA tensor key {key!r}: missing {partner!r}")

    combined = {}
    for key in sorted_keys:
        dtype1, arr1 = tensors1[key]
        dtype2, arr2 = tensors2[key]
        if dtype1 != dtype2:
            raise ValueError(f"mismatched dtype for {key!r}: {dtype1} vs {dtype2}")
        if arr1.ndim != 2 or arr2.ndim != 2:
            raise ValueError(f"expected 2D tensors for {key!r}, got shapes {arr1.shape} and {arr2.shape}")

        if key.endswith(LORA_A_SUFFIX):
            if arr1.shape[0] != r1 or arr2.shape[0] != r2:
                raise ValueError(
                    f"rank dimension mismatch for {key!r}: expected ({r1}, in) and ({r2}, in), "
                    f"got {arr1.shape} and {arr2.shape}"
                )
            if arr1.shape[1] != arr2.shape[1] or arr1.shape[1] <= 0:
                raise ValueError(f"mismatched non-rank dimension for {key!r}: {arr1.shape} vs {arr2.shape}")
            cat = np.concatenate([arr1, arr2], axis=0)
        else:
            if arr1.shape[1] != r1 or arr2.shape[1] != r2:
                raise ValueError(
                    f"rank dimension mismatch for {key!r}: expected (out, {r1}) and (out, {r2}), "
                    f"got {arr1.shape} and {arr2.shape}"
                )
            if arr1.shape[0] != arr2.shape[0] or arr1.shape[0] <= 0:
                raise ValueError(f"mismatched non-rank dimension for {key!r}: {arr1.shape} vs {arr2.shape}")
            cat = np.concatenate([arr1, arr2], axis=1)

        combined[key] = (dtype1, cat)

    return combined


def _check_out_dir(out_path):
    if out_path.exists() or out_path.is_symlink():
        if not out_path.is_dir():
            raise ValueError(f"out_dir {out_path} exists and is not a directory")
        if any(out_path.iterdir()):
            raise ValueError(f"out_dir {out_path} already exists and is not empty")


def _should_skip_extra_file(name):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in EXCLUDED_FILE_PATTERNS)


def summary_line(report):
    return (
        f"tensors={report['tensors']} r={report['r']} "
        f"lora_alpha={report['lora_alpha']} out={report['out']}"
    )


def concat_adapters(first_dir, second_dir, out_dir):
    """Stack two sequential PEFT LoRA adapters into out_dir and return a summary dict."""
    first_path = Path(first_dir)
    second_path = Path(second_dir)
    out_path = Path(out_dir)

    _check_out_dir(out_path)

    cfg1 = _read_adapter_config(first_path)
    cfg2 = _read_adapter_config(second_path)
    r1, r2, r_out, alpha_out = _validate_configs(cfg1, cfg2)

    tensors1, metadata1 = read_safetensors(first_path / ADAPTER_WEIGHTS_NAME)
    tensors2, _ = read_safetensors(second_path / ADAPTER_WEIGHTS_NAME)
    combined_tensors = _concat_tensors(tensors1, tensors2, r1, r2)

    out_path.mkdir(parents=True, exist_ok=True)
    write_safetensors(out_path / ADAPTER_WEIGHTS_NAME, combined_tensors, metadata=metadata1)

    out_cfg = copy.deepcopy(cfg1)
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = alpha_out
    (out_path / ADAPTER_CONFIG_NAME).write_text(
        json.dumps(out_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    for entry in sorted(first_path.iterdir(), key=lambda item: item.name):
        if entry.is_file() and not _should_skip_extra_file(entry.name):
            shutil.copy2(entry, out_path / entry.name)

    report = {
        "tensors": len(combined_tensors),
        "r": r_out,
        "lora_alpha": alpha_out,
        "out": str(out_path),
    }
    print(summary_line(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stack two sequential PEFT LoRA adapters into a single LoRA adapter."
    )
    parser.add_argument("--first", required=True, help="first PEFT LoRA adapter directory")
    parser.add_argument("--second", required=True, help="second PEFT LoRA adapter directory")
    parser.add_argument("--out", required=True, help="output directory for combined adapter")
    args = parser.parse_args(argv)
    concat_adapters(args.first, args.second, args.out)


if __name__ == "__main__":
    main()
