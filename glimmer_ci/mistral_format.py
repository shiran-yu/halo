"""Write a merged Ministral-3-8B checkpoint in Mistral's own layout, which vLLM 0.32 loads for this model.

Halo saves merged checkpoints in the hub layout (`model-*.safetensors`, transformers names). This writes
`consolidated.safetensors` under Mistral's names, with each q and k projection's rotary halves interleaved again, plus
the base release's `params.json` and `tekken.json` and the checkpoint's own tokenizer files. Serve the result with
`vllm serve <out> --tokenizer-mode mistral --config-format mistral --load-format mistral`.

Usage:
  python -m glimmer_ci.mistral_format --model /path/to/dpo-merged --out /path/to/dpo-mistral
"""

import argparse
import json
import shutil
import struct
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from glimmer_ci.run_eval import PINNED_REVISIONS

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
# Non-weight files of the Mistral layout; a LoRA merge leaves them as the base release has them.
BASE_FILES = ("params.json", "tekken.json")
# The checkpoint's own HF tokenizer files: glimmer_ci renders prompts through them, as training did.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
WEIGHTS_NAME = "consolidated.safetensors"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
# Hub name -> Mistral name, checked tensor by tensor against the base release's two files.
TOP_LEVEL_NAMES = {
    "language_model.lm_head.weight": "output.weight",
    "language_model.model.embed_tokens.weight": "tok_embeddings.weight",
    "language_model.model.norm.weight": "norm.weight",
    "multi_modal_projector.linear_1.weight": "vision_language_adapter.w_in.weight",
    "multi_modal_projector.linear_2.weight": "vision_language_adapter.w_out.weight",
    "multi_modal_projector.norm.weight": "pre_mm_projector_norm.weight",
    "multi_modal_projector.patch_merger.merging_layer.weight": "patch_merger.merging_layer.weight",
    "vision_tower.ln_pre.weight": "vision_encoder.ln_pre.weight",
    "vision_tower.patch_conv.weight": "vision_encoder.patch_conv.weight",
}
LAYER_NAMES = {
    "language_model.model.layers.": ("layers.", {
        "input_layernorm.weight": "attention_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attention.wq.weight",
        "self_attn.k_proj.weight": "attention.wk.weight",
        "self_attn.v_proj.weight": "attention.wv.weight",
        "self_attn.o_proj.weight": "attention.wo.weight",
        "mlp.gate_proj.weight": "feed_forward.w1.weight",
        "mlp.down_proj.weight": "feed_forward.w2.weight",
        "mlp.up_proj.weight": "feed_forward.w3.weight",
    }),
    "vision_tower.transformer.layers.": ("vision_encoder.transformer.layers.", {
        "attention_norm.weight": "attention_norm.weight",
        "ffn_norm.weight": "ffn_norm.weight",
        "attention.q_proj.weight": "attention.wq.weight",
        "attention.k_proj.weight": "attention.wk.weight",
        "attention.v_proj.weight": "attention.wv.weight",
        "attention.o_proj.weight": "attention.wo.weight",
        "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
        "feed_forward.down_proj.weight": "feed_forward.w2.weight",
        "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    }),
}


def mistral_name(hub_name):
    if hub_name in TOP_LEVEL_NAMES:
        return TOP_LEVEL_NAMES[hub_name]
    for hub_prefix, (prefix, suffixes) in LAYER_NAMES.items():
        if hub_name.startswith(hub_prefix):
            index, _, suffix = hub_name[len(hub_prefix):].partition(".")
            if index.isdigit() and suffix in suffixes:
                return f"{prefix}{index}.{suffixes[suffix]}"
    raise ValueError(f"no Mistral name for tensor {hub_name!r}: this tool knows only Ministral-3's layout")


def rotary_heads(name, params):
    """Head count of a q or k projection, whose rows the hub layout groups by rotary half; None for any other tensor."""
    heads = {"attention.wq.weight": params["n_heads"], "attention.wk.weight": params["n_kv_heads"]}
    if name.startswith("vision_encoder."):
        heads = dict.fromkeys(heads, params["vision_encoder"]["num_attention_heads"])
    return next((count for suffix, count in heads.items() if name.endswith(suffix)), None)


def interleave_rotary(weight, heads):
    """Inverse of the hub conversion's permutation: each head's two rotary halves back to interleaved pairs."""
    rows, columns = weight.shape
    return weight.view(heads, 2, rows // heads // 2, columns).transpose(1, 2).reshape(rows, columns)


def _hub_files(model_dir):
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return ["model.safetensors"]


def _copy_base_files(out_dir, base_files):
    for name in BASE_FILES:
        source = (Path(base_files) / name if base_files is not None
                  else hf_hub_download(BASE_MODEL, name, revision=PINNED_REVISIONS[BASE_MODEL]))
        shutil.copyfile(source, out_dir / name)


def write_mistral_checkpoint(model_dir, out_dir, base_files=None):
    """Stream every tensor of a hub-layout checkpoint into one consolidated file, one tensor in memory at a time."""
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_base_files(out_dir, base_files)
    params = json.loads((out_dir / "params.json").read_text())
    plan = {}
    for file_name in _hub_files(model_dir):
        with safe_open(model_dir / file_name, "pt") as handle:
            for hub_name in handle.keys():  # noqa: SIM118 (safe_open is not iterable)
                tensor_slice = handle.get_slice(hub_name)
                plan[mistral_name(hub_name)] = (file_name, hub_name, tensor_slice.get_dtype(), tensor_slice.get_shape())
    for name in TOKENIZER_FILES:
        shutil.copyfile(model_dir / name, out_dir / name)
    header, offset = {}, 0
    for name in sorted(plan):
        _, _, dtype, shape = plan[name]
        size = DTYPE_BYTES[dtype] * int(torch.Size(shape).numel())
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    interleaved = 0
    # Written under a temporary name and renamed last, so a present weights file is always complete.
    partial = out_dir / f"{WEIGHTS_NAME}.partial"
    with open(partial, "wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)) + header_bytes)
        for name in sorted(plan):
            file_name, hub_name, _, _ = plan[name]
            with safe_open(model_dir / file_name, "pt") as handle:
                tensor = handle.get_tensor(hub_name)
            heads = rotary_heads(name, params)
            if heads is not None:
                tensor = interleave_rotary(tensor, heads)
                interleaved += 1
            out.write(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    partial.replace(out_dir / WEIGHTS_NAME)
    return {"tensors": len(plan), "rotary_interleaved": interleaved, "bytes": offset, "out": str(out_dir)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, help="hub-layout checkpoint directory (a Halo merged model)")
    parser.add_argument("--out", required=True, help="output directory for the Mistral-layout checkpoint")
    parser.add_argument("--base-files", default=None,
                        help="directory holding the base release's params.json and tekken.json (default: the Hub, "
                             "at the pinned revision)")
    args = parser.parse_args(argv)
    report = write_mistral_checkpoint(args.model, args.out, args.base_files)
    print(" ".join(f"{key}={value}" for key, value in report.items()))
    return report


if __name__ == "__main__":
    main()
