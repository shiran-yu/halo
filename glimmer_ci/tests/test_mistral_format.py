"""Tests for writing a hub-layout Ministral-3 checkpoint in Mistral's own layout (glimmer_ci.mistral_format)."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from glimmer_ci import mistral_format

PARAMS = {"n_heads": 4, "n_kv_heads": 2, "vision_encoder": {"num_attention_heads": 2}}
HEAD_DIM = 4


def hub_permute(weight, heads):
    """The hub conversion's rotary permutation (what the released HF files hold for wq and wk)."""
    rows, cols = weight.shape
    return weight.view(heads, rows // heads // 2, 2, cols).transpose(1, 2).reshape(rows, cols)


def mistral_tensors():
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    dim, kv_dim, vision_dim = 4 * HEAD_DIM, 2 * HEAD_DIM, 2 * HEAD_DIM
    return {
        "tok_embeddings.weight": rand(10, dim), "output.weight": rand(10, dim), "norm.weight": rand(dim),
        "layers.0.attention.wq.weight": rand(dim, dim), "layers.0.attention.wk.weight": rand(kv_dim, dim),
        "layers.0.attention.wv.weight": rand(kv_dim, dim), "layers.0.attention.wo.weight": rand(dim, dim),
        "layers.0.attention_norm.weight": rand(dim), "layers.0.ffn_norm.weight": rand(dim),
        "layers.0.feed_forward.w1.weight": rand(6, dim), "layers.0.feed_forward.w2.weight": rand(dim, 6),
        "layers.0.feed_forward.w3.weight": rand(6, dim),
        "vision_encoder.ln_pre.weight": rand(vision_dim), "vision_encoder.patch_conv.weight": rand(vision_dim, 3, 2, 2),
        "vision_encoder.transformer.layers.0.attention.wq.weight": rand(vision_dim, vision_dim),
        "vision_encoder.transformer.layers.0.attention.wk.weight": rand(vision_dim, vision_dim),
        "vision_encoder.transformer.layers.0.attention.wv.weight": rand(vision_dim, vision_dim),
        "vision_encoder.transformer.layers.0.attention.wo.weight": rand(vision_dim, vision_dim),
        "vision_encoder.transformer.layers.0.attention_norm.weight": rand(vision_dim),
        "vision_encoder.transformer.layers.0.ffn_norm.weight": rand(vision_dim),
        "vision_encoder.transformer.layers.0.feed_forward.w1.weight": rand(6, vision_dim),
        "vision_encoder.transformer.layers.0.feed_forward.w2.weight": rand(vision_dim, 6),
        "vision_encoder.transformer.layers.0.feed_forward.w3.weight": rand(6, vision_dim),
        "vision_language_adapter.w_in.weight": rand(dim, vision_dim), "vision_language_adapter.w_out.weight": rand(dim, dim),
        "pre_mm_projector_norm.weight": rand(vision_dim), "patch_merger.merging_layer.weight": rand(vision_dim, 4 * vision_dim),
    }


HUB_NAMES = {
    "tok_embeddings.weight": "language_model.model.embed_tokens.weight",
    "output.weight": "language_model.lm_head.weight",
    "norm.weight": "language_model.model.norm.weight",
    "layers.0.attention.wq.weight": "language_model.model.layers.0.self_attn.q_proj.weight",
    "layers.0.attention.wk.weight": "language_model.model.layers.0.self_attn.k_proj.weight",
    "layers.0.attention.wv.weight": "language_model.model.layers.0.self_attn.v_proj.weight",
    "layers.0.attention.wo.weight": "language_model.model.layers.0.self_attn.o_proj.weight",
    "layers.0.attention_norm.weight": "language_model.model.layers.0.input_layernorm.weight",
    "layers.0.ffn_norm.weight": "language_model.model.layers.0.post_attention_layernorm.weight",
    "layers.0.feed_forward.w1.weight": "language_model.model.layers.0.mlp.gate_proj.weight",
    "layers.0.feed_forward.w2.weight": "language_model.model.layers.0.mlp.down_proj.weight",
    "layers.0.feed_forward.w3.weight": "language_model.model.layers.0.mlp.up_proj.weight",
    "vision_encoder.ln_pre.weight": "vision_tower.ln_pre.weight",
    "vision_encoder.patch_conv.weight": "vision_tower.patch_conv.weight",
    "vision_encoder.transformer.layers.0.attention.wq.weight": "vision_tower.transformer.layers.0.attention.q_proj.weight",
    "vision_encoder.transformer.layers.0.attention.wk.weight": "vision_tower.transformer.layers.0.attention.k_proj.weight",
    "vision_encoder.transformer.layers.0.attention.wv.weight": "vision_tower.transformer.layers.0.attention.v_proj.weight",
    "vision_encoder.transformer.layers.0.attention.wo.weight": "vision_tower.transformer.layers.0.attention.o_proj.weight",
    "vision_encoder.transformer.layers.0.attention_norm.weight": "vision_tower.transformer.layers.0.attention_norm.weight",
    "vision_encoder.transformer.layers.0.ffn_norm.weight": "vision_tower.transformer.layers.0.ffn_norm.weight",
    "vision_encoder.transformer.layers.0.feed_forward.w1.weight": "vision_tower.transformer.layers.0.feed_forward.gate_proj.weight",
    "vision_encoder.transformer.layers.0.feed_forward.w2.weight": "vision_tower.transformer.layers.0.feed_forward.down_proj.weight",
    "vision_encoder.transformer.layers.0.feed_forward.w3.weight": "vision_tower.transformer.layers.0.feed_forward.up_proj.weight",
    "vision_language_adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
    "vision_language_adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
    "pre_mm_projector_norm.weight": "multi_modal_projector.norm.weight",
    "patch_merger.merging_layer.weight": "multi_modal_projector.patch_merger.merging_layer.weight",
}
ROTARY_HEADS = {"layers.0.attention.wq.weight": 4, "layers.0.attention.wk.weight": 2,
                "vision_encoder.transformer.layers.0.attention.wq.weight": 2,
                "vision_encoder.transformer.layers.0.attention.wk.weight": 2}


def write_hub_checkpoint(directory, tensors):
    """Two shards and an index, as save_pretrained writes them."""
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[: len(names) // 2],
              "model-00002-of-00002.safetensors": names[len(names) // 2:]}
    for file_name, shard_names in shards.items():
        save_file({name: tensors[name] for name in shard_names}, directory / file_name)
    weight_map = {name: file_name for file_name, shard_names in shards.items() for name in shard_names}
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


@pytest.fixture
def base_files(tmp_path):
    directory = tmp_path / "base"
    directory.mkdir()
    (directory / "params.json").write_text(json.dumps(PARAMS))
    (directory / "tekken.json").write_text("{}")
    return directory


def test_writes_every_tensor_under_its_mistral_name_with_rotary_halves_interleaved(tmp_path, base_files, capsys):
    expected = mistral_tensors()
    hub = {HUB_NAMES[name]: hub_permute(tensor, ROTARY_HEADS[name]) if name in ROTARY_HEADS else tensor
           for name, tensor in expected.items()}
    model_dir, out_dir = tmp_path / "merged", tmp_path / "out"
    model_dir.mkdir()
    write_hub_checkpoint(model_dir, hub)
    for name in mistral_format.TOKENIZER_FILES:
        (model_dir / name).write_text(f"tokenizer file {name}")
    mistral_format.main(["--model", str(model_dir), "--out", str(out_dir), "--base-files", str(base_files)])
    _ = capsys.readouterr()
    with safe_open(out_dir / "consolidated.safetensors", "pt") as handle:
        assert sorted(handle.keys()) == sorted(expected)
        for name, tensor in expected.items():
            assert torch.equal(handle.get_tensor(name), tensor), name
    assert json.loads((out_dir / "params.json").read_text()) == PARAMS
    assert (out_dir / "tekken.json").read_text() == "{}"
    for name in mistral_format.TOKENIZER_FILES:
        assert (out_dir / name).read_text() == f"tokenizer file {name}"


def test_an_unknown_tensor_name_raises(tmp_path, base_files):
    model_dir = tmp_path / "merged"
    model_dir.mkdir()
    save_file({"language_model.model.layers.0.self_attn.q_norm.weight": torch.ones(4, dtype=torch.bfloat16)},
              model_dir / "model.safetensors")
    with pytest.raises(ValueError, match="q_norm"):
        mistral_format.main(["--model", str(model_dir), "--out", str(tmp_path / "out"), "--base-files",
                             str(base_files)])
