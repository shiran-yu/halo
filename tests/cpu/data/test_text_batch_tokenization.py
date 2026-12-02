#!/usr/bin/env python
"""The batched text bake (:func:`build_text_batch_processor`) emits the rows of the per-row processor bit for bit, and
:func:`tokenize_dataset` takes it only where the Rust tokenizer encodes as the wrapper's call does."""

import copy

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _batch_encoding_refusal, tokenize_dataset
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_MAX_LENGTH = 24

# Every row shape the processor distinguishes: empty and non-text rows, special-token spellings, unicode, whitespace,
# and documents over max_length.
_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "",
    None,
    "   ",
    "<|im_end|> a literal turn marker, then <|endoftext|> inside raw text",
    "Ünïcodé — “quotes” and emoji 🚀🔥, 中文字符",
    "def f(x):\n\treturn x * 2  # comment\n\n",
    " ".join(f"word{i}" for i in range(80)),
    "short",
    " ".join("tokens" for _ in range(40)),
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


@pytest.mark.parametrize("num_threads", [1, 3])
@pytest.mark.parametrize(("append_eos", "truncate"), [(True, True), (True, False), (False, True), (False, False)])
def test_batch_rows_are_the_row_processor_rows(tokenizer, num_threads, append_eos, truncate):
    """Ids and masks per row, rejection rows included, in order, at the storage widths a row map infers."""
    kwargs = {"max_length": _MAX_LENGTH, "append_eos": append_eos, "truncate": truncate}
    process_row = build_text_row_processor(tokenizer, **kwargs)
    process_batch = build_text_batch_processor(tokenizer, num_threads=num_threads, **kwargs)
    texts = _TEXTS * 3
    expected = [process_row({"text": text}) for text in texts]
    table = process_batch({"text": texts})
    assert table.schema.field("input_ids").type == pa.list_(pa.int32()), table.schema
    assert table.schema.field("attention_mask").type == pa.list_(pa.int8()), table.schema
    assert table.to_pylist() == expected
    assert any(len(row["input_ids"]) > _MAX_LENGTH for row in expected) != truncate, "control: an over-length row"
    assert process_batch({"text": []}).to_pylist() == []


def test_tokenize_dataset_bakes_text_in_batches_as_row_by_row(tokenizer):
    """The batched bake and the row map it replaces bake the same rows and features; a Rust tokenizer carrying
    truncation is refused the batch path, since the wrapper's call lifts it."""
    dataset = Dataset.from_dict({"id": list(range(len(_TEXTS) * 5)), "text": _TEXTS * 5})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=2
    )
    row_tokenizer = copy.deepcopy(tokenizer)
    row_tokenizer.backend_tokenizer.enable_truncation(max_length=4)
    assert _batch_encoding_refusal(tokenizer) is None
    assert _batch_encoding_refusal(row_tokenizer) == "its Rust tokenizer truncates or pads"

    batched = tokenize_dataset(dataset, tokenizer, config)
    by_row = tokenize_dataset(dataset, row_tokenizer, config)

    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH, truncate=True)
    expected = [row for row in map(process_row, dataset) if is_valid_example(row)]
    assert len(expected) < len(dataset), "control: some rows are rejected"
    assert batched[:] == by_row[:] == {key: [row[key] for row in expected] for key in ("input_ids", "attention_mask")}
    assert batched.features == by_row.features


def test_a_changed_setting_rebakes_rather_than_reading_the_cached_rows(tokenizer):
    """Bakes of one dataset into one datasets cache: the tokenizer and every setting the rows depend on key the
    batched map's cache, so a second bake that changes one gets its own rows."""
    dataset = Dataset.from_dict({"text": _TEXTS * 5})
    settings = {"model_name_or_path": QWEN3_0_6B, "mode": "text", "max_length": _MAX_LENGTH, "num_proc": 2}
    other_eos = copy.deepcopy(tokenizer)
    other_eos.eos_token = "<|im_start|>"
    assert other_eos.eos_token_id != tokenizer.eos_token_id, "control: the copy ends documents with another token"
    tokenize_dataset(dataset, tokenizer, PreprocessingConfig(**settings, pack_sequences=False))
    for name, bake_tokenizer, change in (
        ("max_length", tokenizer, {"max_length": _MAX_LENGTH // 2, "pack_sequences": False}),
        ("append_eos", tokenizer, {"append_eos": False, "pack_sequences": False}),
        ("truncation", tokenizer, {"pack_sequences": True}),
        ("tokenizer", other_eos, {"pack_sequences": False}),
    ):
        config = PreprocessingConfig(**settings | change)
        process_row = build_text_row_processor(
            bake_tokenizer,
            max_length=config.max_length,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
        expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
        assert tokenize_dataset(dataset, bake_tokenizer, config)["input_ids"] == expected, name


def test_tokenize_dataset_refuses_a_split_the_batch_path_rejects_whole(tokenizer):
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None, ""]}), tokenizer, config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
