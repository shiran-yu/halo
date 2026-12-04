#!/usr/bin/env python
"""The batched text bake (:func:`build_text_batch_processor`) emits the rows of the per-row processor bit for bit, and
:func:`tokenize_dataset` takes it only where the Rust tokenizer encodes as the wrapper's call does, and encodes it with
gigatoken only where gigatoken does too."""

import copy
import logging

import pyarrow as pa
import pytest
from datasets import Dataset, Features
from datasets.features import Json
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import PreTokenizer
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import text_rows
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import _batch_encoding_refusal, _map_arrow_batches, tokenize_dataset
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import find_text_bake_gigatoken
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


def _batch(texts: list, text_type: pa.DataType | None = None) -> pa.Table:
    """The Arrow batch a map of an ``arrow``-formatted dataset hands the processor, a ``string`` column by default."""
    return pa.table({"text": pa.array(texts, text_type or pa.string())})


class _WholeText:
    """A custom Python pre-tokenizer, which a Rust tokenizer runs and cannot serialize."""

    def pre_tokenize(self, pretokenized) -> None:
        pass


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
    table = process_batch(_batch(texts))
    assert table.schema.field("input_ids").type == pa.list_(pa.int32()), table.schema
    assert table.schema.field("attention_mask").type == pa.list_(pa.int8()), table.schema
    assert table.to_pylist() == expected
    assert any(len(row["input_ids"]) > _MAX_LENGTH for row in expected) != truncate, "control: an over-length row"
    assert process_batch(_batch([])).to_pylist() == []


@pytest.mark.parametrize("gigatoken_installed", [True, False])
def test_tokenize_dataset_bakes_text_in_batches_as_row_by_row(tokenizer, monkeypatch, gigatoken_installed):
    """The batched bake, through either encoder, and the row map it replaces bake the same rows and features; a Rust
    tokenizer carrying truncation is refused the batch path, since the wrapper's call lifts it."""
    if gigatoken_installed:
        pytest.importorskip("gigatoken")
    else:
        monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    gigatoken_batches = []
    encode_with_gigatoken = text_rows._encode_text_rows_gigatoken
    monkeypatch.setattr(
        text_rows,
        "_encode_text_rows_gigatoken",
        lambda *args: gigatoken_batches.append(args[-1]) or encode_with_gigatoken(*args),
    )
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
    assert sum(map(len, gigatoken_batches)) == (len(dataset) if gigatoken_installed else 0), "gigatoken encodes it all"


@pytest.mark.parametrize("gigatoken_installed", [True, False])
def test_a_json_text_column_bakes_its_decoded_strings(tokenizer, monkeypatch, gigatoken_installed):
    """A ``Json`` column decodes in Python, not from its Arrow storage (the JSON text), so the bake reads the rows
    the row map reads: the strings, with quotes and escapes decoded."""
    if gigatoken_installed:
        pytest.importorskip("gigatoken")
    else:
        monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    texts = ['Hello "world".\nSecond line é', 12345, None, "", "plain text"]
    dataset = Dataset.from_dict({"text": texts}, features=Features({"text": Json()}))
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=2
    )
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
    assert len(expected) == 2, "control: only the two non-empty strings are text"
    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == expected


def test_the_arrow_map_hands_back_the_input_format_and_the_map_fingerprint(tokenizer):
    """The output of the map over Arrow batches gets the input's format back as a map over the input would, format
    columns included, and keeps the fingerprint the map gave it."""
    processor = build_text_batch_processor(tokenizer, max_length=_MAX_LENGTH)
    dataset = Dataset.from_dict({"id": list(range(len(_TEXTS))), "text": _TEXTS})
    dataset = dataset.with_format("torch", columns=["id"], output_all_columns=True)
    kwargs = {"batched": True, "remove_columns": ["id", "text"], "desc": "tokenizing train"}
    in_arrow = coordinated_map(dataset.with_format("arrow"), processor, **kwargs)
    tokenized = _map_arrow_batches(dataset, processor, **kwargs)
    assert in_arrow.format["type"] == "arrow", "control: the map's own output is in the arrow format"
    assert tokenized._fingerprint == in_arrow._fingerprint
    assert tokenized.format == {
        "type": "torch",
        "format_kwargs": {},
        "columns": ["attention_mask", "input_ids"],
        "output_all_columns": True,
    }


def test_invalid_utf8_raises_on_both_encoders(tokenizer):
    """A string column's bytes that are not UTF-8 raise, as decoding them to a Python string does."""
    gigatoken = pytest.importorskip("gigatoken")
    batch = pa.table({"text": pa.array([b"ok", b"\xff\xfeA"], pa.binary()).view(pa.string())})
    with pytest.raises(UnicodeDecodeError):
        build_text_batch_processor(tokenizer, max_length=_MAX_LENGTH)(batch)
    by_gigatoken = build_text_batch_processor(
        tokenizer, max_length=_MAX_LENGTH, gigatoken_tokenizer=gigatoken.Tokenizer(tokenizer)
    )
    with pytest.raises(pa.ArrowInvalid, match="Invalid UTF8"):
        by_gigatoken(batch)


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


@pytest.mark.parametrize("text_type", [pa.string(), pa.large_string(), pa.string_view()])
@pytest.mark.parametrize("max_length", [1, _MAX_LENGTH])
@pytest.mark.parametrize(("append_eos", "truncate"), [(True, True), (True, False), (False, True), (False, False)])
def test_gigatoken_bakes_the_rust_tokenizer_table(tokenizer, text_type, max_length, append_eos, truncate):
    """One gigatoken call per batch, reading the text column's Arrow buffers whatever its string type, bakes the
    threaded Rust tokenizer's table, ids and mask, rejection rows at both ends included; at ``max_length`` 1 every
    adjacent document is cut. A column that holds no strings is all rejection rows on both."""
    gigatoken = pytest.importorskip("gigatoken")
    kwargs = {"max_length": max_length, "append_eos": append_eos, "truncate": truncate}
    by_rust = build_text_batch_processor(tokenizer, num_threads=3, **kwargs)
    by_gigatoken = build_text_batch_processor(tokenizer, gigatoken_tokenizer=gigatoken.Tokenizer(tokenizer), **kwargs)
    for texts in ([None, *_TEXTS * 3, ""], [None, ""], []):
        expected = by_rust(_batch(texts))
        assert by_gigatoken(_batch(texts, text_type)).equals(expected), texts
    lengths = [len(ids) for ids in by_rust(_batch(_TEXTS))["input_ids"].to_pylist()]
    assert any(length > max_length for length in lengths) != truncate, "control: an over-length row"
    not_text = pa.table({"text": pa.array([b"bytes", None, b""], pa.binary())})
    rejected = by_rust(not_text)
    assert rejected["attention_mask"].to_pylist() == [[0]] * 3
    assert by_gigatoken(not_text).equals(rejected)


def test_the_thread_count_does_not_key_the_map_cache(tokenizer):
    """The thread count does not change the rows, so every count names one cache file; a setting that changes the
    rows renames it. The processor leaves the encoder to the caller's ``cache_key_extras``."""
    gigatoken = pytest.importorskip("gigatoken")
    dataset = Dataset.from_dict({"text": _TEXTS})

    def cache_name(**kwargs) -> str:
        processor = build_text_batch_processor(tokenizer, **kwargs)
        return map_cache_file_name("map", processor, dataset, "tokenizing train", {"batched": True})

    one_thread = cache_name(max_length=_MAX_LENGTH, num_threads=1)
    assert cache_name(max_length=_MAX_LENGTH, num_threads=3) == one_thread
    by_gigatoken = gigatoken.Tokenizer(tokenizer)
    assert cache_name(max_length=_MAX_LENGTH, num_threads=3, gigatoken_tokenizer=by_gigatoken) == one_thread
    assert cache_name(max_length=_MAX_LENGTH // 2, num_threads=1) != one_thread, "control: the cap keys the cache"
    assert cache_name(max_length=_MAX_LENGTH, num_threads=1, text_field="body") != one_thread, "control: the field"


def test_the_encoder_keys_the_bake_cache(tokenizer, monkeypatch):
    """gigatoken matches the wrapper only on the probes, so its bake and encode_batch_fast's never share a cache
    file; a bake with the same encoder and another thread count reads the first one's."""
    pytest.importorskip("gigatoken")
    dataset = Dataset.from_dict({"text": _TEXTS * 5})

    def bake_file(num_proc: int) -> str:
        config = PreprocessingConfig(
            model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=num_proc
        )
        return tokenize_dataset(dataset, tokenizer, config).cache_files[0]["filename"]

    by_gigatoken = bake_file(2)
    assert bake_file(3) == by_gigatoken, "the thread count does not key the cache"
    monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    by_rust = bake_file(2)
    assert by_rust != by_gigatoken
    assert bake_file(3) == by_rust


def test_a_tokenizer_overriding_its_call_bakes_row_by_row(tokenizer):
    """A subclass that changes the ids in its own call, at ``__call__`` or ``_encode_plus``, is refused the Rust
    tokenizer and bakes the ids its call returns, as the row map did."""
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=1
    )
    dataset = Dataset.from_dict({"text": _TEXTS})

    class AppendsAtCall(type(tokenizer)):
        def __call__(self, *args, **kwargs):
            encoding = super().__call__(*args, **kwargs)
            encoding["input_ids"] = [*encoding["input_ids"], 123]
            return encoding

    class AppendsAtEncodePlus(type(tokenizer)):
        def _encode_plus(self, *args, **kwargs):
            encoding = super()._encode_plus(*args, **kwargs)
            encoding["input_ids"] = [*encoding["input_ids"], 123]
            return encoding

    for custom_class, method in ((AppendsAtCall, "__call__"), (AppendsAtEncodePlus, "_encode_plus")):
        custom = copy.deepcopy(tokenizer)
        custom.__class__ = custom_class
        assert f"overrides {method}" in _batch_encoding_refusal(custom)
        process_row = build_text_row_processor(custom, max_length=_MAX_LENGTH)
        expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
        assert expected[0][-2:] == [123, tokenizer.eos_token_id], f"control: {method} appends its id"
        assert tokenize_dataset(dataset, custom, config)["input_ids"] == expected, method


def test_a_split_without_the_text_column_fails_as_row_by_row(tokenizer):
    """No ``text_field`` column: every row is rejected, as by the row map, and the split is refused, not a KeyError."""
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"body": ["one", "two"]}), tokenizer, config)


def test_the_bake_encodes_with_gigatoken_only_where_it_matches(tokenizer, monkeypatch, caplog):
    """Off, missing, refusing the tokenizer or diverging on a probe, gigatoken is passed over with the reason logged,
    and a diverging encoder never reaches the rows."""
    gigatoken = pytest.importorskip("gigatoken")
    caplog.set_level(logging.INFO, logger=tokenizer_backend.__name__)

    def refusal(bake_tokenizer) -> str:
        caplog.clear()
        assert find_text_bake_gigatoken(bake_tokenizer) is None
        return caplog.records[-1].getMessage()

    assert find_text_bake_gigatoken(tokenizer) is not None, "control: gigatoken matches this tokenizer"
    with monkeypatch.context() as patch:
        patch.setenv("HALO_TEXT_BAKE_GIGATOKEN", "0")
        assert "HALO_TEXT_BAKE_GIGATOKEN is off" in refusal(tokenizer)
    with monkeypatch.context() as patch:
        patch.setattr(tokenizer_backend, "gigatoken", None)
        assert "it is not installed" in refusal(tokenizer)
    word_level = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    assert "it cannot load the tokenizer (RuntimeError" in refusal(word_level)
    custom = copy.deepcopy(tokenizer)
    custom.backend_tokenizer.pre_tokenizer = PreTokenizer.custom(_WholeText())
    assert _batch_encoding_refusal(custom) is None, "control: encode_batch_fast encodes it"
    assert "it cannot load the tokenizer (Exception" in refusal(custom)
    # One past every id: the probes refuse it, so the bake keeps the Rust tokenizer's rows.
    encode_batch = gigatoken.Tokenizer.encode_batch
    monkeypatch.setattr(gigatoken.Tokenizer, "encode_batch", lambda *args, **kwargs: encode_batch(*args, **kwargs) + 1)
    assert "it diverges on probe" in refusal(tokenizer)

    dataset = Dataset.from_dict({"text": _TEXTS * 5})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=2
    )
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
    diverged = build_text_batch_processor(
        tokenizer, max_length=_MAX_LENGTH, gigatoken_tokenizer=gigatoken.Tokenizer(tokenizer)
    )
    assert diverged(_batch(_TEXTS))["input_ids"].to_pylist()[0] != expected[0], "control: it would change the rows"
    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == expected


def test_gigatoken_raising_on_the_probes_falls_back_to_the_rust_tokenizer(tokenizer, monkeypatch, caplog):
    """An error of the optional encoder on a probe is a logged refusal, and the bake encodes with encode_batch_fast."""
    gigatoken = pytest.importorskip("gigatoken")
    caplog.set_level(logging.INFO, logger=tokenizer_backend.__name__)

    def probe_failed(*args, **kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(gigatoken.Tokenizer, "encode_batch", probe_failed)
    assert find_text_bake_gigatoken(tokenizer) is None
    assert "it fails on the probes (RuntimeError: probe failed)" in caplog.records[-1].getMessage()
    dataset = Dataset.from_dict({"text": _TEXTS * 5})
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=2
    )
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
