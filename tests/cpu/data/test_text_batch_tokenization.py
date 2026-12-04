#!/usr/bin/env python
"""The batched text bake (:func:`build_text_batch_processor`) emits the rows of the per-row processor bit for bit, and
:func:`tokenize_dataset` takes it only where the Rust tokenizer encodes as the wrapper's call does, and encodes it with
gigatoken only where gigatoken does too."""

import copy
import importlib.metadata
import logging
import unicodedata
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from datasets import Dataset, Features
from datasets.features import Json
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import PreTokenizer
from transformers import PreTrainedTokenizerFast
from transformers.tokenization_utils_base import TruncationStrategy

from halo.data.pipeline import text_rows
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import build_rejection_row, is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import (
    _batch_encoding_refusal,
    _map_arrow_batches,
    find_text_bake_gigatoken,
    tokenize_dataset,
)
from halo.model_loading.tokenizer_backend import build_equivalence_probes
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

# gigatoken 0.9.0 encodes these apart from the wrapper on Qwen3: a doubled Unicode 16.0 letter, and a Unicode 16.0
# letter before a combining dot above, which gigatoken composes.
_UNICODE_16_TEXTS = ["x\U000113c2\U000113c2y", "x\U000105d2\N{COMBINING DOT ABOVE}y"]


def _batch(texts: list, text_type: pa.DataType | None = None) -> pa.Table:
    """The Arrow batch a map of an ``arrow``-formatted dataset hands the processor, a ``string`` column by default."""
    return pa.table({"text": pa.array(texts, text_type or pa.string())})


def _config(num_proc: int = 2) -> PreprocessingConfig:
    return PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, pack_sequences=False, num_proc=num_proc
    )


def _encoder_kwargs(tokenizer, encoder: str) -> dict:
    """The batch processor's encoder argument; gigatoken skips the test where it is not installed."""
    if encoder == "encode_batch_fast":
        return {}
    return {"gigatoken_tokenizer": pytest.importorskip("gigatoken").Tokenizer(tokenizer)}


def _appending_123(method):
    """``method`` with id 123 appended to the ids of the encoding it returns."""

    def appending(*args, **kwargs):
        encoding = method(*args, **kwargs)
        encoding["input_ids"] = [*encoding["input_ids"], 123]
        return encoding

    return appending


def _overriding(tokenizer, method: str):
    """A copy of ``tokenizer`` whose ``method`` of the fast tokenizer's call changes the ids it returns: on a subclass,
    or bound on the copy for ``"instance"``."""
    custom = copy.deepcopy(tokenizer)
    base = type(tokenizer)
    if method == "instance":
        custom._encode_plus = _appending_123(custom._encode_plus)
        return custom
    if method == "_convert_encoding":

        def override(self, *args, **kwargs):
            encoding_dict, encodings = base._convert_encoding(self, *args, **kwargs)
            return {**encoding_dict, "input_ids": [[*ids, 123] for ids in encoding_dict["input_ids"]]}, encodings

    elif method == "_get_padding_truncation_strategies":

        def override(self, *args, **kwargs):
            padding, _, _, rest = base._get_padding_truncation_strategies(self, *args, **kwargs)
            return padding, TruncationStrategy.LONGEST_FIRST, 2, rest

    elif method == "set_truncation_and_padding":

        def override(self, **kwargs):
            base.set_truncation_and_padding(
                self, **kwargs | {"truncation_strategy": TruncationStrategy.LONGEST_FIRST, "max_length": 2}
            )

    elif method == "_switch_to_input_mode":  # the fast tokenizer has none; the call runs a subclass's

        def override(self):
            self.split_special_tokens = True

    else:
        override = _appending_123(getattr(base, method))
    custom.__class__ = type(f"Overrides{method}", (base,), {method: override})
    return custom


class _WholeText:
    """A custom Python pre-tokenizer, which a Rust tokenizer runs and cannot serialize."""

    def pre_tokenize(self, pretokenized) -> None:
        pass


class _WrapperIdsGigatoken:
    """A stand-in for gigatoken's tokenizer returning the wrapper's ids, one more for ``token`` where given."""

    def __init__(self, tokenizer, token: str | None = None):
        self._tokenizer = tokenizer
        self._wrong_id = tokenizer.convert_tokens_to_ids(token) if token else None

    def encode_batch(self, texts, parallel=None):
        rows = self._tokenizer(text_rows.ak.to_list(texts), add_special_tokens=False)["input_ids"]
        return text_rows.ak.Array([[i + (i == self._wrong_id) for i in row] for row in rows])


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
        monkeypatch.setattr(tokenization, "gigatoken", None)
    gigatoken_batches = []
    encode_with_gigatoken = text_rows.encode_text_rows_gigatoken
    for module in (text_rows, tokenization):
        monkeypatch.setattr(
            module,
            "encode_text_rows_gigatoken",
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
    # The equivalence probes go through the bake's own gigatoken call first.
    encoded = len(dataset) + len(build_equivalence_probes(tokenizer)) if gigatoken_installed else 0
    assert sum(map(len, gigatoken_batches)) == encoded, "gigatoken encodes it all"


@pytest.mark.parametrize("gigatoken_installed", [True, False])
def test_a_json_text_column_bakes_its_decoded_strings(tokenizer, monkeypatch, gigatoken_installed):
    """A ``Json`` column decodes in Python, not from its Arrow storage (the JSON text), so the bake reads the rows
    the row map reads: the strings, with quotes and escapes decoded."""
    if gigatoken_installed:
        pytest.importorskip("gigatoken")
    else:
        monkeypatch.setattr(tokenization, "gigatoken", None)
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


def test_gigatoken_alone_diverges_on_unicode_16_text(tokenizer):
    """The guard's control: gigatoken's own call returns other ids than the wrapper on these texts."""
    gigatoken = pytest.importorskip("gigatoken")
    expected = tokenizer(_UNICODE_16_TEXTS, add_special_tokens=False)["input_ids"]
    actual = gigatoken.Tokenizer(tokenizer).encode_batch(_UNICODE_16_TEXTS).to_list()
    assert all(want != got for want, got in zip(expected, actual, strict=True)), actual


@pytest.mark.parametrize("text_type", [pa.string(), pa.large_string(), pa.string_view()])
@pytest.mark.parametrize("num_threads", [1, 3])
@pytest.mark.parametrize(("append_eos", "truncate"), [(True, True), (True, False), (False, True), (False, False)])
def test_gigatoken_bake_encodes_unicode_16_rows_as_the_wrapper(
    tokenizer, text_type, num_threads, append_eos, truncate
):
    """Rows holding a Unicode 16.0 or 17.0 code point take encode_batch_fast and the rest gigatoken, so a batch mixing
    them, in one chunk or two, bakes the wrapper's rows in their order, a guarded row over the cap and rejection rows
    included; so does a batch of guarded rows only."""
    gigatoken = pytest.importorskip("gigatoken")
    kwargs = {"max_length": _MAX_LENGTH, "append_eos": append_eos, "truncate": truncate}
    by_rust = build_text_batch_processor(tokenizer, **kwargs)
    by_gigatoken = build_text_batch_processor(
        tokenizer, num_threads=num_threads, gigatoken_tokenizer=gigatoken.Tokenizer(tokenizer), **kwargs
    )
    texts = [_UNICODE_16_TEXTS[0], *_TEXTS, _UNICODE_16_TEXTS[1], None, f"{_UNICODE_16_TEXTS[0]} " * 10, ""]
    expected = by_rust(_batch(texts))
    assert any(len(ids) > _MAX_LENGTH for ids in expected["input_ids"].to_pylist()) != truncate, "control: over cap"
    assert by_gigatoken(_batch(texts, text_type)).equals(expected)
    assert by_gigatoken({"text": texts}).equals(expected)
    two_chunks = pa.table({"text": pa.chunked_array([texts[:4], texts[4:]], text_type)})
    assert by_gigatoken(two_chunks).equals(expected)
    guarded_only = [*_UNICODE_16_TEXTS, f"{_UNICODE_16_TEXTS[0]} " * 10]
    assert by_gigatoken(_batch(guarded_only, text_type)).equals(by_rust(_batch(guarded_only)))


def test_tokenize_dataset_bakes_unicode_16_rows_as_row_by_row(tokenizer):
    """End to end on gigatoken: a corpus holding Unicode 16.0 text bakes the row map's rows."""
    pytest.importorskip("gigatoken")
    dataset = Dataset.from_dict({"text": [*_TEXTS, *_UNICODE_16_TEXTS] * 3})
    config = _config()
    assert find_text_bake_gigatoken(tokenizer, config) is not None, "control: the bake takes gigatoken"
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row for row in map(process_row, dataset) if is_valid_example(row)]
    tokenized = tokenize_dataset(dataset, tokenizer, config)
    assert tokenized[:] == {key: [row[key] for row in expected] for key in ("input_ids", "attention_mask")}


def test_a_batch_without_unicode_16_text_is_one_gigatoken_call(tokenizer, monkeypatch):
    """No Unicode 16.0 or 17.0 code point: gigatoken encodes the column as it came and encode_batch_fast nothing, also
    for older code points that share a guarded one's first two UTF-8 bytes, which the lead bytes pick and the class
    clears."""
    gigatoken = pytest.importorskip("gigatoken")
    near_misses = "".join(map(chr, (0x0C5D, 0x0CDD, 0x1ACE, 0x20C0, 0xA7CA, 0xFDC7, 0x1FAE8, 0x1F680)))
    assert all(unicodedata.category(char) != "Cn" for char in near_misses), "control: assigned by Unicode 15.0"
    batch = _batch([*_TEXTS, near_misses])
    expected = build_text_batch_processor(tokenizer, max_length=_MAX_LENGTH)(batch)
    by_gigatoken = build_text_batch_processor(
        tokenizer, max_length=_MAX_LENGTH, num_threads=3, gigatoken_tokenizer=gigatoken.Tokenizer(tokenizer)
    )
    calls, class_checked = [], []
    encode_with_gigatoken, encode_with_rust = text_rows.encode_text_rows_gigatoken, text_rows._encode_text_rows
    match_substring_regex = pc.match_substring_regex
    monkeypatch.setattr(
        text_rows, "encode_text_rows_gigatoken", lambda *args: calls.append(args[-1]) or encode_with_gigatoken(*args)
    )
    monkeypatch.setattr(
        text_rows, "_encode_text_rows", lambda *args: calls.append(args[-1]) or encode_with_rust(*args)
    )

    def spy(strings, pattern, **kwargs):
        if pattern == text_rows._UNICODE_16_17_CLASS:
            class_checked.append(strings.to_pylist())
        return match_substring_regex(strings, pattern, **kwargs)

    monkeypatch.setattr(pc, "match_substring_regex", spy)
    assert by_gigatoken(batch).equals(expected)
    assert len(calls) == 1
    assert calls[0].equals(batch["text"])
    assert len(class_checked) == 1 and near_misses in class_checked[0], "the lead bytes pick the near misses"


def test_the_guard_finds_each_unicode_16_17_code_point_and_none_beside():
    """Each guarded code point is found in text, through the byte patterns and the class, and the code points just
    outside each range are not; every code point gigatoken 0.9.0 was measured to diverge on is guarded."""
    ranges = text_rows._UNICODE_16_17
    guarded = {code_point for first, last in ranges for code_point in range(first, last + 1)}
    assert (len(ranges), len(guarded)) == (87, 9988), "DerivedAge.txt 17.0, ages 16.0 and 17.0"
    assert {0x113C2, 0x1611E, 0x16D67, *range(0x11DE0, 0x11DEA), *range(0x16FF4, 0x16FF7)} <= guarded
    code_points = sorted(guarded | {code_point for first, last in ranges for code_point in (first - 1, last + 1)})
    texts = pa.chunked_array([pa.array([f"x{chr(code_point)}y" for code_point in code_points])])
    found = text_rows._unicode_16_17_rows(texts, num_threads=3)
    assert [code_point for code_point, hit in zip(code_points, found, strict=True) if hit] == sorted(guarded)
    assert (text_rows._unicode_16_17_rows(texts.chunk(0), num_threads=1) == found).all(), "a plain array too"


@pytest.mark.parametrize("encoder", ["encode_batch_fast", "gigatoken"])
def test_the_thread_count_does_not_key_the_map_cache(tokenizer, encoder):
    """The thread count does not change the rows, so every count names one cache file; a setting that changes the
    rows renames it."""
    encoder_kwargs = _encoder_kwargs(tokenizer, encoder)
    dataset = Dataset.from_dict({"text": _TEXTS})

    def cache_name(**kwargs) -> str:
        processor = build_text_batch_processor(tokenizer, **encoder_kwargs, **kwargs)
        return map_cache_file_name("map", processor, dataset, "tokenizing train", {"batched": True})

    one_thread = cache_name(max_length=_MAX_LENGTH, num_threads=1)
    assert cache_name(max_length=_MAX_LENGTH, num_threads=3) == one_thread
    assert cache_name(max_length=_MAX_LENGTH // 2, num_threads=1) != one_thread, "control: the cap keys the cache"
    assert cache_name(max_length=_MAX_LENGTH, num_threads=1, text_field="body") != one_thread, "control: the field"


def test_the_encoder_and_its_version_key_the_processor_cache(tokenizer, monkeypatch):
    """With no ``cache_key_extras``, gigatoken's processor and encode_batch_fast's name two cache files. Another
    tokenizers version renames both, since gigatoken's bake encodes its guarded rows with encode_batch_fast, and
    another gigatoken version or other guarded ranges gigatoken's alone; a gigatoken with no dist-info keys as one of
    unknown version."""
    dataset = Dataset.from_dict({"text": _TEXTS})

    def cache_name(encoder) -> str:
        return map_cache_file_name(
            "map",
            build_text_batch_processor(tokenizer, max_length=_MAX_LENGTH, gigatoken_tokenizer=encoder),
            dataset,
            "tokenizing train",
            {"batched": True},
        )

    installed_version = importlib.metadata.version
    by_rust = cache_name(None)
    with monkeypatch.context() as patch:
        patch.setattr(
            importlib.metadata, "version", lambda name: "0.0.1" if name == "tokenizers" else installed_version(name)
        )
        assert cache_name(None) != by_rust, "another tokenizers version renames encode_batch_fast's"
    gigatoken = pytest.importorskip("gigatoken")
    by_gigatoken = gigatoken.Tokenizer(tokenizer)

    def cache_names() -> list[str]:
        return [cache_name(encoder) for encoder in (None, by_gigatoken)]

    names = cache_names()
    assert names[0] != names[1]
    with monkeypatch.context() as patch:
        patch.setattr(text_rows, "_UNICODE_16_17", text_rows._UNICODE_16_17[:-1])
        assert [new != old for new, old in zip(cache_names(), names, strict=True)] == [False, True], "the ranges"
    for package, renamed in (("tokenizers", [True, True]), ("gigatoken", [False, True])):
        with monkeypatch.context() as patch:
            patch.setattr(
                importlib.metadata,
                "version",
                lambda name, package=package: "0.0.1" if name == package else installed_version(name),
            )
            bumped = cache_names()
        assert [new != old for new, old in zip(bumped, names, strict=True)] == renamed, package

    def no_gigatoken_metadata(name: str) -> str:
        if name == "gigatoken":
            raise importlib.metadata.PackageNotFoundError(name)
        return installed_version(name)

    monkeypatch.setattr(importlib.metadata, "version", no_gigatoken_metadata)
    assert cache_names()[1] not in names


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
    monkeypatch.setattr(tokenization, "gigatoken", None)
    by_rust = bake_file(2)
    assert by_rust != by_gigatoken
    assert bake_file(3) == by_rust


@pytest.mark.parametrize(
    "method",
    [
        "__call__",
        "_get_padding_truncation_strategies",
        "_switch_to_input_mode",
        "_encode_plus",
        "set_truncation_and_padding",
        "_convert_encoding",
        "instance",
    ],
)
def test_a_tokenizer_overriding_its_call_bakes_row_by_row(tokenizer, method):
    """A tokenizer that changes the ids at any step of the fast tokenizer's call, on its class or bound on itself, is
    refused the Rust tokenizer and bakes the ids its call returns, as the row map did."""
    dataset = Dataset.from_dict({"text": _TEXTS})
    custom = _overriding(tokenizer, method)
    assert f"overrides {'_encode_plus' if method == 'instance' else method}" in _batch_encoding_refusal(custom)

    def bake_by_row(bake_tokenizer) -> list[list[int]]:
        process_row = build_text_row_processor(bake_tokenizer, max_length=_MAX_LENGTH)
        return [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]

    expected = bake_by_row(custom)
    assert expected != bake_by_row(tokenizer), "control: the override changes the ids"
    assert tokenize_dataset(dataset, custom, _config(num_proc=1))["input_ids"] == expected


@pytest.mark.parametrize("encoder", ["encode_batch_fast", "gigatoken"])
def test_a_batch_without_the_text_column_is_rejection_rows(tokenizer, encoder):
    """A batch without ``text_field``, Arrow or Python, is a rejection row per row, as the row processor makes each."""
    process_batch = build_text_batch_processor(
        tokenizer, max_length=_MAX_LENGTH, **_encoder_kwargs(tokenizer, encoder)
    )
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    texts = ["one", "two", ""]
    expected = [process_row({"body": text}) for text in texts]
    assert expected == [build_rejection_row()] * len(texts), "control: the row processor rejects every row"
    assert process_batch(pa.table({"body": texts})).to_pylist() == expected
    assert process_batch({"body": texts}).to_pylist() == expected


def test_a_split_without_the_text_column_fails_as_row_by_row(tokenizer):
    """No ``text_field`` column: the batched bake rejects every row, as the row map does, and the split is refused,
    not a KeyError."""
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=_MAX_LENGTH, num_proc=1)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"body": ["one", "two"]}), tokenizer, config)


def test_the_bake_encodes_with_gigatoken_only_where_it_matches(tokenizer, monkeypatch, caplog):
    """Off, missing, refusing the tokenizer or diverging on a probe, gigatoken is passed over with the reason logged,
    and a diverging encoder never reaches the rows."""
    gigatoken = pytest.importorskip("gigatoken")
    caplog.set_level(logging.INFO, logger=tokenization.__name__)
    config = _config()

    def refusal(bake_tokenizer) -> str:
        caplog.clear()
        assert find_text_bake_gigatoken(bake_tokenizer, config) is None
        return caplog.records[-1].getMessage()

    assert find_text_bake_gigatoken(tokenizer, config) is not None, "control: gigatoken matches this tokenizer"
    with monkeypatch.context() as patch:
        patch.setenv("HALO_TEXT_BAKE_GIGATOKEN", "0")
        assert "HALO_TEXT_BAKE_GIGATOKEN is off" in refusal(tokenizer)
    with monkeypatch.context() as patch:
        patch.setattr(tokenization, "gigatoken", None)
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
    caplog.set_level(logging.INFO, logger=tokenization.__name__)

    def probe_failed(*args, **kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(gigatoken.Tokenizer, "encode_batch", probe_failed)
    config = _config()
    assert find_text_bake_gigatoken(tokenizer, config) is None
    assert "it fails on the probes (RuntimeError: probe failed)" in caplog.records[-1].getMessage()
    dataset = Dataset.from_dict({"text": _TEXTS * 5})
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == expected


@pytest.mark.parametrize("fault", ["raises", "differs"])
def test_gigatoken_faulting_only_on_the_bake_call_is_passed_over(tokenizer, monkeypatch, caplog, fault):
    """The probes run the bake's own gigatoken call (an awkward view of the Arrow text, its thread choice and its
    offsets), so an encoder right on a list of strings and wrong on that call is passed over before the map starts."""
    gigatoken = pytest.importorskip("gigatoken")
    caplog.set_level(logging.INFO, logger=tokenization.__name__)
    encode_batch = gigatoken.Tokenizer.encode_batch

    def right_on_lists_only(self, texts, *args, **kwargs):
        encoded = encode_batch(self, texts, *args, **kwargs)
        if isinstance(texts, list):
            return encoded
        if fault == "raises":
            raise TypeError("no Arrow input")
        return encoded + 1

    monkeypatch.setattr(gigatoken.Tokenizer, "encode_batch", right_on_lists_only)
    probes = build_equivalence_probes(tokenizer)
    expected_probes = tokenizer(probes, add_special_tokens=False)["input_ids"]
    assert gigatoken.Tokenizer(tokenizer).encode_batch(probes).to_list() == expected_probes, "control: right on lists"
    config = _config()
    assert find_text_bake_gigatoken(tokenizer, config) is None
    reason = "it fails on the probes (TypeError: no Arrow input)" if fault == "raises" else "it diverges on probe"
    assert reason in caplog.records[-1].getMessage()
    dataset = Dataset.from_dict({"text": _TEXTS * 5})
    process_row = build_text_row_processor(tokenizer, max_length=_MAX_LENGTH)
    expected = [row["input_ids"] for row in map(process_row, dataset) if is_valid_example(row)]
    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == expected


def test_an_error_of_the_wrapper_on_the_probes_raises(tokenizer, monkeypatch):
    """Only gigatoken's own errors pass it over: the HF tokenizer raising on the probes raises, not logged as a
    gigatoken refusal."""
    monkeypatch.setattr(tokenization, "gigatoken", SimpleNamespace(Tokenizer=lambda _: object()))

    def broken_call(self, *args, **kwargs):
        raise RuntimeError("the wrapper is broken")

    custom = copy.deepcopy(tokenizer)
    custom.__class__ = type("RaisesAtCall", (type(tokenizer),), {"__call__": broken_call})
    with pytest.raises(RuntimeError, match="the wrapper is broken"):
        find_text_bake_gigatoken(custom, _config())


def test_the_probes_reach_gigatoken_past_the_unicode_16_guard(tokenizer, monkeypatch, caplog):
    """The probes skip the bake's Unicode 16.0/17.0 guard: a gigatoken one id off on ``<|endoftext|>`` is refused,
    though the one probe holding that token also holds a Unicode 16.0 special token."""
    pytest.importorskip("awkward")
    caplog.set_level(logging.INFO, logger=tokenization.__name__)
    custom = copy.deepcopy(tokenizer)
    custom.add_special_tokens({"additional_special_tokens": ["<|\U000113c2|>"]})
    holding = [text for text in build_equivalence_probes(custom) if "<|endoftext|>" in text]
    assert len(holding) == 1 and "\U000113c2" in holding[0], "control: one probe holds both"
    monkeypatch.setattr(
        tokenization, "gigatoken", SimpleNamespace(Tokenizer=lambda hf: _WrapperIdsGigatoken(hf, "<|endoftext|>"))
    )
    assert find_text_bake_gigatoken(custom, _config()) is None
    assert f"it diverges on probe {holding[0][:60]!r}" in caplog.records[-1].getMessage()


def test_an_empty_probe_is_skipped(tokenizer, monkeypatch):
    """A chat template rendering nothing is an empty probe, a rejection row on the bake's call: it is skipped, not
    read as a divergence."""
    pytest.importorskip("awkward")
    custom = copy.deepcopy(tokenizer)
    custom.chat_template = "{{ '' }}"
    assert "" in build_equivalence_probes(custom), "control: an empty probe"
    monkeypatch.setattr(tokenization, "gigatoken", SimpleNamespace(Tokenizer=_WrapperIdsGigatoken))
    assert find_text_bake_gigatoken(custom, _config()) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
