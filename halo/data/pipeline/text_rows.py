"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import hashlib
import importlib.metadata
import itertools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

if TYPE_CHECKING:
    import gigatoken

try:
    import awkward as ak
except ImportError:  # installed with gigatoken, the one encoder that reads it
    ak = None

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

# DerivedAge.txt 17.0, ages 16.0+: Unicode 17 in gigatoken 0.9.0's ICU, older in tokenizers 0.23.1 (unicode_parity.log)
_UNICODE_16_17 = tuple(
    (int(first, 16), int(last or first, 16))
    for first, _, last in (
        span.partition("-")
        for span in """
        88F 897 C5C CDC 1ACF-1ADD 1AE0-1AEB 1B4E-1B4F 1B7F 1C89-1C8A 20C1 2427-2429 2B96 31E4-31E5 A7CB-A7CF A7D2
        A7D4 A7DA-A7DC A7F1 FBC3-FBD2 FD90-FD91 FDC8-FDCE 105C0-105F3 10940-10959 10D40-10D65 10D69-10D85
        10D8E-10D8F 10EC2-10EC7 10ED0-10ED8 10EFA-10EFC 11380-11389 1138B 1138E 11390-113B5 113B7-113C0 113C2 113C5
        113C7-113CA 113CC-113D5 113D7-113D8 113E1-113E2 116D0-116E3 11B60-11B67 11BC0-11BE1 11BF0-11BF9 11DB0-11DDB
        11DE0-11DE9 11F5A 13460-143FA 16100-16139 16D40-16D79 16EA0-16EB8 16EBB-16ED3 16FF2-16FF6 187F8-187FF 18CFF
        18D09-18D1E 18D80-18DF2 1CC00-1CCFC 1CD00-1CEB3 1CEBA-1CED0 1CEE0-1CEF0 1E5D0-1E5FA 1E5FF 1E6C0-1E6DE
        1E6E0-1E6F5 1E6FE-1E6FF 1F6D8 1F777-1F77A 1F8B2-1F8BB 1F8C0-1F8C1 1F8D0-1F8D8 1FA54-1FA57 1FA89-1FA8A
        1FA8E-1FA8F 1FABE 1FAC6 1FAC8 1FACD 1FADC 1FADF 1FAE9-1FAEA 1FAEF 1FBCB-1FBEF 1FBFA 2B73A-2B73F 2CEA2-2CEAD
        323B0-33479
        """.split()
    )
)
_UNICODE_16_17_CLASS = "[{}]".format("".join(rf"\x{{{first:X}}}-\x{{{last:X}}}" for first, last in _UNICODE_16_17))
# Per UTF-8 lead byte, the second bytes of those code points: a literal first byte lets RE2 skip ahead with memchr.
_UNICODE_16_17_LEADS = tuple(
    rf"\x{lead:02X}[{''.join(rf'\x{second:02X}' for _, second in heads)}]"
    for lead, heads in itertools.groupby(
        sorted(
            {chr(code_point).encode()[:2] for first, last in _UNICODE_16_17 for code_point in range(first, last + 1)}
        ),
        key=lambda head: head[0],
    )
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def _encode_text_rows(
    backend: Tokenizer, eos_id: int | None, cap: int | None, texts: list
) -> tuple[pa.ListArray, np.ndarray]:
    """Token ids and mask values of ``texts``; an empty or non-text row is the rejection row ``[0]`` with mask ``[0]``."""
    is_text = np.fromiter((isinstance(text, str) and bool(text) for text in texts), bool, len(texts))
    encodings = backend.encode_batch_fast(
        [text for text, kept in zip(texts, is_text, strict=True) if kept], add_special_tokens=False
    )
    encoded = iter(encodings)
    rows: list[list[int]] = []
    for kept in is_text:
        if kept:
            ids = next(encoded).ids
            if cap is not None:
                del ids[cap:]
            if eos_id is not None:
                ids.append(eos_id)
            rows.append(ids)
        else:
            rows.append([0])
    ids_array = pa.array(rows, type=pa.list_(pa.int32()))
    lengths = np.diff(ids_array.offsets.to_numpy())
    return ids_array, np.repeat(is_text.astype(np.int8), lengths)


def _is_string_type(data_type: pa.DataType) -> bool:
    return pa.types.is_string(data_type) or pa.types.is_large_string(data_type) or pa.types.is_string_view(data_type)


def _text_rows(texts: pa.ChunkedArray) -> tuple[np.ndarray, pa.LargeStringArray]:
    """The rows ``isinstance(text, str) and bool(text)`` keeps once decoded (non-empty strings of a string column),
    and those strings."""
    if not _is_string_type(texts.type):
        return np.zeros(len(texts), bool), pa.array([], pa.large_string())
    texts = pc.cast(texts, pa.large_string())
    is_text = pc.fill_null(pc.greater(pc.binary_length(texts), 0), False).to_numpy(zero_copy_only=False)
    kept = (texts if is_text.all() else pc.filter(texts, is_text)).combine_chunks()
    kept.validate(full=True)  # invalid UTF-8 raises, as decoding the row to a Python string does
    return is_text, kept


def _unicode_16_17_rows(texts: pa.ChunkedArray, num_threads: int) -> np.ndarray:
    """Whether each row holds a code point of ``_UNICODE_16_17``: the lead-byte patterns, on the text's bytes and up to
    ``num_threads`` threads, pick candidate rows, and the class checks only those."""
    rows = np.zeros(len(texts), bool)
    if not _is_string_type(texts.type):
        return rows
    as_bytes = pc.cast(texts, pa.large_binary())
    with ThreadPoolExecutor(num_threads) as pool:
        matches = pool.map(functools.partial(pc.match_substring_regex, as_bytes), _UNICODE_16_17_LEADS)
        candidates = np.flatnonzero(
            pc.fill_null(functools.reduce(pc.or_, matches), False).to_numpy(zero_copy_only=False)
        )
    if candidates.size:
        found = pc.match_substring_regex(pc.cast(as_bytes.take(candidates), pa.large_string()), _UNICODE_16_17_CLASS)
        rows[candidates] = pc.fill_null(found, False).to_numpy(zero_copy_only=False)
    return rows


def encode_text_rows_gigatoken(
    gigatoken_tokenizer: "gigatoken.Tokenizer",
    eos_id: int | None,
    cap: int | None,
    parallel: bool | None,
    texts: pa.ChunkedArray,
) -> tuple[pa.ListArray, np.ndarray]:
    """:func:`_encode_text_rows` through one gigatoken call, on gigatoken's own thread pool unless ``parallel`` is
    False; the rows are cut, closed and rejected on its flat ids with numpy."""
    is_text, kept_texts = _text_rows(texts)
    # An awkward view of the Arrow buffers: gigatoken reads the bytes in place, with no Python string per row.
    encoded = gigatoken_tokenizer.encode_batch(ak.from_arrow(kept_texts), parallel=parallel).layout
    offsets = encoded.offsets.data
    tokens = encoded.content.data[offsets[0] : offsets[-1]].astype(np.int32)
    starts, lengths = offsets[:-1] - offsets[0], np.diff(offsets)
    if cap is not None and (over := lengths > cap).any():
        # +1 where a row passes the cap, -1 where it ends: a running sum of 1 marks the tokens to drop.
        edges = np.zeros(tokens.size + 1, np.int8)
        edges[starts[over] + cap] += 1
        edges[(starts + lengths)[over]] -= 1
        tokens = tokens[np.cumsum(edges[:-1], dtype=np.int8) == 0]
        lengths = np.minimum(lengths, cap)
    row_lengths = np.zeros(len(texts), np.int64)
    row_lengths[is_text] = lengths
    ends = np.cumsum(row_lengths)
    # One id after a row's kept tokens: the document's EOS, or the rejection row's 0.
    if eos_id is None:
        tokens = np.insert(tokens, ends[~is_text], 0)
        row_lengths += ~is_text
    else:
        tokens = np.insert(tokens, ends, np.where(is_text, eos_id, 0))
        row_lengths += 1
    row_offsets = pa.array(np.concatenate(([0], np.cumsum(row_lengths))), pa.int32())
    return pa.ListArray.from_arrays(row_offsets, tokens), np.repeat(is_text.astype(np.int8), row_lengths)


def _encoder_identity(gigatoken_tokenizer: "gigatoken.Tokenizer | None") -> str:
    """The batched bake's encoders and their versions, which key its map cache: gigatoken matches the wrapper only on
    the probes, its bake hands the guarded rows to encode_batch_fast, and neither encoder's ids are pinned across its
    versions."""
    encode_batch_fast = f"encode_batch_fast tokenizers {importlib.metadata.version('tokenizers')}"
    if gigatoken_tokenizer is None:
        return encode_batch_fast
    try:
        version = importlib.metadata.version("gigatoken")
    except importlib.metadata.PackageNotFoundError:  # imported from a source tree, with no dist-info
        version = "unknown"
    # The map's cache key reads no module constant, so the guarded ranges are hashed in.
    ranges = hashlib.sha256(repr(_UNICODE_16_17).encode()).hexdigest()[:8]
    return f"gigatoken {version}, Unicode 16.0/17.0 rows {ranges} by {encode_batch_fast}"


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    num_threads: int = 1,
    gigatoken_tokenizer: "gigatoken.Tokenizer | None" = None,
) -> Callable[[pa.Table | dict[str, list]], pa.Table]:
    """Batched :func:`build_text_row_processor` over Arrow batches (a map of an ``arrow``-formatted dataset) or Python
    ones: the same rows as Arrow columns, encoded by the Rust tokenizer on ``num_threads`` threads, which release the
    GIL, without the character offsets the wrapper's call computes, or by ``gigatoken_tokenizer`` in one call per batch
    on its own thread pool, one thread at ``num_threads=1``, save the rows holding a Unicode 16.0 or 17.0 code point,
    which the Rust tokenizer encodes with ``encode_batch_fast`` on its own Rayon pool, whatever ``num_threads``.
    ``gigatoken_tokenizer`` must be ``gigatoken.Tokenizer(tokenizer)``: the cache key does not tell two apart. The
    caller checks that the encoder returns the ids the wrapper's call would."""
    eos_id = tokenizer.eos_token_id if append_eos else None
    cap = (max_length - (eos_id is not None)) if truncate else None
    encoder = _encoder_identity(gigatoken_tokenizer)

    # A map's cache key reads the closure, so ``encoder`` both picks the path and keys it; the thread count, which
    # changes no row, and the gigatoken tokenizer ``encoder`` names are defaults the key skips.
    def process_batch(
        batch: pa.Table | dict[str, list],
        *,
        num_threads: int = num_threads,
        gigatoken_tokenizer: "gigatoken.Tokenizer | None" = gigatoken_tokenizer,
    ) -> pa.Table:
        # No ``text_field`` column is null text: every row is rejected, as the row processor's ``row.get`` rejects it.
        if isinstance(batch, pa.Table):
            texts = batch[text_field] if text_field in batch.column_names else pa.chunked_array([pa.nulls(len(batch))])
        else:  # a Python batch: the column's feature decodes in Python (a Json column)
            texts = batch[text_field] if text_field in batch else [None] * len(next(iter(batch.values()), ()))
            texts = pa.chunked_array([pa.array([t if isinstance(t, str) else None for t in texts], pa.large_string())])
        order = None
        if encoder.startswith("gigatoken"):
            # None leaves gigatoken's own choice, serial inside a forked worker where its pool would hang.
            parallel = None if num_threads > 1 else False
            guarded = _unicode_16_17_rows(texts, num_threads)
            if guarded.any():
                # gigatoken encodes these apart from the wrapper; they go after the rest until the take below.
                order = np.argsort(guarded, kind="stable")
                texts = pc.cast(texts, pa.large_string())  # string_view has no filter kernel
                parts = [
                    encode_text_rows_gigatoken(gigatoken_tokenizer, eos_id, cap, parallel, pc.filter(texts, ~guarded)),
                    _encode_text_rows(tokenizer.backend_tokenizer, eos_id, cap, pc.filter(texts, guarded).to_pylist()),
                ]
            else:
                parts = [encode_text_rows_gigatoken(gigatoken_tokenizer, eos_id, cap, parallel, texts)]
        else:
            texts = texts.to_pylist()
            # Bound here, not in a nested function: the cache key reads this closure, a nested function by source.
            encode = functools.partial(_encode_text_rows, tokenizer.backend_tokenizer, eos_id, cap)
            # Four chunks a thread, so one long document does not hold the others idle.
            size = max(1, -(-len(texts) // (4 * num_threads)))
            with ThreadPoolExecutor(num_threads) as pool:
                chunks = [texts[start : start + size] for start in range(0, len(texts), size)]
                parts = list(pool.map(encode, chunks)) or [encode([])]
        id_chunks, mask_chunks = zip(*parts, strict=True)
        ids = pa.concat_arrays(id_chunks)
        mask_values = np.concatenate(mask_chunks)
        table = pa.table(
            {
                "input_ids": ids,
                "attention_mask": pa.ListArray.from_arrays(ids.offsets, mask_values),
            }
        )
        return table if order is None else table.take(np.argsort(order))

    return process_batch
