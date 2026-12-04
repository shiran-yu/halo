"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _has_nonzero_or_is_null(mask: pa.Array) -> np.ndarray:
    """Per row of a list array: null, or holding a non-zero value."""
    offsets = mask.offsets.to_numpy()
    filled = offsets[1:] > offsets[:-1]
    values = mask.values.slice(offsets[0], offsets[-1] - offsets[0])
    nonzero = pc.fill_null(pc.not_equal(values, 0), False).to_numpy(zero_copy_only=False)
    found = np.zeros(len(mask), bool)
    if filled.any():
        # Offsets only grow, so each filled row's segment runs exactly to the next filled row's start.
        found[filled] = np.logical_or.reduceat(nonzero, offsets[:-1][filled] - offsets[0])
    return mask.is_null().to_numpy(zero_copy_only=False) | found


def _valid_rows_of_table(table: pa.Table) -> np.ndarray:
    ids = table.column("input_ids")
    if not (pa.types.is_list(ids.type) or pa.types.is_large_list(ids.type)) or not pa.types.is_integer(
        ids.type.value_type
    ):
        raise TypeError(f"input_ids is {ids.type}, not a list of integers: check the rows with is_valid_example")
    keep = pc.fill_null(pc.greater(pc.list_value_length(ids), 0), False).to_numpy()
    if "attention_mask" in table.column_names:
        keep &= np.concatenate([_has_nonzero_or_is_null(chunk) for chunk in table.column("attention_mask").chunks])
    return keep


def valid_token_rows(dataset: Dataset) -> np.ndarray:
    """:func:`is_valid_example` of every row of a tokenized ``dataset``, read off its Arrow columns: a filter map
    would decode every row's ids and mask to Python lists. A non-integer-list ``input_ids`` raises."""
    kept = [_valid_rows_of_table(table) for table in dataset.with_format("arrow").iter(batch_size=10_000)]
    return np.concatenate(kept) if kept else np.zeros(0, dtype=bool)


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
