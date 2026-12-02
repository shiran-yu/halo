"""Best-fit-decreasing packing of tokenized rows: TRL's ``bfd`` bins and output, from a bisect over the open bins' free
spaces and one gather per column instead of TRL's segment tree and its per-step Arrow copies."""

import itertools
from bisect import bisect_left, insort
from collections import deque

import numpy as np
import pyarrow as pa
from trl.data_utils import _check_if_columns_can_be_packed, _pack_bfd


def _is_plain_column(column: pa.Array) -> bool:
    """A list of integers or floats with no null list and no null value."""
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
        return False
    value_type = column.type.value_type
    numeric = pa.types.is_integer(value_type) or pa.types.is_floating(value_type)
    return numeric and not column.null_count and not column.values.null_count


def _best_fit_bins(lengths: np.ndarray, seq_length: int) -> list[list[int]]:
    """TRL's bins over ``lengths`` (each in 1..seq_length): documents in a stable descending sort on length, each into the
    open bin with the smallest free space that holds it, the oldest such bin first, else into a new bin."""
    order = np.argsort(-lengths, kind="stable")
    free_spaces: list[int] = []  # distinct free spaces of open bins, ascending
    bins_by_space: dict[int, deque[list[int]]] = {}
    bins: list[list[int]] = []
    for document, length in zip(order.tolist(), lengths[order].tolist(), strict=True):
        position = bisect_left(free_spaces, length)
        if position < len(free_spaces):
            space = free_spaces[position]
            queue = bins_by_space[space]
            bin_documents = queue.popleft()
            if not queue:
                del free_spaces[position]
        else:
            space = seq_length
            bin_documents = []
            bins.append(bin_documents)
        bin_documents.append(document)
        space -= length
        if space:
            queue = bins_by_space.setdefault(space, deque())
            if not queue:
                insort(free_spaces, space)
            queue.append(bin_documents)
    return bins


def pack_best_fit(examples: pa.Table, seq_length: int) -> pa.Table:
    """``_pack_bfd(examples, seq_length, "truncate")`` of TRL, the same rows and types. A table it does not compute
    directly (a null, a non-numeric column, a ``seq_lengths`` column, no non-empty row) is packed by TRL."""
    columns = [column.chunks[0] if column.num_chunks == 1 else column.combine_chunks() for column in examples.columns]
    if not columns or "seq_lengths" in examples.column_names or not all(map(_is_plain_column, columns)):
        return _pack_bfd(examples, seq_length, "truncate")
    _check_if_columns_can_be_packed(columns)
    offsets = columns[0].offsets.to_numpy().astype(np.int64)
    documents = np.flatnonzero(np.diff(offsets))
    if not len(documents):
        return _pack_bfd(examples, seq_length, "truncate")
    lengths = np.minimum(np.diff(offsets)[documents], seq_length)
    bins = _best_fit_bins(lengths, seq_length)
    order = np.fromiter(itertools.chain.from_iterable(bins), np.int64, len(documents))
    packed_lengths = lengths[order]
    document_offsets = np.cumsum([0, *map(len, bins)], dtype=np.int32)
    row_offsets = np.concatenate(([0], np.cumsum(packed_lengths)))[document_offsets]

    packed = []
    for column in columns:
        starts = column.offsets.to_numpy()[:-1][documents[order]].tolist()
        values = column.values.to_numpy(zero_copy_only=False)
        gathered = np.concatenate(
            [values[start : start + length] for start, length in zip(starts, packed_lengths.tolist(), strict=True)]
        )
        row_type = column.offsets.type.to_pandas_dtype()
        packed.append(type(column).from_arrays(row_offsets.astype(row_type), pa.array(gathered)))
    # TRL's lengths come from list_value_length: int32 under a list, int64 under a large_list.
    length_type = np.int32 if pa.types.is_list(columns[0].type) else np.int64
    seq_lengths = pa.ListArray.from_arrays(document_offsets, packed_lengths.astype(length_type))
    return pa.Table.from_arrays([*packed, seq_lengths], names=[*examples.column_names, "seq_lengths"])
