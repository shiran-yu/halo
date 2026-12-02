#!/usr/bin/env python
""":func:`pack_best_fit` returns TRL's ``bfd`` truncate pack of any table, bins, order and types, computed directly on
plain tables and handed to TRL otherwise."""

import itertools

import numpy as np
import pyarrow as pa
import pytest
from trl.data_utils import _pack_bfd

from halo.data.pipeline import best_fit_packing
from halo.data.pipeline.best_fit_packing import pack_best_fit


def _documents(rng: np.random.Generator, rows: int, seq_length: int, list_type=pa.list_) -> pa.Table:
    """Rows sharing offsets across an int32, an int64 and a float32 column, with empty rows, rows at and over
    ``seq_length`` and many equal lengths, so ties decide bins."""
    lengths = rng.choice(
        [0, 1, 2, seq_length - 1, seq_length, seq_length + 3, *rng.integers(1, 3 * seq_length, 8)], rows
    )
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    array_type, offset_type = (pa.ListArray, np.int32) if list_type is pa.list_ else (pa.LargeListArray, np.int64)
    values = {
        "input_ids": rng.integers(0, 50_000, offsets[-1]).astype(np.int32),
        "labels": rng.integers(-100, 50_000, offsets[-1]),
        "weights": rng.random(offsets[-1]).astype(np.float32),
    }
    return pa.table({name: array_type.from_arrays(offsets.astype(offset_type), v) for name, v in values.items()})


def _chunked(table: pa.Table, cuts: list[int]) -> pa.Table:
    """``table`` with every column split into chunks at ``cuts``, as a Dataset with an indices mapping hands it over."""
    bounds = [0, *cuts, table.num_rows]
    return pa.Table.from_batches(
        [batch for start, end in itertools.pairwise(bounds) for batch in table.slice(start, end - start).to_batches()]
    )


def _assert_trl_pack(table: pa.Table, seq_length: int) -> None:
    """TRL's rows and schema, or TRL's failure (it cannot pack a table without a non-empty row)."""
    try:
        expected = _pack_bfd(table, seq_length, "truncate")
    except Exception as error:  # noqa: BLE001 - the same failure is the contract
        with pytest.raises(type(error)):
            pack_best_fit(table, seq_length)
        return
    packed = pack_best_fit(table, seq_length)
    assert packed.schema == expected.schema
    assert packed.equals(expected)


@pytest.mark.parametrize("list_type", [pa.list_, pa.large_list])
@pytest.mark.parametrize("seq_length", [1, 7, 64, 4096])
def test_plain_tables_pack_as_trl(list_type, seq_length):
    """Whole, sliced and chunked inputs, the shapes a 1000-row batch slice of a Dataset takes."""
    rng = np.random.default_rng(seq_length)
    for rows in (1, 5, 300, 2_000):
        table = _documents(rng, rows, seq_length, list_type)
        _assert_trl_pack(table, seq_length)
        _assert_trl_pack(table.slice(rows // 3), seq_length)
        _assert_trl_pack(_chunked(table, sorted({rows // 4, rows // 2})), seq_length)


def test_plain_tables_never_reach_trl(monkeypatch):
    table = _documents(np.random.default_rng(0), 1_000, 512)
    expected = _pack_bfd(table, 512, "truncate")

    def refuse(*args, **kwargs):
        raise AssertionError("a plain table went to TRL")

    monkeypatch.setattr(best_fit_packing, "_pack_bfd", refuse)
    assert pack_best_fit(table, 512).equals(expected)


@pytest.mark.parametrize(
    "table",
    [
        pa.table({"input_ids": pa.array([[1, 2], None, [3]], pa.list_(pa.int32()))}),
        pa.table({"input_ids": pa.array([[1, None], [2, 3]], pa.list_(pa.int32()))}),
        pa.table({"input_ids": [[1, 2], [3]], "seq_lengths": [[2], [1]]}),
        pa.table({"input_ids": [["a", "b"], ["c"]]}),
        pa.table({"input_ids": pa.array([[], []], pa.list_(pa.int32()))}),
        pa.table({"input_ids": [[1, 2], [3]], "labels": [[1], [2, 3]]}),
    ],
    ids=["null-row", "null-value", "seq-lengths-column", "strings", "all-empty", "unequal-columns"],
)
def test_other_tables_pack_or_fail_as_trl(table):
    _assert_trl_pack(table, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
