#!/usr/bin/env python
"""A coordinated ``Dataset`` map or filter sets ``new_fingerprint`` from its deterministic cache-file stem, so
``datasets`` never pickles the callable with dill to hash it."""

import pytest
from datasets import Dataset, DatasetDict, arrow_dataset

from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map
from halo.data.pipeline.map_cache_key import map_cache_file_name

_ROWS = Dataset.from_dict({"x": list(range(16))})
_REAL_UPDATE_FINGERPRINT = arrow_dataset.update_fingerprint


def _doubled(row):
    return {"y": 2 * row["x"]}


def _is_even(row):
    return row["x"] % 2 == 0


def _closure_adding(offset: int):
    def add(row):
        return {"y": row["x"] + offset}

    return add


def _cache_stem(cache_file_name: str) -> str:
    assert cache_file_name.startswith("cache-")
    assert cache_file_name.endswith(".arrow")
    return cache_file_name.removeprefix("cache-").removesuffix(".arrow")


def _reject_update_fingerprint(*_args, **_kwargs):
    raise AssertionError("datasets.arrow_dataset.update_fingerprint must not run")


def _allow_only_shard_concat_fingerprint(*args, **kwargs):
    """At ``num_proc > 1``, ``Dataset.map`` hashes the shard fingerprints when concatenating worker outputs;
    callable fingerprinting for ``map`` or ``filter`` must still never run."""
    transform = kwargs.get("transform", args[1] if len(args) > 1 else None)
    transform_args = kwargs.get("transform_args", args[2] if len(args) > 2 else {})
    if isinstance(transform_args, dict) and "function" in transform_args:
        raise AssertionError(f"update_fingerprint hashed callable for {transform}")
    if transform in (Dataset.map, Dataset._map_single, Dataset.filter):
        raise AssertionError(f"update_fingerprint ran for {transform}")
    return _REAL_UPDATE_FINGERPRINT(*args, **kwargs)


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def test_single_process_map_and_filter_take_fingerprint_from_cache_name(monkeypatch):
    monkeypatch.setattr(arrow_dataset, "update_fingerprint", _reject_update_fingerprint)

    expected_map_name = map_cache_file_name("map", _doubled, _ROWS, "double", {})
    mapped = coordinated_map(_ROWS, _doubled, desc="double", num_proc=1)
    assert mapped["y"] == [2 * x for x in _ROWS["x"]]
    assert mapped._fingerprint == _cache_stem(expected_map_name)

    expected_filter_name = map_cache_file_name("filter", _is_even, _ROWS, "even", {})
    filtered = coordinated_filter(_ROWS, _is_even, desc="even", num_proc=1)
    assert filtered["x"] == [x for x in _ROWS["x"] if x % 2 == 0]
    assert filtered._fingerprint == _cache_stem(expected_filter_name)


def test_multi_worker_map_and_filter_skip_callable_fingerprinting(monkeypatch, tmp_path):
    monkeypatch.setattr(arrow_dataset, "update_fingerprint", _allow_only_shard_concat_fingerprint)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "workers-1"))
    single_mapped = coordinated_map(_ROWS, _doubled, desc="double", num_proc=1)
    single_filtered = coordinated_filter(_ROWS, _is_even, desc="even", num_proc=1)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "workers-2"))
    worker_mapped = coordinated_map(_ROWS, _doubled, desc="double", num_proc=2)
    worker_filtered = coordinated_filter(_ROWS, _is_even, desc="even", num_proc=2)

    assert worker_mapped.to_dict() == single_mapped.to_dict()
    assert worker_filtered.to_dict() == single_filtered.to_dict()


def test_closures_differing_only_in_captured_constant_get_distinct_fingerprints(monkeypatch):
    monkeypatch.setattr(arrow_dataset, "update_fingerprint", _reject_update_fingerprint)
    fn_one = _closure_adding(1)
    fn_two = _closure_adding(2)

    mapped_one = coordinated_map(_ROWS, fn_one, desc="add", num_proc=1)
    mapped_two = coordinated_map(_ROWS, fn_two, desc="add", num_proc=1)

    assert mapped_one["y"] == [x + 1 for x in _ROWS["x"]]
    assert mapped_two["y"] == [x + 2 for x in _ROWS["x"]]
    assert mapped_one._fingerprint == _cache_stem(map_cache_file_name("map", fn_one, _ROWS, "add", {}))
    assert mapped_two._fingerprint == _cache_stem(map_cache_file_name("map", fn_two, _ROWS, "add", {}))
    assert mapped_one._fingerprint != mapped_two._fingerprint


def test_caller_passed_new_fingerprint_is_kept(monkeypatch):
    monkeypatch.setattr(arrow_dataset, "update_fingerprint", _reject_update_fingerprint)
    caller_fp = "caller-supplied-fingerprint"
    default_stem = _cache_stem(map_cache_file_name("map", _doubled, _ROWS, "double", {"new_fingerprint": caller_fp}))

    mapped = coordinated_map(_ROWS, _doubled, desc="double", num_proc=1, new_fingerprint=caller_fp)

    assert mapped["y"] == [2 * x for x in _ROWS["x"]]
    assert mapped._fingerprint == caller_fp
    assert mapped._fingerprint != default_stem


def test_dataset_dict_maps_and_filters_correctly():
    splits = DatasetDict({"train": _ROWS, "test": _ROWS.select(range(6))})

    mapped = coordinated_map(splits, _doubled, desc="double", num_proc=1)
    assert mapped["train"]["y"] == [2 * x for x in _ROWS["x"]]
    assert mapped["test"]["y"] == [2 * x for x in range(6)]

    filtered = coordinated_filter(splits, _is_even, desc="even", num_proc=1)
    assert filtered["train"]["x"] == [x for x in _ROWS["x"] if x % 2 == 0]
    assert filtered["test"]["x"] == [0, 2, 4]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
