# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

A text-mode bake on the `hf` tokenizer backend now tokenizes in one process. `build_text_batch_processor`
(`halo/data/pipeline/text_rows.py`) splits 16,384-row batches across as many threads as the map would start workers,
each encoding its share with the Rust tokenizer's `encode_batch_fast`, and builds `input_ids` and `attention_mask` as
Arrow list columns. Before, every map worker unpickled its own tokenizer and encoded one row at a time through the
Python wrapper.

The rows the tokenize map rejects are now found from those Arrow columns (`valid_token_rows`,
`halo/data/pipeline/rejected_rows.py`), not by a filter map that decodes every row to Python lists. A coordinated
`Dataset` map or filter takes its cache name as its fingerprint, so `datasets` no longer pickles the callable to hash
it. A packed bake also gets a `bfd` packer (`halo/data/pipeline/best_fit_packing.py`) that computes TRL's bins with a
bisect over free spaces and gathers each column once. Every baked row stays bit-identical: the row's digest check
passed, and CPU tests compare the new rows with those of the code they replace.

## Result

Text-tokens per second over the row's whole pinned FineWeb-Edu sample (`sample-10BT`), with Nemotron 3.5 Lightning's
tokenizer. The row runs on 16 pinned CPUs (the base as 16 map workers, the change as 16 encoder threads in one process) of a Hugging Face Jobs H200 container and does no GPU work.
Each side ran 3 interleaved repeats after one discarded warm-up launch; the bake is deterministic, so there is no seed.

- whole sample: 4,961,081.1 without, 6,638,763.5 with the change, gain 1.3382 (+33.82%).

Checks passed on every repeat: inputs, batch digests, cold launches, whole launch. The result records head e29565fe;
this branch adds only `competition/` files on top of it.

The same change on the other preparation rows, measured the same way (gain; dp data-processing, tok tokenization):
gemma4-26b-a4b dp 1.6855, tok 1.7989; gpt-oss-20b dp 1.4096, tok 1.5670; inkling2-small dp 1.4958, tok 1.0 (within
noise); mistral-small-4 dp 1.3193, tok 1.3309; muse-glimmer-30b dp 1.3844, tok 1.4526; muse-spark-open dp 1.4275, tok
1.2681; nemotron-3.5-lightning dp 1.2975; qwen3-4b dp 1.4382, tok 1.4469. Every row's `result.json` and
`compare.log` is in `competition/results/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Run it in the Halo image from the root of a checkout of `base_commit` and of this branch, each with its own
`--root`. The row needs no GPU; we measured on an H200 host. The change's measured launches took a median 28.8 s from
launch to exit; a run from an empty scratch root and HF cache was not timed, so `run.minutes` is null.

## What it builds on

Nothing outside Halo and its pinned dependencies. TRL's `_pack_bfd` stays the fallback of the new packer and the
reference its tests compare against.

## Limits

Only text-mode bakes on the `hf` backend take the batched path. Chat and VLM rows, the gigatoken backend, and a Rust
tokenizer whose truncation, padding or special-token splitting differs from its wrapper keep the per-row map, as fast
as before. The encoder threads share one process, so the gain depends on how much of the encode the Rust tokenizer
runs with the GIL released. The `bfd` packer runs only in a packed bake, which this row does not time. Peak memory of
a bake was not measured. Training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
