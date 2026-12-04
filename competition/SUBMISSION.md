# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

A text-mode bake on the `hf` tokenizer backend now tokenizes in one process. `build_text_batch_processor`
(`halo/data/pipeline/text_rows.py`) splits 16,384-row batches across as many threads as the map would start workers,
each encoding its share with the Rust tokenizer's `encode_batch_fast`, and builds `input_ids` and `attention_mask` as
Arrow list columns. Before, every map worker unpickled its own tokenizer and encoded one row at a time through the
Python wrapper. The development runs that showed where the time went are in `competition/development_benchmarks/`.

The rows the tokenize map rejects are now found from those Arrow columns (`valid_token_rows`,
`halo/data/pipeline/rejected_rows.py`), not by a filter map that decodes every row to Python lists. A coordinated
`Dataset` map or filter takes its cache name as its fingerprint, so `datasets` no longer pickles the callable to hash
it. Every baked row stays bit-identical: the row's digest check passed, and CPU tests compare the new rows with those
of the code they replace.

## Result

Text-tokens per second over the row's whole pinned FineWeb-Edu sample (`sample-10BT`), with Mistral Small 4's
tokenizer. The row runs on 16 pinned CPUs (the base as 16 map workers, the change as 16 encoder threads in one process) of a Hugging Face Jobs H200 container and does no GPU work.
Each side ran 3 interleaved repeats after one discarded warm-up launch; the bake is deterministic, so there is no seed.

- whole sample: 4,687,927.9 without, 6,426,766.4 with the change, gain 1.3709 (+37.09%).

Checks passed on every repeat: inputs, batch digests, cold launches, whole launch. The result records head e7e4414b;
outside `competition/` this branch's files are identical to it. An earlier job on the same flavor measured this row's
code, unchanged since our earlier head e29565fe, at gain 1.3309 (commit 4ed6ffe0 of this branch,
`competition/results/`): the rates vary between containers.

The seven rows we enter, one per track, were each measured in three containers at e7e4414b. Each manifest enters the
run with the median gain (below the first run's on four of the seven rows, above it on one), and `competition/results/<row>/runs/` holds all three
runs. This row: gain 1.3157 (job 6b11f451), 1.3875 (6b1203e5) and 1.3709 (6b1208be, entered). Across those 21 runs,
one row's gain moved by as much as 0.48 between containers.

Every preparation row, measured the same way (gain; dp data-processing, tok tokenization; for an entered row the median
of three runs and the range): gemma4-26b-a4b dp 1.7097, tok 1.8051 (1.7523 to 1.9492); gpt-oss-20b dp 1.4544, tok
1.4372 (1.4257 to 1.5105); inkling2-small dp 1.4095 (1.2461 to 1.5618), tok 1.5268; mistral-small-4 dp 1.3234, tok
1.3709 (1.3157 to 1.3875); muse-glimmer-30b dp 1.3880, tok 1.4842 (1.4590 to 1.9366); muse-spark-open dp 1.3878, tok
1.4043; nemotron-3.5-lightning dp 1.3637, tok 1.3631 (1.3444 to 1.3823); qwen3-4b dp 1.4668, tok 1.5407 (1.4934 to
1.9294). Every row's `result.json` and `compare.log` is in `competition/results/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run it in the Halo image from the root of a checkout of `base_commit` and of this branch, each with its own
`--root`. The row needs no GPU; we measured on an H200 host. The change's measured launches took a median 30.4 s from
launch to exit; a run from an empty scratch root and HF cache was not timed, so `run.minutes` is null.

## What it builds on

Nothing outside Halo and its pinned dependencies.

## Limits

Only text-mode bakes on the `hf` backend take the batched path. Chat and VLM rows, the gigatoken backend, and a Rust
tokenizer whose truncation, padding or special-token splitting differs from its wrapper keep the per-row map, as fast
as before. gigatoken encodes faster than `encode_batch_fast`: on our own PC (8 of 12 CPUs, `TOKENIZERS_PARALLELISM=false`
as Halo sets it) it gave the same ids with the tokenizers of all seven rows we enter and encoded the sample's first
12,000 documents 1.79 to 4.82 times as fast (median of five fresh processes per encoder; script and log in
`competition/encoder_comparison/`). The kit's note on gpt-oss-20b-tokenization-cpu16 says a bake on the gigatoken
backend, which encodes one row at a time in the map, was not faster than hf. The rows pin `tokenizer_backend: hf`, so
we did not put gigatoken behind the batched path; such a path could beat ours, and we neither built nor measured it.
The encoder threads share one process, so the gain should depend on how much of the encode the Rust tokenizer
runs with the GIL released (not measured). The data-processing row, measured the same way, gains about as much on this model: 3,737.3
to 4,946.1 rows/s, gain 1.3234 (its result.json and log are in `artifacts`). Peak memory of a bake was not measured.
Training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
