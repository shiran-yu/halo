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

Where gigatoken is installed, as it is in the Halo image, the batched bake hands each batch to gigatoken's
`encode_batch` in one call instead, and NumPy cuts, closes and rejects the rows on its flat ids
(`_encode_text_rows_gigatoken`). `find_text_bake_gigatoken` (`halo/model_loading/tokenizer_backend.py`) first checks
that gigatoken returns the tokenizer's ids on the probe set of Halo's gigatoken backend; on a mismatch, a load error or
`HALO_TEXT_BAKE_GIGATOKEN=0` the bake keeps `encode_batch_fast`. The row still pins `tokenizer_backend: hf`. The
competition FAQ answers "Can I replace the encoder behind tokenizer_backend: hf?" with "Yes, as long as the token IDs
stay bit-identical and you disclose the change." This paragraph is that disclosure.

## Result

Text-tokens per second over the row's whole pinned FineWeb-Edu sample (`sample-10BT`), with Mistral Small 4's
tokenizer. The row runs on 16 pinned CPUs (the base as 16 map workers, the change in one process whose gigatoken pool
takes the 16 CPUs) of a Hugging Face Jobs H200 container and does no GPU work. Each side ran 3 interleaved repeats after
one discarded warm-up launch; the bake is deterministic, so there is no seed.

- whole sample: 3,779,778.3 without, 13,958,152.3 with the change, gain 3.6928 (+269.28%).

Checks passed on every repeat: inputs, batch digests, cold launches, whole launch. The result records head 8e9c538a;
outside `competition/` this branch's files are identical to it. The same code without the gigatoken encode (head
e7e4414b) gained 1.3709 on this row, the median of three runs
(`competition/ablations/without-gigatoken-mistral-small-4-tokenization-cpu16/`).

The seven rows we enter, one per track, were each measured in three containers at 8e9c538a. Each manifest enters the
run with the median gain (below the first run's on four of the seven rows, above it on one), and
`competition/results/<row>/runs/` holds all three runs. This row: gain 9.0931 (job 6b12c00b), 3.4896 (6b12c3af) and
3.6928 (6b12c83a, entered). In 5 of those 21 runs the base kept 0.33 to 0.49 of its CPUs busy, against 0.59 to 0.75 in
the others, its rate fell to 1.60 to 2.34 million tokens/s (3.00 to 5.13 million in the other tokenization runs) and
the gain rose to 5.49 to 9.54. None of the five is a row's median.

Every preparation row, measured the same way at 8e9c538a, gave these gains, dp for data-processing and tok for
tokenization; an entered row gives the median of three runs, then the range: gemma4-26b-a4b dp 3.1558, tok 3.4201,
3.4066 to 3.4303; gpt-oss-20b dp 3.4057, tok 3.6452, 3.4359 to 8.2523; inkling2-small dp 3.2609, 3.2426 to 3.4490, tok
3.7627; mistral-small-4 dp 3.3051, tok 3.6928, 3.4896 to 9.0931; muse-glimmer-30b dp 3.0980, tok 3.7643, 3.4346 to
5.4907; muse-spark-open dp 3.0905, tok 3.4968; nemotron-3.5-lightning dp 3.3856, tok 3.9912, 3.7775 to 9.5421; qwen3-4b
dp 3.9755, tok 4.8392, 4.7999 to 7.1114. Every row's `result.json` and `compare.log` is in `competition/results/`, and
the same rows at e7e4414b are in `competition/ablations/without-gigatoken-<row>/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run it in the Halo image from the root of a checkout of `base_commit` and of this branch, each with its own
`--root`. The row needs no GPU; we measured on an H200 host. The change's measured launches took a median 25.4 s from
launch to exit; a run from an empty scratch root and HF cache was not timed, so `run.minutes` is null.

## What it builds on

Halo and its pinned dependencies. One of those does the encoding on the gigatoken path: gigatoken 0.9.0 by Marcel Rød
(MIT, `https://github.com/marcelroed/gigatoken`), which Halo pins as an optional extra and its image installs. We wrote
the Halo side: the probe check that picks it, the call per batch, and the NumPy cut, close and reject of its ids.

## Limits

Only text-mode bakes on the `hf` backend take the batched path. Chat and VLM rows, the gigatoken backend, and a Rust
tokenizer whose truncation, padding or special-token splitting differs from its wrapper keep the per-row map, as fast
as before. gigatoken is checked against the tokenizer only on a fixed probe set before the bake; on the kit's rows the
batch digests matched the base's on every repeat. When gigatoken is missing, fails the probes or is turned off with
`HALO_TEXT_BAKE_GIGATOKEN=0`, the bake is head e7e4414b's, at gain 1.3709 on this row. `compare.log` keeps no output of
the bake, so it does not show which encoder a launch used; the `Dockerfile` installs the `gigatoken` extra into the Halo
image. gigatoken sizes its thread pool to the CPUs the process may use, and a worker count of 1 runs it on one thread.
The data-processing row, measured the same way, gains a little less on this model: 3,384.0 to 11,184.4 rows/s, gain
3.3051 against this row's 3.6928 (one run; its result.json and log are in `artifacts`). Peak memory of a bake was not
measured. Training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
