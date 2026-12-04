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
(`halo/data/pipeline/text_rows.py`) encodes 16,384-row batches on as many threads as the map would start workers and
builds `input_ids` and `attention_mask` as Arrow list columns. Before, every map worker unpickled its own tokenizer and
encoded one row at a time. Rejected rows are found from those columns (`valid_token_rows`,
`halo/data/pipeline/rejected_rows.py`), and a coordinated `Dataset` map takes its cache name as its fingerprint, so
`datasets` no longer pickles the callable to hash it. Every baked row stays bit-identical: the row's digest check
passed, and CPU tests compare the new rows with those of the code they replace.

Where gigatoken is installed, as it is in the Halo image, the batched bake hands each batch to gigatoken's
`encode_batch` in one call instead, and NumPy cuts, closes and rejects the rows on its flat ids
(`_encode_text_rows_gigatoken`). `find_text_bake_gigatoken` (`halo/model_loading/tokenizer_backend.py`) first checks
that gigatoken returns the tokenizer's ids on the probe set of Halo's gigatoken backend; on a mismatch, a load error or
`HALO_TEXT_BAKE_GIGATOKEN=0` the bake keeps `encode_batch_fast`. The row still pins `tokenizer_backend: hf`. The
competition FAQ answers "Can I replace the encoder behind tokenizer_backend: hf?" with "Yes, as long as the token IDs
stay bit-identical and you disclose the change." This paragraph is that disclosure.

The bake maps a `Value` text column in the `arrow` format, so gigatoken reads its UTF-8 bytes through an `awkward` view
of the Arrow buffers, with no Python string per document (`_text_rows`). `datasets`' own `transmit_format` gives the
output the input's format back; a `Json` column keeps the Python batches, and invalid UTF-8 still raises.

## Result

Text-tokens per second over the row's whole pinned FineWeb-Edu sample (`sample-10BT`), with Mistral Small 4's
tokenizer. The row runs on 16 pinned CPUs (the base as 16 map workers, the change in one process whose gigatoken pool
takes the 16 CPUs) of a Hugging Face Jobs H200 container and does no GPU work. Each side ran 3 interleaved repeats after
one discarded warm-up launch; the bake is deterministic, so there is no seed.

- whole sample: 4,007,086.9 without, 20,465,410.5 with the change, gain 5.1073 (+410.73%).

Checks passed on every repeat: inputs, batch digests, cold launches, whole launch. The result records head 41a1b4a5
(job 6b12e388); outside `competition/` this branch's files are identical to it. The same code without the gigatoken
encode and the Arrow-format read (head e7e4414b) gained 1.3709 on this row, the median of three runs.

The seven rows we enter, one per track, gained 3.4931 to 6.4044 at 41a1b4a5, one run each (`competition/results/`).
The manifest's `notes` list every row's gain, the runs of head 8e9c538a, which lacks only the Arrow-format read
(`competition/ablations/without-arrow-read-<row>/`, three containers per entered row), and the in-job ablation of that
read (`competition/ablations/arrow-read-<row>/`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run it in the Halo image from the root of a checkout of `base_commit` and of this branch, each with its own
`--root`. The row needs no GPU; we measured on an H200 host. The change's measured launches took a median 23.9 s from
launch to exit; a run from an empty scratch root and HF cache was not timed, so `run.minutes` is null.

## What it builds on

Halo and its pinned dependencies. One of those does the encoding on the gigatoken path: gigatoken 0.9.0 by Marcel Rød
(MIT, `https://github.com/marcelroed/gigatoken`), which Halo pins as an optional extra and its image installs, with its
dependency awkward 2.12.0 (Scikit-HEP, BSD-3-Clause), whose `from_arrow` gives gigatoken the text column's Arrow
buffers. We wrote the Halo side: the probe check that picks it, the call per batch, and the NumPy cut, close and
reject of its ids.

## Limits

Only text-mode bakes on the `hf` backend take the batched path; chat and VLM rows, the gigatoken backend and a Rust
tokenizer whose truncation, padding or special-token splitting differs from its wrapper keep the per-row map. gigatoken
is checked against the tokenizer only on a fixed probe set; on the kit's rows the batch digests matched the base's on
every repeat. Without gigatoken, or with `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake encodes with `encode_batch_fast`.
`compare.log` does not show which encoder a launch used; the `Dockerfile` installs the `gigatoken` extra into the Halo
image. gigatoken sizes its thread pool to the CPUs the process may use, not to the worker count; a worker count of 1
runs it on one thread. The data-processing row, measured once the same way at head 8e9c538a, gains a little less on this model: 3,384.0
to 11,184.4 rows/s, gain 3.3051 against a median of 3.6928 for this row there. Its result.json and log are in
`artifacts`. Peak memory of a bake was not measured. Training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
