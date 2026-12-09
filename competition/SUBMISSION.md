# Submission
## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-gemma) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

The code is the same as `opt-hf`'s entry. `opt-gemma` merges `a4c68bbd` from `opt-review-fixes` at `bc15d7db`.
`google/gemma-4-26B-A4B-it` uses `GemmaTokenizer`, whose `Replace` normalizer maps ASCII spaces to "▁" before its
ASCII-space `Split` pre-tokenizer runs, so BPE receives each document unsplit. In base Halo at `db5cca3f`, text
bakes forked 16 `datasets` workers that each unpickled a tokenizer copy and encoded one row at a time. A filter
map decoded rows to Python lists to drop empty outputs, and `datasets` `dill`-pickled callables to hash the cache key.

Under `tokenizer_backend: hf`, text-mode bakes run in one process in `halo/data/preprocessed/tokenization.py`.
`build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) splits 16,384-row batches across worker threads
sharing one Rust tokenizer via `encode_batch_fast` into Arrow `int32` list columns. `valid_token_rows` in
`halo/data/pipeline/rejected_rows.py` rejects rows with empty `input_ids` or a zeroed `attention_mask` (one NumPy
`reduceat`), skipping selection if all pass. `coordinated_map.py` sets `new_fingerprint` from the cache name.

Where `gigatoken` 0.9.0 is installed, `find_text_bake_gigatoken` in `halo/data/preprocessed/tokenization.py` checks
ids on base Halo's probes. On a match, rows that hold a code point assigned in Unicode 16.0 or 17.0 go to
`encode_batch_fast` (applying Megatron-LM's wrapper idea per row), and one `gigatoken` `encode_batch` call encodes
the rest. NumPy caps lengths, appends `<eos>` and marks rejected rows on flat ids. The batch processor keys the map
cache by encoder and version. The row pins `tokenizer_backend: hf`. Behind it the bake encodes with `gigatoken`,
which the competition FAQ allows when the token ids stay the same, and we disclose it here. `_map_arrow_batches` maps
`Value` string columns in `arrow` format so `gigatoken` reads UTF-8 buffers via `awkward` 2.12.0's `from_arrow`
without per-row Python strings. `transmit_format` restores the format, and `Json` columns keep Python batches.

## Result

We measured `gemma4-26b-a4b-tokenization-cpu16` on FineWeb-Edu `sample-10BT` in a Hugging Face Jobs `h200` container
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs, 0-15 of the 224 CPUs the container's nproc printed. It
ran CPU only with no GPU work, 1 discarded warm-up launch and 3 interleaved cold repeats per side, `seed: null`: base
`db5cca3f` 2,987,179.2 text-tokens/s, head `bc15d7db` 12,744,240.1, gain 4.2663 (+326.63%). A second container at the
same head gained 4.0682.

Every repeat passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch` in job `6b132f03dccc34da944f4b86`
under `competition/results/gemma4-26b-a4b-tokenization-cpu16/`. Median launch-to-exit time fell from 51.4 s to 27.3 s,
saving 24.1 s per launch. At `41a1b4a5`, before the review fixes, this row gained 4.1255 and 8.4389 in two runs, the
second with the base on under half its CPUs, cause not measured. Head `e7e4414b`, without the gigatoken encode, gained a
median 1.8051 across 3 runs here. Head `8e9c538a`, the same code without the Arrow-format read, gained a median 3.4201
across 3 runs, range 3.4066 to 3.4303, and data-processing gained 3.1558.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

Run inside the Halo image from clean checkouts of `db5cca3f` and branch `opt-gemma`, each with its own `--root` on local
disk. No GPU is used. `run.minutes` is null because a cold run from an empty scratch root and Hub cache was not timed.

## What it builds on

Halo, its `gigatoken` probes, and image packages: `gigatoken` 0.9.0 (Marcel Rød, MIT,
`https://github.com/marcelroed/gigatoken`), `awkward` 2.12.0 (Scikit-HEP, BSD-3-Clause), HF `tokenizers`, `datasets`,
and PyArrow. Forced on in one line (official base `db5cca3f` `hf` vs base+`gigatoken` `4c8c8831`, separate Modal
container, not paired with `opt-hf`'s HF Jobs 6.6605 run, not measured on this row), base Halo's backend gained 1.9806
on `qwen3-4b-tokenization-cpu16` (`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`). NVIDIA
Megatron-LM PR #6514 (`tools/preprocess_data_fast.py`) encoded files with `gigatoken` behind HF tokenizers; PR #8294
(`_GigatokenTokenizer`) routes Unicode 17 calls to HF. We wrote batching, the Arrow map handing text to `awkward`'s
`from_arrow`, NumPy id pass, per-row Unicode 16.0/17.0 guard, Arrow filter and fingerprint wiring.

## Limits

Only text-mode bakes on `tokenizer_backend: hf` use this path. Chat and VLM rows, `tokenizer_backend: gigatoken`,
fast-tokenizer call overrides, and mismatched Rust truncation, padding or special-token settings keep the per-row
map. If `gigatoken` is missing, fails the probes or is turned off with `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake
encodes with `encode_batch_fast`, the encoder of head `e7e4414b`, which gained 1.8051 on this row; this fall-back
was not measured at the final code. `compare.log` logs no encoder name.

Each bake first checks its own `gigatoken` call on base Halo's probes, and `batch_digests` matched on every repeat;
probes cannot prove parity for every corpus or version. In `competition/development_benchmarks/unicode_parity.log`,
sweeping 1,111,936 non-surrogate code points from `U+0080` up and 20 new Unicode 16.0/17.0 canonical compositions gave
0 divergences on Gemma 4 between `gigatoken` 0.9.0 and `tokenizers` 0.23.1. Some other tokenizers diverged, always on
code points of Unicode 16.0 or later. The per-row form of Megatron-LM's fall-back sends Unicode 16.0/17.0 rows to
`encode_batch_fast` (0 in 100,000 rows). `gigatoken` sizes its thread pool to the CPUs the process may use, one at
worker count 1. Peak memory and train time were not measured. Train steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
