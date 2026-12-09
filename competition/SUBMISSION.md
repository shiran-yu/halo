# Submission
## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: tokenization
- Reference row: mistral-small-4-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-mistral) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

At `db5cca3f`, `scripts/before_training/prepare_dataset.py` tokenizes `mistralai/Mistral-Small-4-119B-2603` text
across 16 workers that each unpickle `TokenizersBackend` BPE and call its wrapper per row, decodes rows to Python
lists to drop rejected rows, and pickles map callables for cache keys. Outside `competition/`, `opt-mistral`,
measured at its merge `986ca4ee` of `a4c68bbd`, holds the same files as `opt-hf` and the other five track branches.

In `halo/data/preprocessed/tokenization.py`, text-mode `hf` bakes run in 1 process over 16,384-row batches, while
`_encoder_identity` in `halo/data/pipeline/text_rows.py` keys the cache by encoder and version without thread count.
`valid_token_rows` in `halo/data/pipeline/rejected_rows.py` checks Arrow lengths and `attention_mask` slices via
`np.logical_or.reduceat`, and `halo/data/pipeline/coordinated_map.py` passes `new_fingerprint` without pickling.

`find_text_bake_gigatoken` and `_gigatoken_divergence` in `tokenization.py` test `encode_text_rows_gigatoken` on base
Halo's `_equivalence_probes` in `halo/model_loading/tokenizer_backend.py`, which we renamed `build_equivalence_probes`.
If ids match, `build_text_batch_processor` takes Megatron-LM's per-call `_GigatokenTokenizer` fallback idea per row,
over every Unicode 16.0/17.0 code point, all 13 Mistral Small 4 divergences among them, and sends rows holding one to
`encode_batch_fast`. `_map_arrow_batches` streams `Value` text columns via `awkward.from_arrow` without Python strings
into one `gigatoken` `encode_batch` call, cutting unpacked overflow, appending Mistral's `</s>` token, and marking
rejected or missing-column rows in NumPy. If `gigatoken` is absent, fails to load or diverges on probes, which the
bake logs, or is off via `HALO_TEXT_BAKE_GIGATOKEN=0`, 16 threads share one Rust tokenizer via `encode_batch_fast`,
while Hugging Face or in-bake errors raise. The row pins `tokenizer_backend: hf`. Behind it the bake encodes with
`gigatoken`, which the competition FAQ allows when the token ids stay the same, and we disclose it here.

## Result

Measured on `mistral-small-4-tokenization-cpu16` over 100,000 pinned `HuggingFaceFW/fineweb-edu` `sample-10BT` rows with
Mistral Small 4's null-normalizer BPE tokenizer on CPUs 0 to 15 of a 192-CPU Hugging Face Jobs `h200` container in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, H200 unused, 3 interleaved cold launches per side after 1 warm-up. Whole
sample: 4,204,542.2 text-tokens/s at `db5cca3f` to 21,197,007.8 text-tokens/s at `986ca4ee`, the merge of `a4c68bbd`,
gain 5.0415 or +404.15%, in job `6b1338515f905d9800576027`; a second container was cancelled mid-run.

The bake uses no seed, and every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`. Median
launch-to-exit time fell from 42.6 s to 22.6 s, with a 23.2 s head warm-up, saving 19.9 s in the clock and 20.0 s from
launch to exit. Median CPU share, CPU seconds in the clock per pinned CPU and second, fell from 0.71 to 0.09. On this
row, `e7e4414b` without `gigatoken` gained 1.3709, the median of 3 runs, `8e9c538a` without Arrow reads gained 3.6928,
the median of 3 runs from 3.4896 to 9.0931, and `41a1b4a5` before review fixes gained 5.1073 and 8.1346 in two runs, the
second with the base on under half its CPUs, cause not measured. Across the seven tracks' runs at `a4c68bbd`, gains
span 4.2663 to 6.6605 in `submission.yaml` `notes`, and second containers on four 4.0682 to 6.0383 (cancelled on three).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Run inside the Halo image on clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and `opt-mistral` with
separate `--root` paths. A cold run from an empty scratch root and Hub cache was not timed, so `run.minutes` is null.

## What it builds on

We reuse Halo and image packages: `gigatoken` 0.9.0 (Marcel Rød, MIT) for batch BPE and `awkward` 2.12.0 (Scikit-HEP,
BSD-3-Clause) for `from_arrow` views. Base Halo's `tokenizer_backend: gigatoken` provides `_verify_backend_equivalence`
and `_equivalence_probes`; forced on in one line (official base `db5cca3f` `hf` vs base+`gigatoken` `4c8c8831`, separate
Modal container, not paired with `opt-hf`'s 6.6605 HF Jobs run, not measured on this row), it gained 1.9806 on
`qwen3-4b-tokenization-cpu16` (`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`). Megatron-LM
`tools/preprocess_data_fast.py` (PR #6514) uses `gigatoken` behind HF; `_GigatokenTokenizer` (PR #8294) routes Unicode
17 to HF.

## Limits

Only text-mode bakes on `tokenizer_backend: hf` batch. Chat and vision-language rows, `tokenizer_backend: gigatoken`,
and tokenizers overriding `PreTrainedTokenizerFast` call methods or differing in Rust truncation, padding, or
special-token flags keep per-row calls. Over 1,111,936 non-surrogate code points from `U+0080` up and 20 canonical
compositions new in Unicode 16.0/17.0 in `competition/development_benchmarks/unicode_parity.log`, `gigatoken` 0.9.0
and `tokenizers` 0.23.1 differ on Mistral Small 4 for 13 code points, all Unicode 16.0 or later. Our per-row form of
Megatron-LM's fallback sends Unicode 16.0 or 17.0 rows to `encode_batch_fast`, with none in the 100,000-row sample
and the bake not rerun over the sweep. Parity is checked on probes, `batch_digests`, and these versions only.

On missing `gigatoken`, load/probe failure, or `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake uses `encode_batch_fast` (head
`e7e4414b`, gain 1.3709 here; fallback unmeasured at final code). `compare.log` omits encoder names, and `gigatoken`
sizes its pool to allowed CPUs (1 thread at 1 worker). On `mistral-small-4-data-processing-cpu16` (adding packing and
saving), `8e9c538a` gained 3.3051 in 1 run (3,384.0 to 11,184.4 rows/s), stage shares unmeasured, no rerun at
`a4c68bbd`. Peak memory is unmeasured, and training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
