# Submission
## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-nemotron) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

This entry shares code outside `competition/` with `opt-hf` (`e7e4414b`, `8e9c538a`, `41a1b4a5`; review fixes
`a4c68bbd` at `16c4312d`). Before, each map worker unpickled its own tokenizer copy and encoded one row at a time via
the wrapper. Five changes to the dataset preparation that `scripts/before_training/prepare_dataset.py` runs speed text
tokenization, matching `db5cca3f` on `batch_digests` every repeat:

1. Text-mode bakes on `tokenizer_backend: hf` run in one process in `halo/data/preprocessed/tokenization.py`, where
   `build_text_batch_processor` (`halo/data/pipeline/text_rows.py`) splits 16,384-row batches across 16 threads that
   call Rust `encode_batch_fast` without character offsets into Arrow list columns.
2. `valid_token_rows` in `halo/data/pipeline/rejected_rows.py` finds rejected rows from the `input_ids` and
   `attention_mask` Arrow columns instead of a filter map that decodes rows to Python lists.
3. `halo/data/pipeline/coordinated_map.py` passes Halo's cache filename as `new_fingerprint` on coordinated `Dataset`
   maps and filters so `datasets` skips pickling the callable to hash it.
4. `find_text_bake_gigatoken` tests `gigatoken` 0.9.0 via `_gigatoken_divergence` on base Halo's probe texts
   (`build_equivalence_probes`). `encode_text_rows_gigatoken` then encodes a batch in one `encode_batch` call, appends
   `<|im_end|>`, and marks rejected rows with NumPy. The row pins `tokenizer_backend: hf`; behind it the bake encodes
   with gigatoken, which the competition FAQ allows when the token ids stay the same, and we disclose it here.
5. `_map_arrow_batches` maps `Value` text in `arrow` format and restores format via `transmit_format`. `_text_rows`
   checks UTF-8 and hands Arrow buffers via `awkward` 2.12.0 `from_arrow` to `gigatoken` without Python strings.
   `valid_token_rows` reduces masks via `np.logical_or.reduceat`. Applying Megatron-LM PR #8294's fallback per row,
   Unicode 16.0/17.0 rows use `encode_batch_fast`, `_encoder_identity` versions keys, and `tests/cpu/data/` checks them.

## Result

Both rows speed up, so we enter data processing, as the organisers asked on Dec 6 (Discord #support). Measured on
`nemotron-3.5-lightning-data-processing-cpu16` (`HuggingFaceFW/fineweb-edu` `sample-10BT`) with
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24` on 16 pinned CPUs of a CPU-only Modal container
(`nproc` 18, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), 1 warm-up, 3 cold repeats, `seed` `null`: 3,403.8 rows/s
at base, 14,836.8 at head `bb32e87f`, gain 4.3589 or +335.89%. Its base ran below this row's base on our GPU hosts
(3,682.8 and 4,468.5 rows/s), so the gain may read higher than on a GPU node.

Every repeat passed `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`. Median launch-to-exit fell from 53.0
s to 33.0 s with a 32.7 s head warm-up, saving 20.0 s, and median CPU share fell from 0.71 to 0.18. On
`nemotron-3.5-lightning-tokenization-cpu16` the same code gained 5.1483 at `16c4312d` (HF Jobs) and 5.1126 in a second
container. This row's ablations gained 1.3637 at `e7e4414b` and 3.3856 at `8e9c538a`. The seven entered rows span 4.2663
to 6.6605; second containers on four tokenization rows gained 4.0682 to 6.0383 (cancelled on three).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run in the public Halo image from clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and branch
`opt-nemotron` on `https://github.com/shiran-yu/halo`, each with its own `--root` scratch directory on 16 pinned
CPUs. The row does no GPU work, so `run.hardware` is empty. Cold downloads were untimed, and `run.minutes` is `null`.

## What it builds on

We reuse Halo, HF `tokenizers`, `datasets`, PyArrow, NumPy, `gigatoken` 0.9.0 (Marcel Rød, MIT,
`https://github.com/marcelroed/gigatoken`), and `awkward` 2.12.0 (Scikit-HEP, BSD-3-Clause,
`https://github.com/scikit-hep/awkward`). Base Halo's `tokenizer_backend: gigatoken` runs `gigatoken` after
`_verify_backend_equivalence`; forced on in one line (official base `db5cca3f` `hf` vs base+`gigatoken` `4c8c8831`,
separate Modal container, not paired with `opt-hf`'s 6.6605 HF Jobs run, not measured on this row), it gained 1.9806 on
`qwen3-4b-tokenization-cpu16` (`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`). Item 4
reuses `_equivalence_probes` (now `build_equivalence_probes`) and adds `_gigatoken_divergence` on the bake's call.
Megatron-LM (`https://github.com/NVIDIA/Megatron-LM`) runs `gigatoken` behind HF (PR #6514) and routes Unicode 17 calls
to HF (PR #8294). We added batched `hf`, Arrow handoff, NumPy pass, row filter, and per-row Unicode 16.0/17.0 guard.

## Limits

This path covers text bakes on `tokenizer_backend: hf`. Chat and VLM rows, `tokenizer_backend: gigatoken`, fast-call
overrides, and Rust tokenizers differing in truncation, padding, or special-token splitting keep the row map. When
`gigatoken` is missing, fails load or probes, or is off via `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake encodes with
`encode_batch_fast`, the encoder of head `e7e4414b`, which gained 1.3637 on this row; this fall-back was not measured
at the final code. Bake errors raise. `compare.log` logs no encoder; `gigatoken` sizes its pool to CPUs the process
may use, 1 thread at worker count 1. Peak memory and training time were not measured, and training steps are untouched.

Over 1,111,936 code points and 20 Unicode 16.0/17.0 compositions, `gigatoken` 0.9.0 and `tokenizers` 0.23.1 diverge on
Nemotron at 13 Unicode 16.0+ code points (`unicode_parity.log`). Taking Megatron-LM PR #8294's per-call fallback per
row, Unicode 16.0/17.0 rows use `encode_batch_fast` (bake not rerun on the sweep). The 100,000-row sample holds none,
versioned keys re-bake on upgrades, and IDs match on probes and `batch_digests`, not shown on every input.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
