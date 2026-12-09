# Submission
## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: tokenization
- Reference row: muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-meta) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

This partner-track branch holds the same code outside `competition/` as our `opt-hf` entry and claims no uniqueness.
At base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, a raw-text bake on `tokenizer_backend: hf` ran 16
`datasets` workers that each unpickled the Muse Glimmer 30B tokenizer and called its wrapper row by row; a filter
map decoded token columns to Python lists to drop empty rows, and `datasets` pickled the callable to hash it.

Change 1 tokenizes in one process in `halo/data/pipeline/text_rows.py`. Its `build_text_batch_processor` splits
16,384-row batches across worker-count threads calling Rust `encode_batch_fast` without offsets into Arrow columns.
Change 2 checks rejected rows on Arrow columns (`valid_token_rows`, `rejected_rows.py`) and rewrites only when a row
drops. Change 3 passes Halo's cache name as `new_fingerprint` in `coordinated_map.py` to skip pickling.

In `halo/data/preprocessed/tokenization.py`, Change 4 encodes with `gigatoken` 0.9.0 when its ids match the tokenizer's
on the probe set; one gigatoken `encode_batch` call encodes each batch, and NumPy truncates, appends EOS and fills
rejected rows. Change 5, the Arrow-format read (`_map_arrow_batches`), checks UTF-8, exposes `Value` buffers via
`ak.from_arrow` without Python strings, restores format via `transmit_format`, and reduces masks with `reduceat`. Since
the review fixes, `find_text_bake_gigatoken` and `_gigatoken_divergence` probe through `encode_text_rows_gigatoken` on
`build_equivalence_probes`; `_unicode_16_17_rows`, our per-row form of Megatron-LM's fallback, sends Unicode 16.0 and
17.0 rows to `encode_batch_fast`; and `_encoder_identity` keys the cache by encoder and versions, not thread count.
Load or probe failures, missing gigatoken or `HALO_TEXT_BAKE_GIGATOKEN=0` keep `encode_batch_fast`, while Hugging Face
tokenizer errors on the probes and errors during the bake raise. The row pins `tokenizer_backend: hf`; behind it the
bake encodes with gigatoken, which the FAQ allows when token IDs stay bit-identical, and we disclose it here.

## Result

Measured on `muse-glimmer-30b-tokenization-cpu16` (`HuggingFaceFW/fineweb-edu` `sample-10BT`,
`meta-models/Muse-Glimmer-30B`): base `db5cca3f` and head `706c1f23` (merge of `a4c68bbd`) in one HF Jobs `h200`
container on 16 pinned CPUs (0 to 15 of 192, no GPU work, 1 warm-up, 3 interleaved cold repeats/side, null seed). Whole
sample: 3,683,049.4 base, 16,658,432.5 head text-tokens/s, gain 4.5230 (+352.30%); second container cancelled.

In `competition/results/muse-glimmer-30b-tokenization-cpu16/`, every repeat passed `inputs`, `batch_digests`,
`cold_launches` and `whole_launch`. Median launch time fell from 44.9 s to 23.9 s and saved 21.0 s (21.4 s in the
tokenize stage); CPU share fell from 0.70 to 0.09. In `competition/ablations/` at `41a1b4a5`, before the review fixes, a
224-CPU run gained 3.4931 and a 192-CPU run 10.4739, the second with the base on under half its CPUs, cause not
measured. At `8e9c538a`, before the Arrow-format read and review fixes, three runs gave median 3.7643 (3.4346 to 5.4907)
here and one gave 3.0980 on the data-processing row. Head `e7e4414b` without gigatoken gained a median 1.4842. Our seven
tracks' runs at `a4c68bbd` gain 4.2663 to 6.6605, second containers on four 4.0682 to 6.0383 (cancelled on three).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

Run in the public Halo image from clean checkouts of `base_commit` and branch `opt-meta` at
`https://github.com/shiran-yu/halo`, with separate `--root` directories on local disk and no GPU work. Measured
head launches took a median 23.9 s (warm-up 24.0 s); an empty-cache run was not timed, so `run.minutes` is null.

## What it builds on

Base Halo's probe set (`_equivalence_probes`, renamed `build_equivalence_probes`) and `_verify_backend_equivalence`
(raising on divergence) are in `tokenizer_backend.py`; forced on in one line (official base `db5cca3f` `hf` vs
base+`gigatoken` `4c8c8831`, separate Modal container, not paired with `opt-hf`'s HF Jobs 6.6605 run, not measured on
this row), that backend gained 1.9806 on `qwen3-4b-tokenization-cpu16`
(`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`). NVIDIA Megatron-LM
(`https://github.com/NVIDIA/Megatron-LM`) uses gigatoken in PR #6514 and routes Unicode 17 inputs to HF in PR #8294. We
call `gigatoken` 0.9.0 (Marcel Rød, MIT, `https://github.com/marcelroed/gigatoken`) and `awkward` 2.12.0 (Scikit-HEP,
BSD-3-Clause, `https://github.com/scikit-hep/awkward`), whose `from_arrow` exposes Arrow buffers.

## Limits

Only text-mode `hf` bakes take this path; chat/VLM rows, `tokenizer_backend: gigatoken`, tokenizers overriding/binding a
fast-call step, and Rust tokenizers differing from the wrapper on truncation, padding or special tokens keep the per-row
map, and `Json` columns use Python batches without Arrow-format read. Without gigatoken, on load/probe failure, or with
`HALO_TEXT_BAKE_GIGATOKEN=0`, it uses `encode_batch_fast` (head `e7e4414b`, gain 1.4842 here; fall-back unmeasured at
final code). `compare.log` omits the encoder, gigatoken uses allowed CPUs (1 thread at worker count 1), peak memory was
not measured, and training steps are untouched.

Parity between `gigatoken` 0.9.0 and `tokenizers` 0.23.1 is checked on the probes and by `batch_digests` on all
100,000-row sample repeats, not on every corpus or version. Sweeping 1,111,936 non-surrogate code points from `U+0080`
up and 20 Unicode 16.0 and 17.0 compositions (`unicode_parity.log`) found 1 difference at `U+11DE6` (Unicode 17.0,
`DerivedAge.txt` 17.0). `_unicode_16_17_rows` (Megatron-LM's fallback per row) sends Unicode 16.0 and 17.0 rows to
`encode_batch_fast` in code, the sample holds none, and the bake was not rerun over the sweep.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
