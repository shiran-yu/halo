# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): inkling2-small-data-processing-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

Row `inkling2-small-data-processing-cpu16` clocks `scripts/before_training/prepare_dataset.py` with unchanged `trl`
`_pack_bfd` packing and saving with matching batch digests every repeat. First, in `halo/data/pipeline/text_rows.py`,
`build_text_batch_processor` tokenizes text-mode `hf` bakes in one process on 16 threads over 16,384-row batches via
`encode_batch_fast` to Arrow columns without offsets, where base unpickled `Inkling-2-Small`'s tokenizer in 16 workers
for per-row calls. Second, `valid_token_rows` in `rejected_rows.py` filters on Arrow columns instead of decoding every
row to Python lists. Third, `coordinated_map.py` sets `new_fingerprint` to Halo's cache key to skip `dill`. Fourth,
`gigatoken` encoded the same ids faster than `encode_batch_fast` in `competition/encoder_comparison/`, so where it
matches the tokenizer on Halo's probe set, as `find_text_bake_gigatoken` checks, the bake makes one `encode_batch`
call per batch. NumPy appends the EOS token `<|content_model_end_sampling|>`, cuts unpacked bakes, and marks rejected
rows while `_pack_bfd` truncates overflow. The row pins `tokenizer_backend: hf`, and behind it the bake encodes with
`gigatoken`, which the FAQ allows for bit-identical ids, and we disclose it here. Fifth, `gigatoken` reads `Value` text
columns' UTF-8 bytes via an `awkward` view of the Arrow buffers, with no Python string per document, while `Json`
columns keep Python batches and invalid UTF-8 raises. The rejected-row check reduces masks with one NumPy `reduceat`.

Per Megatron-LM PR #8294, `_unicode_16_17_rows` flags Unicode 16.0 or 17.0 rows so `process_batch` encodes them via
`encode_batch_fast` and restores order. `_encoder_identity` keys encoder versions without thread count, and missing
text columns emit rejection rows. Only `HALO_TEXT_BAKE_GIGATOKEN=0`, missing `gigatoken`, load errors, or probe
failures in `_gigatoken_divergence` fall back to `encode_batch_fast`, while HF tokenizer or bake errors raise. This
partner-track entry shares `opt-hf`'s code with no uniqueness claim and merges `a4c68bbd` at `c5300dad` after
`e7e4414b`, `8e9c538a`, and `41a1b4a5` on `opt-gigatoken` and `6abd7094` to `a4c68bbd` on `opt-review-fixes`.

## Result

Input rows per second over the cold packed text bake of `HuggingFaceFW/fineweb-edu` `sample-10BT` with
`thinkingmachines/Inkling-2-Small`, whose tokenizer `Inkling-2-Mini` shares, via `compare.py run` in a 192-CPU Hugging
Face Jobs `h200` container on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Each side ran on 16 CPUs 0-15 with no H200
work, 1 warm-up and 3 interleaved repeats against base `db5cca3f`, with no seed. Whole sample: 3,020.0 rows/s base,
14,082.5 rows/s head, gain 4.6631, +366.31%, outside the kit's noise margin; a second container gained 4.1809.

Every repeat at `c5300dad` in job `6b132f0bdccc34da944f4bc1` passed `inputs`, `batch_digests`, `cold_launches`, and
`whole_launch`. Median launch time fell from 50.1 to 25.5 s, saving 24.6 s, and CPU share fell from 0.62 to 0.12. Head
`e7e4414b`, without `gigatoken` encode or Arrow read, had a 1.4095 3-run median; `8e9c538a`, adding `gigatoken` encode,
gained 3.2609 (3-run median, 3.2426 to 3.4490), and 3.7627 on `Inkling-2-Small` tokenization. Alone from `8e9c538a` to
`41a1b4a5`, Arrow read gained 1.2678 from 12,498.4 to 15,845.3 rows/s outside a 0.1065 margin. At `41a1b4a5`, before
review fixes, 2 runs gained 4.2816 and 9.7531, the second with the base on under half its CPUs, cause not measured. The
7 entered `a4c68bbd` merges gained 4.2663 to 6.6605, second containers on four 4.0682 to 6.0383 (cancelled on three).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` from clean checkouts of `base_commit` and branch
`opt-inkling`, each with its own `--root` on at least 16 CPUs. Because the row uses CPUs only, `run.hardware` is empty,
and `run.minutes` is null because no cold run from an empty scratch root and cache was timed.

## What it builds on

Pinned Halo packages, chiefly `gigatoken` 0.9.0 by Marcel Rød under MIT at `https://github.com/marcelroed/gigatoken`
and `awkward` 2.12.0 by Scikit-HEP under BSD-3-Clause at `https://github.com/scikit-hep/awkward`. Base Halo shipped
the probe set `_equivalence_probes`, which we renamed `build_equivalence_probes`, and `_verify_backend_equivalence` for
`tokenizer_backend: gigatoken`. In `tools/preprocess_data_fast.py`, Megatron-LM PR #6514 runs `gigatoken` behind HF
tokenizers, and PR #8294 routes Unicode 17 calls in `_GigatokenTokenizer` to HF. Following the sources the writeup's
Method names, we wrote Halo's batched tokenization, `_gigatoken_divergence`, NumPy truncation, EOS, and rejection pass,
per-row Unicode 16.0/17.0 routing, ranges, Arrow filter, `reduceat`, Arrow read, and map fingerprint.

## Limits

Only text-mode `hf` bakes run batched. Chat, VLM, `tokenizer_backend: gigatoken`, tokenizers overriding or binding
fast-call steps, and Rust tokenizers with differing truncation, padding, or special-token splitting map per row. On
missing `gigatoken`, load or probe failure, or `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake uses `encode_batch_fast`, the
encoder of head `e7e4414b`, which gained 1.4095 here, and this fall-back was not measured at the final code. Peak
memory is unmeasured, `compare.log` omits encoders, `gigatoken` runs 1 thread at 1 worker, and training is untouched.

In `competition/development_benchmarks/unicode_parity.log`, `gigatoken` 0.9.0 and `tokenizers` 0.23.1 had 0 divergences
on `Inkling-2-Small` over 1,111,936 code points from `U+0080` up and 20 Unicode 16.0/17.0 compositions, and diverged
on other competition tokenizers only on Unicode 16.0+ characters, none in the 100,000-row sample. Per Megatron-LM's
fallback idea, sending Unicode 16.0/17.0 rows to `encode_batch_fast` covers those texts from the code and sweep without
a bake rerun. Probes and `batch_digests` do not prove parity across corpora or versions, and versioned keys re-bake.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
