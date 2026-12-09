# Submission
## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-hf) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

In base Halo, `prepare_dataset.py` ran 16 `hf` workers on `qwen3-4b-tokenization-cpu16` that each unpickled its own
`Qwen2Tokenizer` copy and encoded row by row, decoded rows to drop empty text, and `datasets` pickled the map callable.
Our patch's `build_text_batch_processor` splits 16,384-row batches across threads in one process via `encode_batch_fast`
without offsets, appends `<|im_end|>`, and writes Arrow columns; `valid_token_rows` checks masks via NumPy `reduceat`,
`coordinated_map.py` sets `new_fingerprint`, and `_map_arrow_batches` maps `Value` text via `with_format("arrow")` while
`transmit_format` gives the output the input's format back and `Json` keeps Python rows.

With `gigatoken` installed, `find_text_bake_gigatoken` in `halo/data/preprocessed/tokenization.py` probes it via
`encode_text_rows_gigatoken` on base Halo's probes and encodes via `encode_batch` over `awkward`'s `from_arrow` view
after `_text_rows` validates UTF-8. Per Megatron-LM's `_GigatokenTokenizer` fallback, `_unicode_16_17_rows` sends
Unicode 16.0/17.0 rows to `encode_batch_fast` and finds none in the sample, so each Qwen3 batch is one `gigatoken`
call. Load or probe errors, mismatches, and `HALO_TEXT_BAKE_GIGATOKEN=0` run `encode_batch_fast`, bake or `hf` errors
raise, and `_encoder_identity` keys encoder and version. The row pins `tokenizer_backend: hf`, and behind it the bake
encodes with `gigatoken`, which the competition FAQ allows when token IDs stay the same, and we disclose it here.

## Result

Row `qwen3-4b-tokenization-cpu16` measures `text-tokens/s` on `HuggingFaceFW/fineweb-edu` `sample-10BT` with
`Qwen/Qwen3-4B-Instruct-2507` on CPUs `0-15` of a 192-CPU Hugging Face Jobs `h200` container, image `hopper-1.3.0`. No
GPU work, so `run.hardware` is empty and `seed` null. Base `db5cca3f` and head `803166d8`, merging `a4c68bbd`, ran one
warm-up and 3 interleaved cold repeats per side in `6b132efc5f905d9800573329` on the whole sample: 2,991,494.7 without,
19,924,840.6 with the change, gain 6.6605, or +566.05%. Base repeats ran 2,580,712.2 to 3,034,266.6 `text-tokens/s`,
head 18,922,272.4 to 23,515,579.6, a 0.3753 noise margin (four times their median deviation over both sides). A second
container at the same head, `6b144e0f5f905d98005c0d75`, measured 3,610,844.2 and 21,803,226.6, gain 6.0383 (margin
0.0429); a third on Modal (`ap-NyokjpwBzG0ZTDo45yv0oH`, same code, `kit_modified`) gained 5.7641: base `51f86762` set
`tokenizer_backend: gigatoken`, but the kit rendered head's config for both sides, so base never switched and 5.7641 is
valid only as `opt-hf` vs `hf`. Repeats passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`. Launch
fell 53.1 to 23.3 s (21.8 s warm-up); CPU share (CPU s per pinned CPU and s) fell 0.61 to 0.10 by tree and cgroup.

In `competition/ablations/`, head `e7e4414b` without `gigatoken` gained a 1.5407 median. At `8e9c538a`, `gigatoken`
raised that to 4.8392 over 4.7999 to 7.1114, with 7.1114 among five of 21 runs at 0.33 to 0.49 base share against 0.59
to 0.75. One Qwen3 data-processing run there gained 3.9755. `arrow-read-qwen3-4b-tokenization-cpu16/` measured
`41a1b4a5` against `8e9c538a`: medians 15,785,228.6 and 21,492,786.2 `text-tokens/s`, 1.000 within a 0.6896 margin.
Seven track runs on 192 or 224-CPU containers at 0.59 to 0.73 base share span 4.2663 to 6.6605; second containers on
four rows gained 4.0682 to 6.0383, each lower, and were cancelled on the other three. Before review fixes (`41a1b4a5`),
first runs span 3.4931 to 6.4044, second 6.4078 to 10.4739, 5 of 7 at 0.32 to 0.49 base share; we did not measure why.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Run this command in the Halo image from clean checkouts of `base_commit` and of public-fork branch `opt-hf`, each with
its own `--root`, on 16 CPUs of an `H200` host with no GPU work. Cold downloads were untimed, so `run.minutes` is null.

## What it builds on

Base Halo in `whitecircle/halo`, its `tokenizer_backend: gigatoken` probe set, and its probe check. Forced on in one
line (official base `db5cca3f` `hf` vs base+`gigatoken` `4c8c8831`, separate Modal container, not paired with `opt-hf`'s
HF Jobs 6.6605 run), that backend gained 1.9806 on this row
(`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`). Megatron-LM
(`https://github.com/NVIDIA/Megatron-LM`) uses `gigatoken` behind HF tokenizers in PR `#6514` and falls back on Unicode
17 calls in `_GigatokenTokenizer` from PR `#8294`. Encoding uses `gigatoken` 0.9.0 (Marcel Rød, MIT,
`https://github.com/marcelroed/gigatoken`) and `awkward` 2.12.0 (Scikit-HEP, BSD-3-Clause,
`https://github.com/scikit-hep/awkward`). We add batching, `_gigatoken_divergence` on Halo's probes with fall-back to
`encode_batch_fast`, per-row Unicode 16.0/17.0 guard and measured ranges, NumPy pass, Arrow filter and read, and keys.

## Limits

Raw-text `hf` bakes take the batched path, while chat, VLM, `tokenizer_backend: gigatoken`, wrapper overrides and
mismatched Rust tokenizers keep the per-row map. When `gigatoken` is missing, fails on load or probes, diverges, or
is off via `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake uses `encode_batch_fast`, the encoder of head `e7e4414b`, which
gained 1.5407 here, a fall-back unmeasured at the final code. `compare.log` logs no encoder, `gigatoken` sizes its pool
to the CPUs the process may use and uses 1 thread at 1 worker, peak memory is unmeasured, and training is untouched.

In `competition/development_benchmarks/unicode_parity.log`, a sweep compared `gigatoken` 0.9.0 with `tokenizers` 0.23.1
over 1,111,936 non-surrogate code points from U+0080 up and 20 new Unicode 16.0/17.0 compositions. On `Qwen2Tokenizer`,
3 code points and 20 of 40 `NFC`-touched composition texts differed, all Unicode 16.0 or later. The bake sends Unicode
16.0/17.0 rows to `encode_batch_fast` and was not rerun on the sweep, the 100,000-row sample holds none, parity was
checked at those versions on the seven tokenizers only, and versioned cache keys re-bake on upgrades.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
