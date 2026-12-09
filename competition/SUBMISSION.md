# Submission
## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gpt-oss-20b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @shiran-yu · [writeup](https://huggingface.co/spaces/shiran-yu/halo-opt-gpt-oss) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

Branches `opt-gigatoken` (`e7e4414b`, `8e9c538a`, `41a1b4a5`) and `opt-review-fixes` (`a4c68bbd`) merge into
`opt-gpt-oss` at `52b78cf4` (matching `a4c68bbd`/`opt-hf` outside `competition/`). Five changes speed up
`scripts/before_training/prepare_dataset.py` text bakes (`batch_digests` match base every repeat); `gigatoken` runs
after matching `openai/gpt-oss-20b` (`null` normalizer, `Isolated` `Split` + `ByteLevel`, `<|return|>` `eos_token`) on
Halo's probes. `rows.yaml` notes Halo's `tokenizer_backend: gigatoken` matched `hf` on a smaller sample and was not
faster; forced on in one line (official base `db5cca3f` `hf` vs base+`gigatoken` `4c8c8831`, separate Modal container,
not paired with `opt-hf`'s 6.6605 HF Jobs run, not measured on this row), it gained 1.9806 with equal digests on
`qwen3-4b-tokenization-cpu16` (`competition/ablations/halo-gigatoken-backend-qwen3-4b-tokenization-cpu16/`).

At base `db5cca3f`, 16 forked workers each unpickled BPE tables and called Python per document. From `e7e4414b`, text
bakes on `tokenizer_backend: hf` run in one process (`halo/data/pipeline/text_rows.py`): 16,384-row batches split across
worker threads sharing one Rust tokenizer, calling `encode_batch_fast` without offsets into Arrow list columns;
`halo/data/pipeline/rejected_rows.py` checks Arrow columns, and `coordinated_map.py` passes the cache name as
`new_fingerprint`. From `8e9c538a`, the bake probes `gigatoken` 0.9.0 on base Halo's probe set and, where ids match,
encodes each batch in one `encode_batch` call; NumPy cuts, appends `<|return|>` and marks empty rows. From `41a1b4a5`,
it maps `Value` text columns in `arrow` format so `gigatoken` reads UTF-8 via `awkward` 2.12.0's `from_arrow` without
Python strings, and `rejected_rows.py` checks `attention_mask` with one NumPy `reduceat`. Review fixes through
`a4c68bbd` move `find_text_bake_gigatoken` to `halo/data/preprocessed/tokenization.py` and probe via the bake's own
`gigatoken` call (falling back on probe errors); route Unicode 16.0/17.0 rows to `encode_batch_fast` (after Megatron-LM
PR #8294's per-call fall-back); emit rejection rows for batches missing the text column; and name encoder and version in
the cache key. On missing `gigatoken`, load/probe errors, or `HALO_TEXT_BAKE_GIGATOKEN=0`, it keeps `encode_batch_fast`;
HF tokenizer or in-bake errors raise. The row pins `tokenizer_backend: hf`; behind it the bake encodes with `gigatoken`,
which the competition FAQ allows when token ids stay the same, and we disclose it here.

## Result

Measured on `gpt-oss-20b-tokenization-cpu16` over the kit's pinned text sample from `HuggingFaceFW/fineweb-edu`
`sample-10BT`. Base `db5cca3f` and head `52b78cf4` in job `6b1339e2dccc34da944f7de5` ran in a Hugging Face Jobs `h200`
container from `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs, 0 to 15 of 224, with no GPU work, empty
`run.hardware`, null `seed`, 1 warm-up and 3 interleaved cold repeats per side. Whole sample: 4,113,497.3 text-tokens/s
on base, 18,741,721.0 with the change, gain 4.5562, or +355.62%; a second container was cancelled mid-run.

Every repeat passed `inputs`, `batch_digests`, `cold_launches` and `whole_launch`. Median launch-to-exit time fell from
40.3 s to 21.3 s, saving 19.0 s, with a 21.6 s head warm-up launch. In `competition/ablations/`, at `41a1b4a5` before
the review fixes, it gained 4.8459 and 7.4747 in two runs, the second with the base on under half its CPUs, cause not
measured. At `8e9c538a` without the Arrow-format read, `gpt-oss-20b` gained a median 3.6452 over three runs that ranged
from 3.4359 to 8.2523 on tokenization and 3.4057 on data-processing; at `e7e4414b` without `gigatoken`, it gained a
median 1.4372. All seven tracks span 4.2663 to 6.6605 (base CPU share 0.59 to 0.73), second containers on four 4.0682 to
6.0383 (cancelled on three); at `41a1b4a5` first runs 3.4931 to 6.4044, second 6.4078 to 10.4739.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

In the Halo image on at least 16 CPUs (`run.minutes` is null, cold downloads untimed), measure `base_commit` and this
branch, or run `compare.py run gpt-oss-20b-tokenization-cpu16 --base <base_commit> --root <root>` and then `report`.

## What it builds on

Base Halo's `tokenizer_backend: gigatoken` (`GigatokenTokenizerProxy`, `_equivalence_probes` in
`halo/model_loading/tokenizer_backend.py`), encoding per row after its probe check. Hugging Face `tokenizers`,
`datasets` (`map`) and `pyarrow`. `gigatoken` 0.9.0 by Marcel Rød, MIT (`https://github.com/marcelroed/gigatoken`),
`awkward` 2.12.0 by Scikit-HEP, BSD-3-Clause (`https://github.com/scikit-hep/awkward`), and Megatron-LM (PR #6514,
`tools/preprocess_data_fast.py`, `gigatoken` behind HF; PR #8294, `_GigatokenTokenizer`, Unicode 17 HF fall-back).

## Limits

Text-mode bakes on `tokenizer_backend: hf` take the batched path; chat and VLM rows, `tokenizer_backend: gigatoken`,
tokenizers overriding the fast wrapper's call, and Rust tokenizers whose truncation, padding or special-token rules
differ keep the per-row map, while `Json` columns use Python batches. When `gigatoken` is missing, fails the probes
or is turned off with `HALO_TEXT_BAKE_GIGATOKEN=0`, the bake encodes with `encode_batch_fast`, the encoder of head
`e7e4414b`, which gained 1.4372 on this row; this fall-back was not measured at the final code.

Parity is checked on probes and `batch_digests`, not every corpus or version. Over 1,111,936 non-surrogate code points
from U+0080 up and 20 new Unicode 16.0/17.0 compositions (`competition/development_benchmarks/unicode_parity.log`),
`gigatoken` 0.9.0 and `tokenizers` 0.23.1 matched here and diverged elsewhere only on Unicode 16.0+ characters; our
per-row guard (after Megatron-LM PR #8294) sends them to `encode_batch_fast`; the bake was not rerun on the sweep,
the 100,000-row sample holds none, and version changes re-bake. `compare.log` omits bake logs; `gigatoken` uses
allowed CPUs (one thread at 1 worker); peak memory and GPU train time were not measured; training steps are untouched.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
