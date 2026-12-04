# Development benchmarks

The three runs behind "How we found it" in the writeup: each script as it ran (ruff-formatted, with a `ruff: noqa`
line added) and its log. They ran on Modal H100 containers on 2026-12-02, on 16 pinned CPUs, with the Qwen3 row's
FineWeb-Edu sample. They are not kit measurements. "M2" is the batched path before its Arrow build.

| Script | Log | What it backs |
|---|---|---|
| `modal_encode_bench.py` | `encode3_h100.log` | The table: 16 threads sharing one tokenizer, 16 processes each unpickling its own copy, 16 processes sharing one forked tokenizer (100,000 documents) |
| `modal_tokenizer_variants.py` | `tokenizer_variants.log` | A tokenizer built from the Hub id, a pickle or the file costs the same CPU time (20,000 documents) |
| `modal_encode_ab.py` | `encode_ab.log` | The Arrow build against M2's NumPy pass (100,000 documents) |

They read the sample from a Modal volume that an earlier kit run filled, and two of them mount a local checkout of the
fork as it was that day (`HALO_CHECKOUT`), so they document the measurements and are not a step of the reproduction.
Local paths, Modal app URLs and the local key wrapper in the run line were removed from the scripts and logs; nothing
else was changed.
