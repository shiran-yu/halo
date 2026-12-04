# ruff: noqa
# Development benchmark, kept as run (ruff-formatted only); see README.md.
"""A/B of exact speed-ups to M2's batched text bake, in one H100 container, CPUs 0-15, Halo's default
TOKENIZERS_PARALLELISM=false: a larger BPE word cache, an Arrow list build instead of fromiter + insert, and one batch
instead of 16k-row batches. Every timed run loads a fresh tokenizer (a cold cache, as a real bake has) and its output
must equal M2's byte for byte. Not an official measurement. Run: keyfob run modal-token-id=MODAL_TOKEN_ID
modal-token-secret=MODAL_TOKEN_SECRET -- .venv/bin/modal run src/modal_encode_ab.py
"""

import os

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHECKOUT = "/home/shiran/code/comps/halo/halo-private"
SAMPLE = (
    "/mnt/halo/reference/qwen3-4b-tokenization-cpu16/data/samples/"
    "HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet"
)
MODEL, REVISION = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
THREADS, BATCH_ROWS, ROUNDS, BIG_CACHE = 16, 16_384, 3, 1_000_000

app = modal.App("halo-encode-ab")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/tmp/hf"})
    .add_local_dir(CHECKOUT, remote_path="/repo", copy=True, ignore=["__pycache__", "**/__pycache__", ".baton"])
)
volume = modal.Volume.from_name("halo-compare", version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, gpu="H100", cpu=18, memory=48 * 1024, timeout=3600)
def ab() -> dict:
    import hashlib
    import json
    import resource
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from tokenizers.models import BPE
    from transformers import AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:THREADS]))
    sys.path.insert(0, "/repo")
    from halo.data.pipeline.text_rows import build_text_batch_processor

    texts = pq.read_table(SAMPLE, columns=["text"]).column("text").to_pylist()
    snapshot = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.jinja"])
    notes = {}

    def fresh(cache):
        tokenizer = AutoTokenizer.from_pretrained(snapshot)
        if cache:
            model = tokenizer.backend_tokenizer.model
            if hasattr(model, "_resize_cache"):
                model._resize_cache(cache)
                notes["cache_method"] = "_resize_cache"
            else:
                spec = json.loads(tokenizer.backend_tokenizer.to_str())["model"]
                merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in spec.pop("merges")]
                vocab = spec.pop("vocab")
                spec.pop("type")
                tokenizer.backend_tokenizer.model = BPE(vocab, merges, cache_capacity=cache, **spec)
                notes["cache_method"] = "rebuild"
        return tokenizer

    def arrow_processor(tokenizer, pool):
        backend, eos_id = tokenizer.backend_tokenizer, tokenizer.eos_token_id

        def encode(chunk):
            is_text = [isinstance(text, str) and bool(text) for text in chunk]
            encodings = iter(
                backend.encode_batch_fast([t for t, k in zip(chunk, is_text) if k], add_special_tokens=False)
            )
            rows = []
            for kept in is_text:
                if kept:
                    ids = next(encodings).ids
                    ids.append(eos_id)
                    rows.append(ids)
                else:
                    rows.append([0])
            ids = pa.array(rows, type=pa.list_(pa.int32()))
            return ids, np.repeat(np.array(is_text, np.int8), np.diff(ids.offsets.to_numpy()))

        def process(batch):
            chunk_texts = batch["text"]
            size = max(1, -(-len(chunk_texts) // (4 * THREADS)))
            parts = list(pool.map(encode, [chunk_texts[s : s + size] for s in range(0, len(chunk_texts), size)]))
            ids = pa.concat_arrays([part[0] for part in parts])
            mask = pa.ListArray.from_arrays(ids.offsets, pa.array(np.concatenate([part[1] for part in parts])))
            return pa.table({"input_ids": ids, "attention_mask": mask})

        return process

    def digest(tables):
        table = pa.concat_tables(tables).combine_chunks()
        h = hashlib.sha256()
        for name in ("input_ids", "attention_mask"):
            column = table.column(name).chunk(0)
            h.update(np.asarray(column.offsets).tobytes())
            h.update(np.asarray(column.values).tobytes())
        return h.hexdigest()[:16], str(table.schema)

    def cpu():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime

    def run(name, cache, kind, batch_rows):
        tokenizer = fresh(cache)
        pool = ThreadPoolExecutor(THREADS) if kind == "arrow" else None
        process = (
            arrow_processor(tokenizer, pool)
            if kind == "arrow"
            else build_text_batch_processor(
                tokenizer, max_length=4096, text_field="text", append_eos=True, truncate=False, num_threads=THREADS
            )
        )
        c0, t0 = cpu(), time.perf_counter()
        tables = [process({"text": texts[s : s + batch_rows]}) for s in range(0, len(texts), batch_rows)]
        seconds, cpu_seconds = time.perf_counter() - t0, cpu() - c0
        if pool:
            pool.shutdown()
        sha, schema = digest(tables)
        return {
            "variant": name,
            "seconds": round(seconds, 2),
            "cpu_seconds": round(cpu_seconds, 1),
            "digest": sha,
            "schema": schema,
        }

    variants = [
        ("M2 as committed", 0, "m2", BATCH_ROWS),
        (f"M2 + BPE cache {BIG_CACHE:,}", BIG_CACHE, "m2", BATCH_ROWS),
        ("Arrow build", 0, "arrow", BATCH_ROWS),
        (f"Arrow build + cache {BIG_CACHE:,}", BIG_CACHE, "arrow", BATCH_ROWS),
        (f"Arrow build + cache {BIG_CACHE:,}, one batch", BIG_CACHE, "arrow", len(texts)),
    ]
    results = [run(*variant) for _ in range(ROUNDS) for variant in variants]
    return {"results": results, "notes": notes, "rows": len(texts)}


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(ab.remote(), indent=1))
