# ruff: noqa
# Development benchmark, kept as run (ruff-formatted only); see README.md.
"""Why does the real head encode at ~2.8 us/token when the bench's M2 encoded at ~1.6? CPU cost of Qwen3's Rust encode
per tokenizer construction, serial and on 16 threads, on 20k rows of the qwen3 row's sample (H100 container, CPUs
0-15). Not an official measurement. Run: keyfob run modal-token-id=MODAL_TOKEN_ID modal-token-secret=MODAL_TOKEN_SECRET
-- .venv/bin/modal run src/modal_tokenizer_variants.py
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
ROWS, THREADS = 20_000, 16

app = modal.App("halo-tokenizer-variants")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/tmp/hf"})
    .add_local_dir(CHECKOUT, remote_path="/repo", copy=True, ignore=["__pycache__", "**/__pycache__", ".baton"])
)
volume = modal.Volume.from_name("halo-compare", version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, gpu="H100", cpu=18, memory=32 * 1024, timeout=3600)
def variants() -> dict:
    import json
    import pickle
    import resource
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:THREADS]))
    texts = pq.read_table(SAMPLE, columns=["text"]).column("text").to_pylist()[:ROWS]
    snapshot = snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.txt", "*.jinja"])

    sys.path.insert(0, "/repo")
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer

    hub = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    halo = load_tokenizer(PreprocessingConfig(model_name_or_path=snapshot, mode="text", max_length=4096))
    backends = {
        "AutoTokenizer(hub id).backend": hub.backend_tokenizer,
        "halo load_tokenizer(snapshot).backend": halo.backend_tokenizer,
        "pickle round trip of hub tokenizer": pickle.loads(pickle.dumps(hub)).backend_tokenizer,
        "Tokenizer.from_file(tokenizer.json)": Tokenizer.from_file(f"{snapshot}/tokenizer.json"),
        "Tokenizer.from_str(hub backend.to_str())": Tokenizer.from_str(hub.backend_tokenizer.to_str()),
    }

    def cpu():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime

    def timed(run):
        c0, t0 = cpu(), time.perf_counter()
        tokens = run()
        return {"seconds": round(time.perf_counter() - t0, 2), "cpu_seconds": round(cpu() - c0, 1), "tokens": tokens}

    def serial(backend):
        return sum(len(e.ids) for e in backend.encode_batch_fast(texts, add_special_tokens=False))

    def threaded(backend):
        size = -(-len(texts) // (4 * THREADS))
        chunks = [texts[i : i + size] for i in range(0, len(texts), size)]
        with ThreadPoolExecutor(THREADS) as pool:
            return sum(
                sum(len(e.ids) for e in part)
                for part in pool.map(lambda c: backend.encode_batch_fast(c, add_special_tokens=False), chunks)
            )

    params = {}
    for name, backend in backends.items():
        spec = json.loads(backend.to_str())
        model = {k: v for k, v in spec["model"].items() if k not in ("vocab", "merges")}
        params[name] = {
            "model": model,
            "pre_tokenizer": spec.get("pre_tokenizer"),
            "normalizer": spec.get("normalizer"),
            "repr": repr(backend.model)[:300],
        }
    results = []
    for _ in range(2):  # two interleaved rounds
        for name, backend in backends.items():
            results.append({"variant": name, "mode": "serial", **timed(lambda: serial(backend))})
            results.append({"variant": name, "mode": f"threads x{THREADS}", **timed(lambda: threaded(backend))})
    return {
        "params": params,
        "results": results,
        "rows": len(texts),
        "hub_class": type(hub).__name__,
        "halo_class": type(halo).__name__,
    }


@app.local_entrypoint()
def main():
    import json

    report = variants.remote()
    print(json.dumps(report, indent=1))
