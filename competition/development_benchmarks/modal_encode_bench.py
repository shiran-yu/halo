# ruff: noqa
# Development benchmark, kept as run (ruff-formatted only); see README.md.
"""Modal micro-benchmark for the text bake's tokenize stage on cloud CPUs: M2's threads vs fork-pool processes.

Encodes the qwen3-4b row's 100k-row fineweb sample with Qwen3's Rust tokenizer the way build_text_batch_processor does
(no special tokens, cut to max_length - 1, EOS appended) and reports seconds and CPU seconds per variant, plus lscpu.
Not an official measurement. Run: keyfob run modal-token-id=MODAL_TOKEN_ID modal-token-secret=MODAL_TOKEN_SECRET --
.venv/bin/modal run src/modal_encode_bench.py --gpu none|H100
"""

import os
import pickle

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SAMPLE = (
    "/mnt/halo/reference/qwen3-4b-tokenization-cpu16/results/qwen3-4b-tokenization-cpu16/sample/head-1/input/"
    "HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet"
)
MODEL, REVISION = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
MAX_LENGTH, BATCH_ROWS, WORKERS, ROUNDS = 4096, 16_384, 16, 3

app = modal.App("halo-encode-bench")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"HF_HOME": "/tmp/hf"})
volume = modal.Volume.from_name("halo-compare", version=2)

_tokenizer = None  # inherited by fork-pool children


def _encode(texts):
    """Row lengths and ids of one chunk, as build_text_batch_processor builds them."""
    import itertools

    import numpy as np

    encodings = _tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)
    rows = [encoding.ids[: MAX_LENGTH - 1] for encoding in encodings]
    lengths = np.fromiter((len(row) + 1 for row in rows), np.int64, len(rows))
    values = np.fromiter(
        itertools.chain.from_iterable(row + [_tokenizer.eos_token_id] for row in rows), np.int32, int(lengths.sum())
    )
    return lengths, values


def _encode_rows(texts):
    """Tokens of one chunk through the Python wrapper, one row at a time, as base's row map does."""
    total = 0
    for text in texts:
        ids = _tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"][: MAX_LENGTH - 1]
        total += len(ids) + 1
    return total


def _load_unpickled(state):
    global _tokenizer
    _tokenizer = pickle.loads(state)


def _chunks(texts, parts):
    size = max(1, -(-len(texts) // parts))
    return [texts[start : start + size] for start in range(0, len(texts), size)]


def _bench(gpu_label):
    import json
    import multiprocessing as mp
    import resource
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    global _tokenizer
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:WORKERS]))
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    texts = pq.read_table(SAMPLE, columns=["text"]).column("text").to_pylist()
    _tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    batches = [texts[start : start + BATCH_ROWS] for start in range(0, len(texts), BATCH_ROWS)]

    def cpu():
        usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        return sum(u.ru_utime + u.ru_stime for u in usage)

    def timed(name, run):
        c0, t0 = cpu(), time.perf_counter()
        tokens = run()
        seconds, cpu_seconds = time.perf_counter() - t0, cpu() - c0
        return {
            "variant": name,
            "seconds": round(seconds, 2),
            "cpu_seconds": round(cpu_seconds, 1),
            "busy_cores": round(cpu_seconds / seconds, 1),
            "tokens": int(tokens),
        }

    def threads(n):
        total = 0
        for batch in batches:
            with ThreadPoolExecutor(n) as pool:
                total += sum(int(lengths.sum()) for lengths, _ in pool.map(_encode, _chunks(batch, 4 * n)))
        return total

    def processes(n, per_batch, unpickled=False):
        ctx = mp.get_context("fork")
        total = 0
        # unpickled: each worker encodes with its own unpickled copy, as a datasets map worker does.
        initializer = (_load_unpickled, (pickle.dumps(_tokenizer),)) if unpickled else (None, ())
        with ctx.Pool(n, *initializer) as pool:
            if per_batch:
                for batch in batches:
                    total += sum(int(lengths.sum()) for lengths, _ in pool.map(_encode, _chunks(batch, 4 * n)))
            else:
                total = sum(int(lengths.sum()) for lengths, _ in pool.imap(_encode, _chunks(texts, 8 * n)))
        return total

    def base_rows(n):
        # Base's path: a worker per CPU calling the Python wrapper row by row.
        ctx = mp.get_context("fork")
        with ctx.Pool(n) as pool:
            return sum(pool.imap(_encode_rows, _chunks(texts, 8 * n)))

    # Interleaved rounds, so a noisy neighbour hits every variant alike.
    results = []
    # Halo sets TOKENIZERS_PARALLELISM=false unless the launch sets it, and the reference kit does not.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for _ in range(ROUNDS):
        results += [
            timed("M2 threads x16 (Halo default: serial Rust per thread)", lambda: threads(16)),
            timed("fork pool x16, inherited tokenizer", lambda: processes(16, False)),
            timed("fork pool x16, unpickled tokenizer per worker", lambda: processes(16, False, True)),
            timed("base-like: fork pool x16, wrapper row by row", lambda: base_rows(16)),
        ]
    topology = subprocess.run(["lscpu", "-e=CPU,CORE,SOCKET,NODE"], capture_output=True, text=True).stdout
    return {
        "gpu": gpu_label,
        "affinity": sorted(os.sched_getaffinity(0)),
        "lscpu": lscpu,
        "topology": topology,
        "results": results,
        "rows": len(texts),
    }


@app.function(image=image, volumes={"/mnt/halo": volume}, cpu=16, memory=32 * 1024, timeout=3600)
def bench_cpu():
    return _bench("none")


@app.function(image=image, volumes={"/mnt/halo": volume}, gpu="H100", cpu=18, memory=32 * 1024, timeout=3600)
def bench_h100():
    return _bench("H100")


@app.local_entrypoint()
def main(gpu: str = "none"):
    import json

    report = (bench_h100 if gpu == "H100" else bench_cpu).remote()
    keep = [
        line
        for line in report.pop("lscpu").splitlines()
        if line.split(":")[0].strip()
        in ("Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "CPU max MHz", "L3")
    ]
    print("\n".join(keep))
    affinity = set(report["affinity"])
    print(
        "\n".join(
            line
            for i, line in enumerate(report.pop("topology").splitlines())
            if i == 0 or int(line.split()[0]) in affinity
        )
    )
    print(json.dumps(report, indent=1))
