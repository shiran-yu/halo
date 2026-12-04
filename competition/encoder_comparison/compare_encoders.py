"""Bare encoding speed of the batched path's encoder against gigatoken's batch encoder, with the same ids checked.

For the tokenizer of each of the seven preparation rows we enter (at the revision the kit pins) and the first --docs
documents of the rows' FineWeb-Edu sample, each run is a fresh process (cold caches) that encodes every document once, either as
`build_text_batch_processor` does (`encode_batch_fast` on --threads threads, four chunks a thread) or with
`gigatoken.Tokenizer(...).encode_batch_list`, pinned to the first --threads CPUs, with TOKENIZERS_PARALLELISM=false as
in a Halo process. Needs tokenizers, transformers, gigatoken, pyarrow and huggingface_hub (all in the Halo image) and
HF_TOKEN for the gated tokenizers.

    python competition/encoder_comparison/compare_encoders.py --out-dir /tmp/encoders [--threads 8] [--runs 5]
"""

import argparse
import array
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download
from transformers import AutoTokenizer

SAMPLE = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/10BT/000_00000.parquet")
TOKENIZERS = {
    "gemma4-26b-a4b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    "gpt-oss-20b": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "inkling2-small": ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c"),
    "mistral-small-4": ("mistralai/Mistral-Small-4-119B-2603", "a11f36bebf709121056b1dbcc943d1c6afbe494d"),
    "muse-glimmer-30b": ("meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"),
    "nemotron-3.5-lightning": (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    ),
    "qwen3-4b": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}


def fetch(out_dir, docs):
    """The first `docs` sample documents as one parquet file, and each tokenizer's files at its pinned revision."""
    data = out_dir / f"fineweb_edu_first_{docs}.parquet"
    if not data.exists():
        repo, revision, path = SAMPLE
        with HfFileSystem().open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=8 << 20) as handle:
            parquet = pq.ParquetFile(handle)
            tables, rows = [], 0
            while rows < docs:
                tables.append(parquet.read_row_group(len(tables), columns=["text"]))
                rows += tables[-1].num_rows
        pq.write_table(pa.concat_tables(tables).slice(0, docs), data)
    paths = {
        name: snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[
                "tokenizer*",
                "special_tokens_map.json",
                "*.tiktoken",
                "tekken.json",
                "vocab*",
                "merges.txt",
                "config.json",
            ],
        )
        for name, (repo, revision) in TOKENIZERS.items()
    }
    return data, paths


def encode_once(data, tokenizer_dir, method, threads):
    """One cold encode of every document; prints seconds, tokens and a digest of the ids as JSON."""
    os.sched_setaffinity(0, range(threads))
    texts = pq.read_table(data).column("text").to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if method == "encode_batch_fast":
        backend = tokenizer.backend_tokenizer
        size = max(1, -(-len(texts) // (4 * threads)))

        def run():
            def encode(chunk):
                return [encoding.ids for encoding in backend.encode_batch_fast(chunk, add_special_tokens=False)]

            with ThreadPoolExecutor(threads) as pool:
                parts = list(pool.map(encode, [texts[i : i + size] for i in range(0, len(texts), size)]))
            return [ids for part in parts for ids in part]
    else:
        import gigatoken  # noqa: PLC0415 (Halo's optional extra; the encode_batch_fast child never loads it)

        encoder = gigatoken.Tokenizer(tokenizer)

        def run():
            return encoder.encode_batch_list(texts)

    start = time.perf_counter()
    rows = run()
    seconds = time.perf_counter() - start
    digest = hashlib.sha256()
    for ids in rows:
        digest.update(array.array("i", ids).tobytes())
        digest.update(b"|")
    print(json.dumps({"seconds": seconds, "tokens": sum(map(len, rows)), "digest": digest.hexdigest()}))  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--docs", type=int, default=12000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=5, help="fresh processes per tokenizer and encoder")
    parser.add_argument("--once", nargs=3, metavar=("DATA", "TOKENIZER_DIR", "METHOD"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.once:
        encode_once(*args.once, args.threads)
        return
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data, paths = fetch(out_dir, args.docs)
    # TOKENIZERS_PARALLELISM=false as `import halo` sets it (halo/__init__.py), for both encoders.
    env = {
        **os.environ,
        "RAYON_NUM_THREADS": str(args.threads),
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    with open("/proc/cpuinfo") as handle:
        cpu = next((line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")), "unknown")
    print(  # noqa: T201
        f"{args.docs} documents, {args.threads} of {os.cpu_count()} CPUs ({cpu}), {args.runs} fresh processes per "
        f"encoder, alternating; tokenizers {version('tokenizers')}, transformers {version('transformers')}, "
        f"gigatoken {version('gigatoken')}"
    )
    for name, tokenizer_dir in paths.items():
        results = {"encode_batch_fast": [], "gigatoken": []}
        for _ in range(args.runs):
            for method in results:
                line = (
                    subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--out-dir",
                            str(out_dir),
                            "--threads",
                            str(args.threads),
                            "--once",
                            str(data),
                            tokenizer_dir,
                            method,
                        ],
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    .stdout.strip()
                    .splitlines()[-1]
                )
                results[method].append(json.loads(line))
        digests = {run["digest"] for runs in results.values() for run in runs}
        if len(digests) != 1:
            sys.exit(f"{name}: the encoders' ids differ")
        fast = [run["seconds"] for run in results["encode_batch_fast"]]
        giga = [run["seconds"] for run in results["gigatoken"]]
        print(  # noqa: T201
            f"{name:24s} tokens {results['gigatoken'][0]['tokens']:,} same ids; encode_batch_fast "
            f"{', '.join(f'{s:.2f}' for s in fast)} s; gigatoken {', '.join(f'{s:.2f}' for s in giga)} s; "
            f"medians {statistics.median(fast):.2f} / {statistics.median(giga):.2f} s: gigatoken "
            f"{statistics.median(fast) / statistics.median(giga):.2f} times as fast"
        )


if __name__ == "__main__":
    main()
