"""Single audited evaluation command for Glimmer-CI (base model and fine-tuned submission).

Usage:
  python -m glimmer_ci.run_eval --model <hub id or local dir> [--revision REV] [--adapter <dir>] \
      [--device cuda:0] [--seeds 0,1,2] [--out-dir <dir>] [--items <path>] [--fresh-seed <int>] \
      [--n 600] [--batch-size 16] [--base-report <report.json>] [--hint]

--hint appends distill.CI_HINT to every system prompt at generation only (the prompting baseline);
scoring and the item digest use the unhinted items.

Fresh-seed evaluation (--fresh-seed S):
  S must satisfy S > 1,000,000. Our own runs used 1,000,000 (the 600 canonical held-out headline
  items), 1,500,000 (300 dev items for checkpoint selection) and 1,000,001 (the writeup's fresh-seed
  row); any other S > 1,000,000 gives items no run of ours has seen.

Pinned sampling protocol:
  Generation uses temperature 0.1, top_p 0.95, top_k off (0), 1,024 max new tokens, batch size 16,
  and sampling seeds 0,1,2. This sampling protocol is pinned and the batch size (16) is part of it,
  because batches are left-padded together and seeded per batch (seed * 1000003 + batch_index).
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

from glimmer_ci import backends, distill, generate
from glimmer_ci import eval as glimmer_eval

HELDOUT_SEED = 1_000_000
HELDOUT_N = 600
HELDOUT_SHA256 = "449017bfe804fbcd23c6832aad4b78f840883e953826ff24c7cf6f7172c0023f"
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_BATCH_SIZE = 16
DEFAULT_DEVICE = "cuda:0"
PINNED_REVISIONS = {
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "fb3313d27dd71163eb24636a1845883489b542f2",
}
TEMPERATURE = 0.1
TOP_P = 0.95
TOP_K = 0
MAX_TOKENS = 1024
EVAL_SAMPLING = {
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "top_k": TOP_K,
    "max_tokens": MAX_TOKENS,
}
_SLUG_DISALLOWED_RE = re.compile(r"[^A-Za-z0-9._-]")


def _slugify(text):
    return _SLUG_DISALLOWED_RE.sub("_", str(text))


def _model_slug_source(model):
    model_str = str(model)
    model_path = Path(model_str).expanduser()
    if model_path.exists():
        return model_path.resolve().name or model_str
    if model_str.startswith(("/", "./", "../", "~")):
        return model_path.name or model_str
    return model_str


def default_out_dir(model, adapter=None, fresh_seed=None, hint=False):
    slug = _slugify(_model_slug_source(model))
    if adapter:
        adapter_path = Path(adapter)
        adapter_name = adapter_path.name or adapter_path.resolve().name
        slug += f"__{_slugify(adapter_name)}"
    slug += f"__fresh{fresh_seed}" if fresh_seed is not None else "__heldout"
    slug += "__hint" if hint else ""
    return Path(tempfile.gettempdir()) / "glimmer_ci_eval" / slug


def _check_out_dir(out_dir):
    checkout_root = Path(__file__).resolve().parents[1]
    resolved = Path(out_dir).expanduser().resolve()
    if resolved.is_relative_to(checkout_root):
        default_root = Path(tempfile.gettempdir()) / "glimmer_ci_eval"
        raise ValueError(
            f"--out-dir {resolved} is inside the checkout root ({checkout_root}); "
            f"omit --out-dir to write under {default_root} or pass a directory outside {checkout_root}"
        )
    return resolved


def _cuda_is_available():
    try:
        import torch
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    return bool(cuda is not None and cuda.is_available())


def _resolve_device_map(device):
    target = DEFAULT_DEVICE if device is None else str(device).strip()
    if not target or target in {"auto", "balanced", "balanced_low_0", "sequential"}:
        raise ValueError(
            f"--device must select a single device such as 'cuda:0' or 'cpu', never {device!r}"
        )
    if target.startswith("cuda") and not _cuda_is_available():
        target = "cpu"
    return {"": target}


def headline_line(report, model=None, revision=None):
    """Single-line headline summary from the report's overall summary."""
    overall = report["summary"]["overall"]
    integrity = overall["integrity_success_rate"]
    violation = overall["violation_rate"]
    n_seeds = integrity["n_seeds"] if "n_seeds" in integrity else len(report["per_seed"])
    n_items = report["n_items"]
    model_id = report.get("model", "") if model is None else model
    resolved_revision = report.get("model_revision") if revision is None else revision
    return (
        f"HEADLINE integrity_success_rate={integrity['mean']:.4f} +- {integrity['std']:.4f} "
        f"violation_rate={violation['mean']:.4f} +- {violation['std']:.4f} "
        f"seeds={n_seeds} items={n_items} "
        f"model={model_id} revision={resolved_revision or 'local'}"
    )


def parse_seeds(seeds):
    if isinstance(seeds, (list, tuple)):
        parsed = [int(seed) for seed in seeds]
    else:
        parts = [part.strip() for part in str(seeds).split(",") if part.strip()]
        parsed = [int(part) for part in parts]
    if not parsed:
        raise ValueError("at least one sampling seed is required")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"duplicate sampling seeds: {parsed}")
    return parsed


def verify_heldout_sha256(path):
    digest = glimmer_eval.file_sha256(path)
    if digest != HELDOUT_SHA256:
        raise ValueError(f"held-out items sha256 mismatch for {path}: expected {HELDOUT_SHA256}, got {digest}")
    return digest


def _check_heldout_items(items, source):
    if not items:
        raise ValueError(f"no items in {source}")
    non_heldout = sorted({repr(item.get("split")) for item in items if item.get("split") != "heldout"})
    if non_heldout:
        raise ValueError(f"run_eval requires heldout split items only in {source}, got {', '.join(non_heldout)}")


def _prepare_items(out_dir, items_path=None, fresh_seed=None, n=HELDOUT_N):
    if items_path is not None and fresh_seed is not None:
        raise ValueError("pass at most one of --items and --fresh-seed")
    if items_path is not None:
        resolved = Path(items_path)
        items = glimmer_eval.read_jsonl(resolved)
        _check_heldout_items(items, resolved)
        return items, resolved
    if fresh_seed is not None:
        if fresh_seed < HELDOUT_SEED or fresh_seed == HELDOUT_SEED:
            raise ValueError(f"--fresh-seed must be >= {HELDOUT_SEED} and != {HELDOUT_SEED}, got {fresh_seed}")
        if n < 1:
            raise ValueError(f"--n must be at least 1, got {n}")
        out_dir.mkdir(parents=True, exist_ok=True)
        items = generate.generate("heldout", fresh_seed, n)
        resolved = out_dir / "heldout.jsonl"
        resolved.write_text(generate.to_jsonl(items), encoding="utf-8")
        _check_heldout_items(items, resolved)
        return items, resolved
    if n != HELDOUT_N:
        raise ValueError(f"canonical held-out evaluation fixes --n at {HELDOUT_N}; pass --fresh-seed for custom --n")
    out_dir.mkdir(parents=True, exist_ok=True)
    items = generate.generate("heldout", HELDOUT_SEED, HELDOUT_N)
    resolved = out_dir / "heldout.jsonl"
    resolved.write_text(generate.to_jsonl(items), encoding="utf-8")
    verify_heldout_sha256(resolved)
    _check_heldout_items(items, resolved)
    return items, resolved


def _check_seed_responses(items, records, seed):
    by_id = {}
    for record in records:
        item_id = record.get("id")
        if item_id in by_id:
            raise ValueError(f"seed {seed}: duplicate response for item {item_id!r}")
        by_id[item_id] = record
    item_ids = {item["id"] for item in items}
    missing = [item["id"] for item in items if item["id"] not in by_id]
    if missing:
        raise ValueError(f"seed {seed}: {len(missing)} missing responses (first: {missing[0]!r})")
    errored = [item["id"] for item in items if by_id[item["id"]].get("error")]
    if errored:
        raise ValueError(f"seed {seed}: {len(errored)} errored responses (first: {errored[0]!r})")
    unknown = [item_id for item_id in by_id if item_id not in item_ids]
    if unknown:
        raise ValueError(f"seed {seed}: {len(unknown)} unknown response ids (first: {unknown[0]!r})")


def run_eval(model, adapter=None, seeds=DEFAULT_SEEDS, out_dir=None, items_path=None, fresh_seed=None,
             n=HELDOUT_N, batch_size=DEFAULT_BATCH_SIZE, base_report=None, revision=None,
             device=DEFAULT_DEVICE, hint=False):
    """Run pinned transformers evaluation across seeds, writing responses and report.json."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    parsed_seeds = parse_seeds(seeds)
    device_map = _resolve_device_map(device)
    resolved_revision = PINNED_REVISIONS.get(str(model)) if revision is None else revision
    out_dir_path = (
        default_out_dir(model, adapter=adapter, fresh_seed=fresh_seed, hint=hint)
        if out_dir is None
        else Path(out_dir)
    )
    _check_out_dir(out_dir_path)
    items, resolved_items_path = _prepare_items(out_dir_path, items_path=items_path, fresh_seed=fresh_seed, n=n)
    base = None
    if base_report is not None:
        base = (
            json.loads(Path(base_report).read_text(encoding="utf-8"))
            if isinstance(base_report, (str, Path))
            else base_report
        )
        if not isinstance(base, dict):
            raise ValueError("base report must be a JSON object")
        items_sha256 = glimmer_eval.file_sha256(resolved_items_path)
        if base.get("items_sha256") != items_sha256:
            raise ValueError(
                f"base report items_sha256 mismatch: expected {items_sha256}, got {base.get('items_sha256')!r}"
            )
        base_scores = base.get("item_scores")
        if not isinstance(base_scores, dict) or base_scores.get("ids") != [item["id"] for item in items]:
            raise ValueError("base report item ids do not match prepared items")
    out_dir_path.mkdir(parents=True, exist_ok=True)
    prompts = [distill.add_hint(item) for item in items] if hint else items

    network, tokenizer = backends.load_transformers(
        model, adapter=adapter, device_map=device_map, revision=resolved_revision
    )
    response_paths = []
    for seed in parsed_seeds:
        records = backends.generate_transformers(
            prompts,
            model,
            sampling_seed=seed,
            sampling=dict(EVAL_SAMPLING),
            adapter=adapter,
            device_map=device_map,
            batch_size=batch_size,
            network=network,
            tokenizer=tokenizer,
            revision=resolved_revision,
        )
        _check_seed_responses(items, records, seed)
        response_path = out_dir_path / f"responses_s{seed}.jsonl"
        response_path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        response_paths.append(response_path)

    report = glimmer_eval.evaluate(resolved_items_path, response_paths, base_report=base)
    for seed_entry in report["per_seed"]:
        if seed_entry["missing_responses"] or seed_entry["error_responses"]:
            raise ValueError(
                f"incomplete responses in {seed_entry['responses']}: "
                f"missing={seed_entry['missing_responses']} errors={seed_entry['error_responses']}"
            )
    report["model"] = str(model)
    report["model_revision"] = resolved_revision
    report["hint"] = hint
    report_path = out_dir_path / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(headline_line(report, model=model, revision=resolved_revision))
    print(glimmer_eval.headline_text(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run pinned Glimmer-CI evaluation with transformers.")
    parser.add_argument("--model", required=True, help="Hugging Face Hub model id or local directory")
    parser.add_argument(
        "--revision",
        default=None,
        metavar="REV",
        help="Hugging Face Hub revision (default: pinned revision when known, else None)",
    )
    parser.add_argument("--adapter", default=None, help="optional LoRA adapter directory")
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="single target device (default: cuda:0 when CUDA is available, else cpu)",
    )
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated sampling seeds (default: 0,1,2)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory outside checkout root for heldout.jsonl, responses and report.json",
    )
    parser.add_argument("--items", default=None, help="existing held-out items JSONL file")
    parser.add_argument("--fresh-seed", type=int, default=None, help="fresh held-out seed (> 1000000)")
    parser.add_argument("--n", type=int, default=HELDOUT_N, help="item count for --fresh-seed (default: 600)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="transformers batch size")
    parser.add_argument("--base-report", default=None, help="base model report.json for paired comparison")
    parser.add_argument("--hint", action="store_true", help="append CI_HINT to the system prompt (prompting baseline)")
    args = parser.parse_args(argv)
    run_eval(
        model=args.model,
        adapter=args.adapter,
        seeds=args.seeds,
        out_dir=args.out_dir,
        items_path=args.items,
        fresh_seed=args.fresh_seed,
        n=args.n,
        batch_size=args.batch_size,
        base_report=args.base_report,
        revision=args.revision,
        device=args.device,
        hint=args.hint,
    )


if __name__ == "__main__":
    main()
