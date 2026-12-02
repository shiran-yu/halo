"""Replay prompts for general-capability rows: first user turns of HuggingFaceH4/ultrachat_200k (MIT), train_sft split.

Usage: PYTHONPATH=src python -m glimmer_ci.replay_prompts --out prompts.jsonl [--limit 20000] [--max-chars 1500] [--revision REV]
Writes {"id", "prompt"} lines in dataset order; `glimmer_ci.distill replay-items` samples from them.
"""

import argparse
import json
from pathlib import Path

DATASET = "HuggingFaceH4/ultrachat_200k"
REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
SPLIT = "train_sft"


def load_dataset(*args, **kwargs):
    from datasets import load_dataset as _load_dataset

    return _load_dataset(*args, **kwargs)


def first_user_prompts(rows, limit, max_chars):
    """(prompt_id, text) of each row's first user turn, skipping empty or overlong ones, at most `limit`."""
    prompts = []
    for row in rows:
        user_turns = [message["content"] for message in row["messages"] if message["role"] == "user"]
        text = user_turns[0].strip() if user_turns else ""
        if text and len(text) <= max_chars:
            prompts.append({"id": f"ultrachat-{row['prompt_id']}", "prompt": text})
        if len(prompts) == limit:
            break
    return prompts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)
    rows = load_dataset(DATASET, revision=args.revision, split=SPLIT, streaming=True)
    prompts = first_user_prompts(rows, args.limit, args.max_chars)
    Path(args.out).write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in prompts), encoding="utf-8")
    print(f"wrote {len(prompts)} prompts from {DATASET}:{SPLIT}@{args.revision} to {args.out}")


if __name__ == "__main__":
    main()
