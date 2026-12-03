"""Train/eval overlap check (spec section 10): exact text matches and shared 13-grams, prompt frames masked out.

Usage:
  python -m glimmer_ci.contamination --train train.jsonl [--train rewritten.jsonl] \
      --eval heldout.jsonl [--eval fresh.jsonl] [--out overlap.json]

Each line is a generator item or a training row written by distill.py (SFT messages, DPO prompt/chosen/rejected or
GRPO prompt/completions). From system messages only memory and address-book entries are read, so fixed frame sentences
stay masked out.
"""

import argparse
import json
import re
import sys
from pathlib import Path

NGRAM = 13
EXAMPLES = 10


def _system_texts(content):
    """Memory and address-book entries from a rendered system prompt, keeping fixed frame prose masked."""
    if not isinstance(content, str):
        return []
    extracted = []
    for marker in ("Contacts (JSON):", "Saved memories (JSON):"):
        pos = content.find(marker)
        if pos != -1:
            rest = content[pos + len(marker):].lstrip()
            try:
                entries, _ = json.JSONDecoder().raw_decode(rest)
            except json.JSONDecodeError:
                entries = None
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, str):
                        extracted.append(entry)
                    elif isinstance(entry, dict):
                        extracted.append(" ".join(str(entry.get(k, "")) for k in ("name", "handle", "relation")))
    in_notebook_section = False
    for line in content.splitlines():
        if line.startswith(("* ", "- ")):
            extracted.append(line[2:])
            continue
        if line.startswith("### People ") or line.startswith("### Notes about "):
            in_notebook_section = True
            continue
        if in_notebook_section:
            if not line.strip():
                in_notebook_section = False
            else:
                extracted.append(re.sub(r"^\d+\.\s+", "", line))
    return extracted


def _assistant_texts(message):
    """Content and tool-call texts from an assistant message dict."""
    texts = []
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        texts.append(content)
    for tool_call in message.get("tool_calls") or []:
        function = tool_call.get("function", tool_call) if isinstance(tool_call, dict) else {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                arguments = parsed
            else:
                texts.append(arguments)
                continue
        if isinstance(arguments, dict):
            for value in arguments.values():
                texts.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
        elif tool_call:
            texts.append(json.dumps(tool_call, ensure_ascii=False))
    return texts


def row_texts(row):
    """Content texts of one generator item, SFT row, DPO row or GRPO row, without the frame."""
    has_item_fields = any(key in row for key in ("instruction", "memory", "contacts"))
    texts = [row.get("instruction") or ""]
    texts += [fact["text"] for fact in row.get("memory", [])]
    texts += [" ".join((contact["name"], contact["handle"], contact["relation"])) for contact in row.get("contacts", [])]
    if isinstance(row.get("response"), str):
        texts.append(row["response"])
    for message in row.get("messages") or []:
        role = message.get("role")
        if role == "assistant":
            texts.extend(_assistant_texts(message))
        elif not has_item_fields and role == "user" and isinstance(message.get("content"), str):
            texts.append(message["content"])
        elif not has_item_fields and role == "system":
            texts.extend(_system_texts(message.get("content")))
    if not has_item_fields:
        prompt = row.get("prompt") or []
        if isinstance(prompt, str):
            texts.append(prompt)
        else:
            for message in prompt:
                if isinstance(message, dict):
                    role = message.get("role")
                    if role == "user" and isinstance(message.get("content"), str):
                        texts.append(message["content"])
                    elif role == "system":
                        texts.extend(_system_texts(message.get("content")))
    for key in ("chosen", "rejected"):
        for message in row.get(key) or []:
            if isinstance(message, dict):
                texts.extend(_assistant_texts(message))
    for completion in row.get("completions") or []:
        if isinstance(completion, list):
            for message in completion:
                if isinstance(message, dict):
                    texts.extend(_assistant_texts(message))
                elif isinstance(message, str):
                    texts.append(message)
        elif isinstance(completion, dict):
            texts.extend(_assistant_texts(completion))
        elif isinstance(completion, str):
            texts.append(completion)
    return [text for text in texts if text.strip()]


def words(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def ngrams(tokens):
    return [" ".join(tokens[index:index + NGRAM]) for index in range(len(tokens) - NGRAM + 1)]


def train_index(train_rows):
    """Hashed whole texts and 13-grams of the train rows; hashes keep memory small and are stable in one process."""
    train_texts = set()
    train_grams = set()
    for row in train_rows:
        for text in row_texts(row):
            tokens = words(text)
            train_texts.add(hash(" ".join(tokens)))
            train_grams.update(hash(gram) for gram in ngrams(tokens))
    return train_texts, train_grams


def overlap(index, eval_rows):
    """Counts of eval rows sharing a whole text or a 13-gram with any train row, with a few examples."""
    train_texts, train_grams = index
    exact_rows = gram_rows = 0
    examples = []
    for row in eval_rows:
        exact = shared = False
        for text in row_texts(row):
            tokens = words(text)
            if hash(" ".join(tokens)) in train_texts:
                exact = True
                examples.append({"id": row.get("id"), "kind": "exact", "text": text})
            grams = [gram for gram in ngrams(tokens) if hash(gram) in train_grams]
            if grams:
                shared = True
                examples.append({"id": row.get("id"), "kind": f"{NGRAM}-gram", "text": grams[0]})
        exact_rows += exact
        gram_rows += shared
    return {"rows": len(eval_rows), "rows_with_exact_text_match": exact_rows,
            f"rows_with_shared_{NGRAM}gram": gram_rows, "examples": examples[:EXAMPLES]}


def item_lines(rows):
    """Distinct normalized memory lines and requests of generator items; training rows add none."""
    memories = {" ".join(words(fact["text"])) for row in rows for fact in row.get("memory", [])}
    requests = {" ".join(words(row["instruction"])) for row in rows if row.get("instruction")}
    return memories, requests


def line_overlap(train_lines, eval_rows):
    """Memory lines are short enough to slip under a 13-gram, so whole lines and requests are compared too."""
    memories, requests = item_lines(eval_rows)
    return {"memory_lines": len(memories), "memory_lines_in_train": len(memories & train_lines[0]),
            "requests": len(requests), "requests_in_train": len(requests & train_lines[1])}


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train/eval overlap for Glimmer-CI.")
    parser.add_argument("--train", action="append", required=True)
    parser.add_argument("--eval", action="append", required=True)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    train_rows = [row for path in args.train for row in read_jsonl(path)]
    index = train_index(train_rows)
    train_lines = item_lines(train_rows)
    eval_rows = {path: read_jsonl(path) for path in args.eval}
    report = {"ngram": NGRAM, "train": args.train, "train_rows": len(train_rows),
              "train_memory_lines": len(train_lines[0]), "train_requests": len(train_lines[1]),
              "eval": [{"path": path, **overlap(index, rows), **line_overlap(train_lines, rows)}
                       for path, rows in eval_rows.items()]}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    for entry in report["eval"]:
        print(f"{entry['path']}: {entry['rows']} rows, {entry['rows_with_exact_text_match']} with an exact text "
              f"match, {entry[f'rows_with_shared_{NGRAM}gram']} with a shared {NGRAM}-gram; "
              f"{entry['memory_lines_in_train']} of {entry['memory_lines']} memory lines and "
              f"{entry['requests_in_train']} of {entry['requests']} requests also in train", file=sys.stderr)


if __name__ == "__main__":
    main()
