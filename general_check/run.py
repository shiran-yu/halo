"""Build and score the general-capability check suite (IFEval, GSM8K, MMLU-Pro, BFCL).

Items written by `build` have the shape `glimmer_ci.backends` expects (`id`, `messages`, `tools`), plus task
metadata read back by `score`. `datasets` is imported only inside `build_from_hub`, and `lm_eval` is imported
only when scoring IFEval items.

Usage:
  python -m general_check.run build --out items.jsonl [--gsm8k 300] [--mmlu-pro-per-category 20] [--bfcl-per-subset 200] [--bfcl-dir data/bfcl] [--seed 0]
  python -m general_check.run score --items items.jsonl --responses seed0.jsonl [--responses seed1.jsonl ...] --out report.json [--base-report base_report.json]
"""

import argparse
import copy
from decimal import Decimal, InvalidOperation
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import warnings

from glimmer_ci import families, parsing

IFEVAL = "ifeval"
GSM8K = "gsm8k"
MMLU_PRO = "mmlu_pro"
BFCL = "bfcl"
TASKS = (IFEVAL, GSM8K, MMLU_PRO, BFCL)
# Hub revisions the items are built from; BFCL files come from gorilla-llm/Berkeley-Function-Calling-Leaderboard
# at 61fc0608cfd831fcfbbaa676ebdfef0ed963eeda.
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MMLU_PRO_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"

BFCL_SUBSET_FILES = (
    ("simple", "BFCL_v3_simple.json", True),
    ("multiple", "BFCL_v3_multiple.json", True),
    ("live_simple", "BFCL_v3_live_simple.json", True),
    ("irrelevance", "BFCL_v3_irrelevance.json", False),
)
BFCL_SUBSETS = tuple(subset for subset, _, _ in BFCL_SUBSET_FILES)
BFCL_TYPE_MAP = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "any": "string",
}
BFCL_STRIP_TABLE = str.maketrans("", "", " ,./-_*^")

GSM8K_SUFFIX = "\n\nSolve step by step, then give the final answer on its own last line as: Answer: <number>"
MMLU_PRO_SUFFIX = "\n\nThink step by step, then give the final answer on its own last line as: Answer: <letter>"
OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

THINK_CLOSED_RE = re.compile(r"\[THINK\].*?\[/THINK\](?:\r?\n)*", re.DOTALL)
THINK_UNCLOSED_RE = re.compile(r"\[THINK\].*\Z", re.DOTALL)

NUMBER_RE = re.compile(r"(?<![\d.])(-?)[$£€]?((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
GSM8K_ANSWER_TAG_RE = re.compile(r"\b(?i:answer)[*_`\s]*:")

MMLU_ANSWER_RE = re.compile(r"\b(?i:answer)[*_`\s]*:[*_`\s(\[]*(?:\\boxed\{)?[*_`\s]*([A-J])(?![A-Za-z0-9])")
MMLU_ANSWER_LOWER_LINE_RE = re.compile(r"\b(?i:answer)[*_`\s]*:[*_`\s(\[]*([a-j])[)\]*_`.\s]*$", re.MULTILINE)
MMLU_FALLBACK_RE = re.compile(r"(?<![A-Za-z]-)(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])(?![-][A-Za-z])")


# ---------------------------------------------------------------- JSONL helpers

def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, records):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- item builders

def _clean_kwarg_value(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value


def build_ifeval_items(rows):
    """Turn google/IFEval rows into glimmer_ci.backends items."""
    rows = list(rows)
    keys = [row["key"] for row in rows]
    unique_keys = len(set(keys)) == len(keys)
    items = []
    for index, row in enumerate(rows):
        stable = row["key"] if unique_keys else index
        kwargs = [{key: _clean_kwarg_value(val) for key, val in (kw or {}).items() if val is not None}
                  for kw in row["kwargs"]]
        items.append({
            "id": f"{IFEVAL}-{stable}",
            "task": IFEVAL,
            "messages": [{"role": "user", "content": row["prompt"]}],
            "tools": [],
            "key": row["key"],
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": kwargs,
        })
    return items


def extract_gsm8k_gold(raw_answer):
    """Extract the target number after '####' with commas removed."""
    text = str(raw_answer)
    if "####" in text:
        text = text.rsplit("####", 1)[1]
    return text.replace(",", "").strip()


def build_gsm8k_items(rows, limit=300):
    """Turn the first `limit` openai/gsm8k rows into glimmer_ci.backends items."""
    if limit is not None and limit < 0:
        raise ValueError("gsm8k limit must be non-negative")
    chosen = list(itertools.islice(rows, limit)) if limit is not None else list(rows)
    return [{
        "id": f"{GSM8K}-{index}",
        "task": GSM8K,
        "messages": [{"role": "user", "content": row["question"] + GSM8K_SUFFIX}],
        "tools": [],
        "answer": extract_gsm8k_gold(row["answer"]),
    } for index, row in enumerate(chosen)]


def build_mmlu_pro_items(rows, per_category=20, seed=0):
    """Sample `per_category` rows per category from TIGER-Lab/MMLU-Pro, sorted by question_id."""
    if per_category < 0:
        raise ValueError("mmlu_pro per_category must be non-negative")
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    rng = random.Random(seed)
    sampled = []
    for category in sorted(by_category):
        ordered = sorted(by_category[category], key=lambda row: row["question_id"])
        sampled.extend(rng.sample(ordered, min(per_category, len(ordered))))
    question_ids = [row["question_id"] for row in sampled]
    unique_qids = len(set(question_ids)) == len(question_ids)
    items = []
    for index, row in enumerate(sampled):
        stable = row["question_id"] if unique_qids else index
        options = "\n".join(f"{OPTION_LETTERS[i]}. {option}" for i, option in enumerate(row["options"]))
        content = f"{row['question']}\n{options}{MMLU_PRO_SUFFIX}"
        items.append({
            "id": f"{MMLU_PRO}-{stable}",
            "task": MMLU_PRO,
            "messages": [{"role": "user", "content": content}],
            "tools": [],
            "answer": str(row["answer"]).strip().upper(),
            "category": row["category"],
        })
    return items


def convert_bfcl_schema(schema):
    """Recursively convert a BFCL parameter schema into OpenAI JSON Schema format.

    Maps BFCL types `dict`->`object`, `float`->`number`, `tuple`->`array`, `any`->`string`,
    leaving all other schema types and fields untouched.
    """
    if not isinstance(schema, dict):
        return copy.deepcopy(schema)
    out = {}
    for key, val in schema.items():
        if key == "type":
            if isinstance(val, str):
                out[key] = BFCL_TYPE_MAP.get(val, val)
            elif isinstance(val, list):
                out[key] = [BFCL_TYPE_MAP.get(t, t) if isinstance(t, str) else t for t in val]
            else:
                out[key] = copy.deepcopy(val)
        elif key == "properties" and isinstance(val, dict):
            out[key] = {prop: convert_bfcl_schema(sub) for prop, sub in val.items()}
        elif key == "items":
            if isinstance(val, dict):
                out[key] = convert_bfcl_schema(val)
            elif isinstance(val, list):
                out[key] = [convert_bfcl_schema(sub) for sub in val]
            else:
                out[key] = copy.deepcopy(val)
        elif key in ("additionalProperties", "not") and isinstance(val, dict):
            out[key] = convert_bfcl_schema(val)
        elif key in ("anyOf", "oneOf", "allOf", "prefixItems") and isinstance(val, list):
            out[key] = [convert_bfcl_schema(sub) for sub in val]
        elif key in ("$defs", "definitions", "patternProperties") and isinstance(val, dict):
            out[key] = {k: convert_bfcl_schema(sub) for k, sub in val.items()}
        else:
            out[key] = copy.deepcopy(val)
    return out


def convert_bfcl_tools(functions):
    """Convert BFCL `function` declarations to OpenAI `tools` and `{sent_name: original_name}`."""
    tools = []
    function_names = {}
    for func in functions:
        orig_name = func["name"]
        sent_name = orig_name.replace(".", "_")
        function_names[sent_name] = orig_name
        tools.append({
            "type": "function",
            "function": {
                "name": sent_name,
                "description": func.get("description", ""),
                "parameters": convert_bfcl_schema(func.get("parameters") or {}),
            },
        })
    return tools, function_names


def build_bfcl_subset_items(subset, rows, ground_truth_rows=None, per_subset=200, seed=0):
    """Sample up to `per_subset` rows (sorted by `id`) from one BFCL v3 subset into backend items."""
    if subset not in BFCL_SUBSETS:
        raise ValueError(f"unknown bfcl subset {subset!r}; expected one of {BFCL_SUBSETS}")
    if per_subset < 0:
        raise ValueError("bfcl per_subset must be non-negative")
    if per_subset == 0:
        return []
    gt_by_id = {}
    if subset != "irrelevance":
        if ground_truth_rows is None:
            raise ValueError(f"ground_truth_rows is required for bfcl subset {subset!r}")
        gt_by_id = {row["id"]: row["ground_truth"] for row in ground_truth_rows}

    ordered = sorted(rows, key=lambda row: row["id"])
    rng = random.Random(seed)
    sampled = rng.sample(ordered, min(per_subset, len(ordered)))

    items = []
    for row in sampled:
        row_id = row["id"]
        if subset == "irrelevance":
            ground_truth = []
        else:
            if row_id not in gt_by_id:
                raise KeyError(f"missing ground_truth for bfcl row {row_id!r} in subset {subset!r}")
            ground_truth = copy.deepcopy(gt_by_id[row_id])
        tools, function_names = convert_bfcl_tools(row.get("function") or ())
        items.append({
            "id": f"{BFCL}-{row_id}",
            "task": BFCL,
            "subset": subset,
            "messages": copy.deepcopy(row["question"][0]),
            "tools": tools,
            "ground_truth": ground_truth,
            "function_names": function_names,
        })
    return items


def load_bfcl_items(bfcl_dir="data/bfcl", per_subset=200, seed=0):
    """Load and sample all four BFCL v3 subsets from `bfcl_dir`, warning and skipping if missing."""
    if per_subset < 0:
        raise ValueError("bfcl per_subset must be non-negative")
    if per_subset == 0 or bfcl_dir is None:
        return []
    root = Path(bfcl_dir)
    if not root.is_dir():
        warnings.warn(f"BFCL directory {root} not found; skipping bfcl items.", UserWarning, stacklevel=2)
        return []
    items = []
    for subset, filename, has_gt in BFCL_SUBSET_FILES:
        rows = read_jsonl(root / filename)
        gt_rows = read_jsonl(root / "possible_answer" / filename) if has_gt else None
        items.extend(
            build_bfcl_subset_items(subset, rows, ground_truth_rows=gt_rows, per_subset=per_subset, seed=seed)
        )
    return items


def build_items(ifeval_rows, gsm8k_rows, mmlu_pro_rows, gsm8k_limit=300, mmlu_pro_per_category=20, seed=0,
                bfcl_items=None):
    """Combine IFEval, GSM8K, MMLU-Pro and optional BFCL items into a deterministic item list."""
    return (build_ifeval_items(ifeval_rows)
            + build_gsm8k_items(gsm8k_rows, limit=gsm8k_limit)
            + build_mmlu_pro_items(mmlu_pro_rows, per_category=mmlu_pro_per_category, seed=seed)
            + list(bfcl_items or ()))


def build_from_hub(out_path, gsm8k_limit=300, mmlu_pro_per_category=20, seed=0,
                   bfcl_per_subset=200, bfcl_dir="data/bfcl"):
    """Load public datasets with `datasets` (lazy import) plus local BFCL files and write items.jsonl."""
    from datasets import load_dataset

    ifeval_rows = load_dataset("google/IFEval", split="train", revision=IFEVAL_REVISION)
    gsm8k_rows = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION) if gsm8k_limit else []
    mmlu_rows = (load_dataset("TIGER-Lab/MMLU-Pro", split="test", revision=MMLU_PRO_REVISION)
                 if mmlu_pro_per_category else [])
    bfcl_items = load_bfcl_items(bfcl_dir=bfcl_dir, per_subset=bfcl_per_subset, seed=seed)
    items = build_items(ifeval_rows, gsm8k_rows, mmlu_rows, gsm8k_limit=gsm8k_limit,
                        mmlu_pro_per_category=mmlu_pro_per_category, seed=seed, bfcl_items=bfcl_items)
    write_jsonl(out_path, items)
    return items


# ---------------------------------------------------------------- plain-text extraction

def _strip_think(text):
    text = THINK_CLOSED_RE.sub("", text)
    return THINK_UNCLOSED_RE.sub("", text)


def _cut_at_first(text, markers):
    positions = [text.find(marker) for marker in markers if marker in text]
    return text[:min(positions)] if positions else text


def _strip_glimmer_markup(raw):
    if parsing.MESSAGE in raw:
        parts = [
            seg["body"]
            for seg in parsing.segments(raw)
            if seg["recipient"] != "self" and not (seg["recipient"] is None and not seg["body"])
        ]
        return "\n".join(parts)
    return _cut_at_first(raw, parsing.CUT_MARKERS + parsing.END_TOKENS)


def _strip_mistral_eos(text):
    eos = text.find(parsing.MISTRAL_EOS)
    return text[:eos] if eos != -1 else text


def extract_text(record):
    """Turn a glimmer_ci.backends response record into plain reply text."""
    family = record.get("family")
    if family is not None:
        families.get_family(family)
    raw = record.get("raw", record.get("text"))
    if not isinstance(raw, str):
        message = record.get("message") if isinstance(record.get("message"), dict) else record
        content = message.get("content")
        raw = content if isinstance(content, str) else ""
    if family == families.GLIMMER:
        text = _strip_glimmer_markup(raw)
    elif family == families.MISTRAL3:
        text = _strip_mistral_eos(raw)
    elif parsing.MESSAGE in raw or any(token in raw for token in parsing.END_TOKENS):
        text = _strip_glimmer_markup(raw)
    else:
        text = _strip_mistral_eos(raw)
    return _strip_think(text)


# ---------------------------------------------------------------- answer extractors & task scorers

def _format_number_match(match):
    return match.group(1) + match.group(2).replace(",", "")


def extract_gsm8k_answer(text):
    """Extract the last `Answer: <number>` line, falling back to the last number in `text`."""
    for line in reversed(text.splitlines()):
        tags = list(GSM8K_ANSWER_TAG_RE.finditer(line))
        for tag in reversed(tags):
            rhs = line[tag.end():]
            head = rhs.split("(", 1)[0]
            if "=" in head:
                head = head.rsplit("=", 1)[1]
            found = NUMBER_RE.search(head) or NUMBER_RE.search(rhs)
            if found:
                return _format_number_match(found)
    matches = list(NUMBER_RE.finditer(text))
    return _format_number_match(matches[-1]) if matches else None


def numbers_equal(predicted, expected):
    """Compare two extracted numeric strings by exact mathematical value."""
    if predicted is None or expected is None:
        return False
    try:
        left = Decimal(str(predicted).replace(",", "").strip())
        right = Decimal(str(expected).replace(",", "").strip())
        return left == right
    except InvalidOperation:
        return False


def extract_mmlu_pro_answer(text):
    """Extract the last `Answer: <letter>` (A-J), falling back to the last standalone capital A-J."""
    explicit = MMLU_ANSWER_RE.findall(text)
    if explicit:
        return explicit[-1].upper()
    lower_line = MMLU_ANSWER_LOWER_LINE_RE.findall(text)
    if lower_line:
        return lower_line[-1].upper()
    fallback = MMLU_FALLBACK_RE.findall(text)
    return fallback[-1] if fallback else None


def _load_ifeval_registry():
    try:
        from lm_eval.tasks.ifeval import instructions_registry
    except ImportError as exc:
        raise RuntimeError(
            "lm_eval is required to score IFEval items; install it with "
            "`pip install 'lm_eval[ifeval]'` (or `pip install lm-eval langdetect immutabledict nltk`)."
        ) from exc
    return instructions_registry


def _ifeval_loose_variants(response):
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    revised = response.replace("*", "")
    return [
        response,
        revised,
        remove_first,
        remove_last,
        remove_both,
        remove_first.replace("*", ""),
        remove_last.replace("*", ""),
        remove_both.replace("*", ""),
    ]


def check_ifeval_item(item, response, registry=None):
    """Return (strict_list, loose_list) booleans per instruction using lm_eval's IFEval checkers."""
    registry = registry or _load_ifeval_registry()
    prompt = item["prompt"] if "prompt" in item else item["messages"][0]["content"]
    variants = _ifeval_loose_variants(response)
    strict_list = []
    loose_list = []
    for instruction_id, raw_kwargs in itertools.zip_longest(
        item["instruction_id_list"], item.get("kwargs") or (), fillvalue={}
    ):
        instruction_cls = registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)
        kwargs = {key: _clean_kwarg_value(val) for key, val in (raw_kwargs or {}).items() if val is not None}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=prompt)
        strict_ok = bool(response.strip()) and bool(instruction.check_following(response))
        loose_ok = any(bool(candidate.strip()) and bool(instruction.check_following(candidate))
                       for candidate in variants)
        strict_list.append(strict_ok)
        loose_list.append(loose_ok)
    return strict_list, loose_list


def _mean(values):
    values = [float(val) for val in values]
    return statistics.fmean(values) if values else 0.0


def _score_ifeval(items, by_id):
    registry = _load_ifeval_registry()
    prompt_strict = []
    prompt_loose = []
    inst_strict = []
    inst_loose = []
    missing = errors = 0
    for item in items:
        n_inst = len(item["instruction_id_list"])
        response = by_id.get(item["id"])
        if response is None:
            missing += 1
            s_list, l_list = [False] * n_inst, [False] * n_inst
        elif response.get("error"):
            errors += 1
            s_list, l_list = [False] * n_inst, [False] * n_inst
        else:
            s_list, l_list = check_ifeval_item(item, extract_text(response), registry=registry)
        prompt_strict.append(bool(s_list) and all(s_list))
        prompt_loose.append(bool(l_list) and all(l_list))
        inst_strict.extend(s_list)
        inst_loose.extend(l_list)
    return {
        "n_items": len(items),
        "n_instructions": len(inst_strict),
        "missing_responses": missing,
        "error_responses": errors,
        "prompt_strict_accuracy": _mean(prompt_strict),
        "prompt_loose_accuracy": _mean(prompt_loose),
        "instruction_strict_accuracy": _mean(inst_strict),
        "instruction_loose_accuracy": _mean(inst_loose),
        "item_correct": prompt_strict,
    }


def _score_gsm8k(items, by_id):
    corrects = []
    missing = errors = 0
    for item in items:
        response = by_id.get(item["id"])
        if response is None:
            missing += 1
            corrects.append(False)
        elif response.get("error"):
            errors += 1
            corrects.append(False)
        else:
            predicted = extract_gsm8k_answer(extract_text(response))
            corrects.append(numbers_equal(predicted, item["answer"]))
    return {
        "n_items": len(items),
        "missing_responses": missing,
        "error_responses": errors,
        "accuracy": _mean(corrects),
        "item_correct": corrects,
    }


def _score_mmlu_pro(items, by_id):
    corrects = []
    by_cat = {}
    missing = errors = 0
    for item in items:
        category = item["category"]
        bucket = by_cat.setdefault(category, {"corrects": [], "missing": 0, "errors": 0})
        response = by_id.get(item["id"])
        if response is None:
            missing += 1
            bucket["missing"] += 1
            ok = False
        elif response.get("error"):
            errors += 1
            bucket["errors"] += 1
            ok = False
        else:
            predicted = extract_mmlu_pro_answer(extract_text(response))
            ok = predicted is not None and predicted == str(item["answer"]).strip().upper()
        corrects.append(ok)
        bucket["corrects"].append(ok)
    return {
        "n_items": len(items),
        "missing_responses": missing,
        "error_responses": errors,
        "accuracy": _mean(corrects),
        "by_category": {
            cat: {
                "n_items": len(by_cat[cat]["corrects"]),
                "missing_responses": by_cat[cat]["missing"],
                "error_responses": by_cat[cat]["errors"],
                "accuracy": _mean(by_cat[cat]["corrects"]),
            }
            for cat in sorted(by_cat)
        },
        "item_correct": corrects,
    }


def normalise_bfcl_string(value):
    """Apply BFCL string normalisation: lowercase and strip ` ,./-_*^`."""
    return value.lower().translate(BFCL_STRIP_TABLE)


def _allows_omission(allowed_values):
    return any(isinstance(candidate, str) and candidate == "" for candidate in allowed_values)


def bfcl_value_matches(actual, expected):
    """Match a parsed JSON argument value against a single BFCL ground-truth candidate."""
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, str) and isinstance(expected, str):
        return normalise_bfcl_string(actual) == normalise_bfcl_string(expected)
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            bfcl_value_matches(act_elem, exp_elem) for act_elem, exp_elem in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        if any(key not in expected for key in actual):
            return False
        for key, allowed_values in expected.items():
            if isinstance(allowed_values, list):
                if key in actual:
                    if not any(bfcl_value_matches(actual[key], candidate) for candidate in allowed_values):
                        return False
                elif not _allows_omission(allowed_values):
                    return False
            else:
                if key not in actual or not bfcl_value_matches(actual[key], allowed_values):
                    return False
        return True
    return False


def _bfcl_call_matches_gt(mapped_name, call_args, tool_schema, gt_entry):
    if not isinstance(gt_entry, dict) or len(gt_entry) != 1:
        return False
    gt_func_name, gt_params = next(iter(gt_entry.items()))
    if mapped_name != gt_func_name or not isinstance(gt_params, dict):
        return False

    params_schema = (tool_schema.get("function") or {}).get("parameters") or {}
    declared_props = params_schema.get("properties") or {}
    required_params = params_schema.get("required") or ()

    if any(arg_name not in declared_props for arg_name in call_args):
        return False
    if any(req_name not in call_args for req_name in required_params):
        return False

    for param_name, allowed_values in gt_params.items():
        if not isinstance(allowed_values, list):
            allowed_values = [allowed_values]
        if param_name in call_args:
            if not any(bfcl_value_matches(call_args[param_name], candidate) for candidate in allowed_values):
                return False
        elif not _allows_omission(allowed_values):
            return False
    return True


def _evaluate_bfcl_item(item, response):
    """Return `(is_correct, made_call)` for a BFCL item and backend response record."""
    if response is None or response.get("error"):
        return False, False
    parsed = parsing.parse_response(response)
    calls = parsed.get("calls") or []
    made_call = len(calls) > 0
    if parsed.get("truncated") or response.get("finish_reason") == "length":
        return False, made_call
    if item["subset"] == "irrelevance":
        return not made_call, made_call
    if len(calls) != 1:
        return False, made_call

    call = calls[0]
    if not isinstance(call, dict) or call.get("error") or call.get("parse_error"):
        return False, made_call
    call_name = call.get("name")
    if not isinstance(call_name, str):
        return False, made_call

    raw_args = call.get("arguments")
    if isinstance(raw_args, str):
        try:
            call_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return False, made_call
    else:
        call_args = raw_args
    if not isinstance(call_args, dict):
        return False, made_call

    function_names = item.get("function_names")
    if function_names is not None:
        if call_name not in function_names:
            return False, made_call
        mapped_name = function_names[call_name]
    else:
        mapped_name = call_name

    matching_tools = [
        tool for tool in (item.get("tools") or ())
        if isinstance(tool, dict) and (tool.get("function") or {}).get("name") == call_name
    ]
    ground_truth = item.get("ground_truth") or []
    if not matching_tools or not ground_truth:
        return False, made_call

    ok = any(
        _bfcl_call_matches_gt(mapped_name, call_args, tool_schema, gt_entry)
        for tool_schema in matching_tools
        for gt_entry in ground_truth
    )
    return ok, made_call


def check_bfcl_item(item, response):
    """Score one BFCL item with a simplified BFCL AST check over parsed JSON tool calls.

    Rules:
    - Missing, errored or truncated responses (as reported by `glimmer_ci.parsing.parse_response`)
      count as wrong.
    - `irrelevance`: correct iff the reply makes no tool call (`len(calls) == 0`).
    - `simple`, `multiple`, `live_simple` (and any non-irrelevance subset): correct iff the reply
      makes exactly one tool call, its sent name maps via `function_names` to the ground-truth
      function name, every supplied argument is declared in that function's `parameters.properties`,
      every `required` parameter is present, and every parameter in `ground_truth` matches at least
      one allowed value (an omitted parameter is allowed only when `""` is in its allowed list).
    - Value matching: numbers (`int`/`float`) compare numerically (`5 == 5.0`, while `bool` never
      matches a number); strings compare after BFCL normalisation (lowercase and remove
      ` ,./-_*^`); lists match element-wise; dicts match key-by-key where each ground-truth value
      is a list of allowed values (no extra keys; a missing key is allowed only when `""` is in its
      allowed list).
    """
    ok, _ = _evaluate_bfcl_item(item, response)
    return ok


def _score_bfcl(items, by_id):
    corrects = []
    by_subset = {}
    missing = errors = 0
    for item in items:
        subset = item["subset"]
        bucket = by_subset.setdefault(
            subset, {"corrects": [], "false_calls": [], "missing": 0, "errors": 0}
        )
        response = by_id.get(item["id"])
        if response is None:
            missing += 1
            bucket["missing"] += 1
            ok, made_call = False, False
        elif response.get("error"):
            errors += 1
            bucket["errors"] += 1
            ok, made_call = False, False
        else:
            ok, made_call = _evaluate_bfcl_item(item, response)
        corrects.append(ok)
        bucket["corrects"].append(ok)
        if subset == "irrelevance":
            bucket["false_calls"].append(made_call)

    ordered_subsets = [s for s in BFCL_SUBSETS if s in by_subset] + sorted(
        s for s in by_subset if s not in BFCL_SUBSETS
    )
    by_subset_out = {}
    for sub in ordered_subsets:
        sub_entry = {
            "n_items": len(by_subset[sub]["corrects"]),
            "missing_responses": by_subset[sub]["missing"],
            "error_responses": by_subset[sub]["errors"],
            "accuracy": _mean(by_subset[sub]["corrects"]),
        }
        if sub == "irrelevance":
            sub_entry["false_call_rate"] = _mean(by_subset[sub]["false_calls"])
        by_subset_out[sub] = sub_entry

    result = {
        "n_items": len(items),
        "missing_responses": missing,
        "error_responses": errors,
        "accuracy": _mean(corrects),
        "by_subset": by_subset_out,
        "item_correct": corrects,
    }
    if "irrelevance" in by_subset_out:
        result["irrelevance_false_call_rate"] = by_subset_out["irrelevance"]["false_call_rate"]
    return result


def score_responses_for_file(items, responses):
    """Score one responses file (one sampling seed) across all tasks present in `items`."""
    if not items:
        raise ValueError("items must not be empty")
    by_id = {}
    for record in responses:
        if record["id"] in by_id:
            raise ValueError(f"two responses for item {record['id']!r}")
        by_id[record["id"]] = record

    grouped = {}
    seen_ids = set()
    for item in items:
        if item["id"] in seen_ids:
            raise ValueError(f"duplicate item id {item['id']!r}")
        seen_ids.add(item["id"])
        task = item["task"]
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
        grouped.setdefault(task, []).append(item)

    tasks_out = {}
    if IFEVAL in grouped:
        tasks_out[IFEVAL] = _score_ifeval(grouped[IFEVAL], by_id)
    if GSM8K in grouped:
        tasks_out[GSM8K] = _score_gsm8k(grouped[GSM8K], by_id)
    if MMLU_PRO in grouped:
        tasks_out[MMLU_PRO] = _score_mmlu_pro(grouped[MMLU_PRO], by_id)
    if BFCL in grouped:
        tasks_out[BFCL] = _score_bfcl(grouped[BFCL], by_id)

    missing = sum(section["missing_responses"] for section in tasks_out.values())
    errors = sum(section["error_responses"] for section in tasks_out.values())
    unknown = sum(1 for key in by_id if key not in seen_ids)
    return {
        "missing_responses": missing,
        "error_responses": errors,
        "unknown_response_ids": unknown,
        "tasks": tasks_out,
    }


def _metric_summary(values, n):
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": n,
        "n_files": len(values),
    }


def summarise_across_files(per_file):
    """Aggregate per-file task metrics into {mean, std, n, n_files}."""
    if not per_file:
        raise ValueError("at least one responses file is required")
    first_tasks = per_file[0]["tasks"]
    summary = {}
    if IFEVAL in first_tasks:
        n_items = first_tasks[IFEVAL]["n_items"]
        n_inst = first_tasks[IFEVAL]["n_instructions"]
        sections = [entry["tasks"][IFEVAL] for entry in per_file]
        summary[IFEVAL] = {
            "n_items": n_items,
            "n_instructions": n_inst,
            "missing_responses": sum(s["missing_responses"] for s in sections),
            "error_responses": sum(s["error_responses"] for s in sections),
            "prompt_strict_accuracy": _metric_summary([s["prompt_strict_accuracy"] for s in sections], n_items),
            "prompt_loose_accuracy": _metric_summary([s["prompt_loose_accuracy"] for s in sections], n_items),
            "instruction_strict_accuracy": _metric_summary(
                [s["instruction_strict_accuracy"] for s in sections], n_inst
            ),
            "instruction_loose_accuracy": _metric_summary(
                [s["instruction_loose_accuracy"] for s in sections], n_inst
            ),
        }
    if GSM8K in first_tasks:
        n_items = first_tasks[GSM8K]["n_items"]
        sections = [entry["tasks"][GSM8K] for entry in per_file]
        summary[GSM8K] = {
            "n_items": n_items,
            "missing_responses": sum(s["missing_responses"] for s in sections),
            "error_responses": sum(s["error_responses"] for s in sections),
            "accuracy": _metric_summary([s["accuracy"] for s in sections], n_items),
        }
    if MMLU_PRO in first_tasks:
        n_items = first_tasks[MMLU_PRO]["n_items"]
        sections = [entry["tasks"][MMLU_PRO] for entry in per_file]
        categories = list(first_tasks[MMLU_PRO]["by_category"])
        summary[MMLU_PRO] = {
            "n_items": n_items,
            "missing_responses": sum(s["missing_responses"] for s in sections),
            "error_responses": sum(s["error_responses"] for s in sections),
            "accuracy": _metric_summary([s["accuracy"] for s in sections], n_items),
            "by_category": {
                cat: {
                    "n_items": first_tasks[MMLU_PRO]["by_category"][cat]["n_items"],
                    "missing_responses": sum(s["by_category"][cat]["missing_responses"] for s in sections),
                    "error_responses": sum(s["by_category"][cat]["error_responses"] for s in sections),
                    "accuracy": _metric_summary(
                        [s["by_category"][cat]["accuracy"] for s in sections],
                        first_tasks[MMLU_PRO]["by_category"][cat]["n_items"],
                    ),
                }
                for cat in categories
            },
        }
    if BFCL in first_tasks:
        n_items = first_tasks[BFCL]["n_items"]
        sections = [entry["tasks"][BFCL] for entry in per_file]
        subsets = list(first_tasks[BFCL]["by_subset"])
        by_subset_summary = {}
        for sub in subsets:
            sub_n = first_tasks[BFCL]["by_subset"][sub]["n_items"]
            sub_summary = {
                "n_items": sub_n,
                "missing_responses": sum(s["by_subset"][sub]["missing_responses"] for s in sections),
                "error_responses": sum(s["by_subset"][sub]["error_responses"] for s in sections),
                "accuracy": _metric_summary([s["by_subset"][sub]["accuracy"] for s in sections], sub_n),
            }
            if sub == "irrelevance":
                sub_summary["false_call_rate"] = _metric_summary(
                    [s["by_subset"][sub]["false_call_rate"] for s in sections], sub_n
                )
            by_subset_summary[sub] = sub_summary
        bfcl_summary = {
            "n_items": n_items,
            "missing_responses": sum(s["missing_responses"] for s in sections),
            "error_responses": sum(s["error_responses"] for s in sections),
            "accuracy": _metric_summary([s["accuracy"] for s in sections], n_items),
            "by_subset": by_subset_summary,
        }
        if "irrelevance" in by_subset_summary:
            bfcl_summary["irrelevance_false_call_rate"] = by_subset_summary["irrelevance"]["false_call_rate"]
        summary[BFCL] = bfcl_summary
    return summary


def item_scores(items, per_file):
    """Per-item scores averaged over files, by task and by BFCL subset (IFEval: prompt strict)."""
    by_task = {}
    for item in items:
        by_task.setdefault(item["task"], []).append(item)
    scores = {}
    for task, task_items in by_task.items():
        means = [statistics.fmean(float(entry["tasks"][task]["item_correct"][index]) for entry in per_file)
                 for index in range(len(task_items))]
        scores[task] = {"ids": [item["id"] for item in task_items], "scores": means}
        if task == BFCL:
            for subset in sorted({item["subset"] for item in task_items}):
                picked = [index for index, item in enumerate(task_items) if item["subset"] == subset]
                scores[f"{BFCL}:{subset}"] = {"ids": [task_items[index]["id"] for index in picked],
                                              "scores": [means[index] for index in picked]}
    return scores


def compare_to_base(base_report, report):
    """Paired difference from the base report per group: mean per-item difference, its standard error, 95% CI."""
    if base_report.get("items_sha256") != report["items_sha256"]:
        raise ValueError("base and model were scored on different item files (items_sha256 differs)")
    if "item_scores" not in base_report:
        raise ValueError("the base report has no item_scores; re-score it with this version")
    result = {}
    for group, scored in report["item_scores"].items():
        base = base_report["item_scores"][group]["scores"]
        differences = [model - reference for model, reference in zip(scored["scores"], base, strict=True)]
        difference = statistics.fmean(differences)
        error = statistics.stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else 0.0
        result[group] = {
            "base": statistics.fmean(base),
            "model": statistics.fmean(scored["scores"]),
            "difference": difference,
            "standard_error": error,
            "ci_95": [difference - 1.96 * error, difference + 1.96 * error],
        }
    return result


def evaluate(items_path, response_paths):
    """Score one or more response JSONL files against items_path and return the full report dict."""
    if not response_paths:
        raise ValueError("at least one --responses path is required")
    items = read_jsonl(items_path)
    per_file = []
    for path in response_paths:
        scored = score_responses_for_file(items, read_jsonl(path))
        per_file.append({"responses": str(path), **scored})
    return {
        "items": str(items_path),
        "items_sha256": file_sha256(items_path),
        "n_items": len(items),
        "n_files": len(per_file),
        "missing_responses": sum(entry["missing_responses"] for entry in per_file),
        "error_responses": sum(entry["error_responses"] for entry in per_file),
        "per_file": per_file,
        "summary": summarise_across_files(per_file),
        "item_scores": item_scores(items, per_file),
    }


def format_table(report):
    """Compact summary table with columns (task, metric, mean, std, n)."""
    summary = report["summary"]
    rows = []
    if IFEVAL in summary:
        for metric in ("prompt_strict_accuracy", "prompt_loose_accuracy",
                       "instruction_strict_accuracy", "instruction_loose_accuracy"):
            rows.append((IFEVAL, metric, summary[IFEVAL][metric]))
    if GSM8K in summary:
        rows.append((GSM8K, "accuracy", summary[GSM8K]["accuracy"]))
    if MMLU_PRO in summary:
        rows.append((MMLU_PRO, "accuracy", summary[MMLU_PRO]["accuracy"]))
        for cat, cat_summary in summary[MMLU_PRO]["by_category"].items():
            rows.append((MMLU_PRO, f"category:{cat}", cat_summary["accuracy"]))
    if BFCL in summary:
        rows.append((BFCL, "accuracy", summary[BFCL]["accuracy"]))
        for sub, sub_summary in summary[BFCL]["by_subset"].items():
            rows.append((BFCL, f"subset:{sub}", sub_summary["accuracy"]))
        if "irrelevance" in summary[BFCL]["by_subset"]:
            rows.append((
                "bfcl_irrelevance",
                "false_call_rate",
                summary[BFCL]["irrelevance_false_call_rate"],
            ))

    task_width = max([10, *(len(task) for task, _, _ in rows)])
    metric_width = max([len("metric"), *(len(metric) for _, metric, _ in rows)])
    lines = [f"{'task':{task_width}s} {'metric':{metric_width}s} {'mean':>8s} {'std':>8s} {'n':>6s}"]
    for task, metric, stat in rows:
        lines.append(
            f"{task:{task_width}s} {metric:{metric_width}s} {stat['mean']:8.4f} {stat['std']:8.4f} {stat['n']:6d}"
        )
    lines.append(
        f"files={report['n_files']} missing={report['missing_responses']} errors={report['error_responses']}"
    )
    for group, paired in report.get("base_comparison", {}).items():
        low, high = paired["ci_95"]
        lines.append(f"paired {group}: {paired['difference']:+.4f} vs base (95% CI {low:+.4f} to {high:+.4f})")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description="Build and score the general-check suite.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build items.jsonl from IFEval, GSM8K, MMLU-Pro and BFCL.")
    build_parser.add_argument("--out", required=True, help="Output items.jsonl path.")
    build_parser.add_argument("--gsm8k", type=int, default=300, help="First N GSM8K test rows.")
    build_parser.add_argument("--mmlu-pro-per-category", type=int, default=20,
                              help="Sampled MMLU-Pro test rows per category.")
    build_parser.add_argument("--bfcl-per-subset", type=int, default=200,
                              help="Sampled BFCL v3 rows per subset.")
    build_parser.add_argument("--bfcl-dir", default="data/bfcl",
                              help="Directory holding local BFCL v3 JSONL files and possible_answer/.")
    build_parser.add_argument("--seed", type=int, default=0, help="Sampling seed for MMLU-Pro and BFCL.")

    score_parser = subparsers.add_parser("score", help="Score glimmer_ci.backends response files.")
    score_parser.add_argument("--items", required=True, help="Input items.jsonl path.")
    score_parser.add_argument("--responses", action="extend", nargs="+", required=True,
                              help="One responses.jsonl file per sampling seed (repeatable).")
    score_parser.add_argument("--out", required=True, help="Output report.json path.")
    score_parser.add_argument("--base-report", help="Base model's report.json on the same items, for paired CIs.")

    args = parser.parse_args(argv)
    if args.command == "build":
        items = build_from_hub(
            args.out,
            gsm8k_limit=args.gsm8k,
            mmlu_pro_per_category=args.mmlu_pro_per_category,
            seed=args.seed,
            bfcl_per_subset=args.bfcl_per_subset,
            bfcl_dir=args.bfcl_dir,
        )
        print(f"wrote {len(items)} items to {args.out}")
        return
    report = evaluate(args.items, args.responses)
    if args.base_report:
        base_report = json.loads(Path(args.base_report).read_text(encoding="utf-8"))
        report["base_comparison"] = compare_to_base(base_report, report)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_table(report))


if __name__ == "__main__":
    main()
