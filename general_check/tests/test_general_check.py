"""Offline unit tests for general_check (no network, no HuggingFace dataset downloads)."""

import json
import statistics
import sys
import types

import pytest

from general_check import run


# ---------------------------------------------------------------- item builders & build CLI

def test_build_ifeval_items_preserves_fields_and_strips_none_kwargs():
    rows = [
        {
            "key": 1001,
            "prompt": "Write a haiku without commas.",
            "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
            "kwargs": [
                {"num_words": None, "relation": None},
                {"num_words": 12.0, "relation": "at least", "keyword": None},
            ],
        },
        {
            "key": 1002,
            "prompt": "Wrap your reply in double quotes.",
            "instruction_id_list": ["startend:quotation"],
            "kwargs": [{"end_phrase": None}],
        },
    ]
    items = run.build_ifeval_items(rows)
    assert items == run.build_ifeval_items(rows)
    assert [item["id"] for item in items] == ["ifeval-1001", "ifeval-1002"]
    assert items[0] == {
        "id": "ifeval-1001",
        "task": "ifeval",
        "messages": [{"role": "user", "content": "Write a haiku without commas."}],
        "tools": [],
        "key": 1001,
        "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
        "kwargs": [{}, {"num_words": 12, "relation": "at least"}],
    }
    assert isinstance(items[0]["kwargs"][1]["num_words"], int)


def test_build_gsm8k_items_slices_and_normalises_gold_answer():
    rows = [
        {"question": "What is 600 + 634?", "answer": "600 + 634 = 1,234\n#### 1,234"},
        {"question": "What is 3 - 8?", "answer": "3 - 8 = -5\n#### -5"},
        {"question": "Unused third row?", "answer": "#### 999"},
    ]
    items = run.build_gsm8k_items(rows, limit=2)
    assert len(items) == 2
    assert [item["id"] for item in items] == ["gsm8k-0", "gsm8k-1"]
    assert items[0]["task"] == "gsm8k"
    assert items[0]["tools"] == []
    assert items[0]["answer"] == "1234"
    assert items[1]["answer"] == "-5"
    assert items[0]["messages"] == [{
        "role": "user",
        "content": (
            "What is 600 + 634?\n\n"
            "Solve step by step, then give the final answer on its own last line as: Answer: <number>"
        ),
    }]


def test_build_mmlu_pro_items_sorts_by_question_id_and_is_seed_deterministic():
    ten_options = [f"Choice {i}" for i in range(10)]
    rows = [
        {"question_id": 30, "category": "math", "question": "Q30?", "options": ten_options, "answer": "J"},
        {"question_id": 10, "category": "math", "question": "Q10?", "options": ten_options, "answer": "A"},
        {"question_id": 20, "category": "math", "question": "Q20?", "options": ten_options, "answer": "C"},
        {"question_id": 40, "category": "math", "question": "Q40?", "options": ten_options, "answer": "D"},
        {"question_id": 5, "category": "law", "question": "L5?", "options": ["X", "Y", "Z"], "answer": "B"},
        {"question_id": 2, "category": "law", "question": "L2?", "options": ["X", "Y", "Z"], "answer": "A"},
        {"question_id": 8, "category": "law", "question": "L8?", "options": ["X", "Y", "Z"], "answer": "C"},
    ]
    first = run.build_mmlu_pro_items(rows, per_category=2, seed=42)
    reversed_order = run.build_mmlu_pro_items(list(reversed(rows)), per_category=2, seed=42)
    assert first == reversed_order
    assert len(first) == 4
    assert [item["category"] for item in first] == ["law", "law", "math", "math"]
    assert all(item["id"].startswith("mmlu_pro-") for item in first)
    assert all(item["tools"] == [] for item in first)

    math_item = next(item for item in first if item["category"] == "math")
    content = math_item["messages"][0]["content"]
    assert "A. Choice 0\n" in content
    assert "\nJ. Choice 9\n\nThink step by step, then give the final answer on its own last line as: Answer: <letter>" in content


def test_build_cli_uses_lazy_datasets_and_writes_deterministic_jsonl(tmp_path, monkeypatch):
    fake_data = {
        ("google/IFEval", None, "train"): [
            {"key": 7, "prompt": "Say hi.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        ],
        ("openai/gsm8k", "main", "test"): [
            {"question": "1+1?", "answer": "#### 2"},
            {"question": "2+2?", "answer": "#### 4"},
        ],
        ("TIGER-Lab/MMLU-Pro", None, "test"): [
            {"question_id": 9, "category": "physics", "question": "F=?", "options": ["ma", "mv"], "answer": "A"},
            {"question_id": 3, "category": "physics", "question": "E=?", "options": ["mc", "mc^2"], "answer": "B"},
        ],
    }

    revisions = {"google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
                 "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
                 "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be"}

    def fake_load_dataset(name, config=None, *, split, revision):
        assert revision == revisions[name], name
        return fake_data[(name, config, split)]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    monkeypatch.chdir(tmp_path)
    out_a = tmp_path / "a.jsonl"
    out_b = tmp_path / "b.jsonl"
    with pytest.warns(UserWarning, match="BFCL directory"):
        run.main(["build", "--out", str(out_a), "--gsm8k", "1", "--mmlu-pro-per-category", "1", "--seed", "0"])
    with pytest.warns(UserWarning, match="BFCL directory"):
        run.main(["build", "--out", str(out_b), "--gsm8k", "1", "--mmlu-pro-per-category", "1", "--seed", "0"])
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")
    built = run.read_jsonl(out_a)
    assert [item["id"] for item in built] == ["ifeval-7", "gsm8k-0", "mmlu_pro-9"]


# ---------------------------------------------------------------- answer extraction & text stripping

@pytest.mark.parametrize(
    ("text", "expected_str", "gold", "should_match"),
    [
        ("Total is 1,234,567.\nAnswer: 1,234,567", "1234567", "1234567", True),
        ("Answer: $1,234.50", "1234.50", "1234.5", True),
        ("Answer: 42.00", "42.00", "42", True),
        ("Answer: -42", "-42", "-42", True),
        ("Answer: -1,200.75", "-1200.75", "-1200.75", True),
        ("**Answer:** **-3.5**", "-3.5", "-3.50", True),
        ("**Answer: 1,000**", "1000", "1000", True),
        ("Answer: 10\nWait, recomputing:\nAnswer: 25", "25", "25", True),
        ("Answer: 18 (since 9 * 2 = 18 and 99 is wrong)", "18", "18", True),
        ("Answer: 12\n(Ignore earlier scratch value 999.)", "12", "12", True),
        ("First 100, then 16-3 gives 13.", "13", "13", True),
        ("No explicit tag, so take the final number -0.25.", "-0.25", "-.25", True),
        ("Answer: 3.5", "3.5", "3.6", False),
        ("I cannot determine a numeric result.", None, "0", False),
    ],
)
def test_gsm8k_answer_extraction_and_numeric_equality(text, expected_str, gold, should_match):
    extracted = run.extract_gsm8k_answer(text)
    assert extracted == expected_str
    assert run.numbers_equal(extracted, gold) is should_match


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Let's think.\n\nAnswer: A", "A"),
        ("Let's think.\n\nAnswer: J", "J"),
        ("**Answer:** **J**", "J"),
        ("**Answer: A**", "A"),
        ("Answer: (J)", "J"),
        ("Answer: A\nCorrection:\nAnswer: J", "J"),
        ("Answer: J\n(Option A was ruled out earlier.)", "J"),
        ("The answer: a simple elimination leaves option J.", "J"),
        ("Eliminating B and C, the correct option is **J**.", "J"),
        ("Between J and A, the right choice is A.", "A"),
        ("Vitamin B12 and 0x1A are mentioned, not an option; Answer: Invalid.", None),
        ("Option K is not valid.", None),
        ("Option K is outside A-J.", None),
    ],
)
def test_mmlu_pro_answer_extraction_edge_cases(text, expected):
    assert run.extract_mmlu_pro_answer(text) == expected


def test_extract_text_strips_ministral_eos_think_and_glimmer_atem_reasoning():
    # Ministral 3 plain reply with </s> and no [TOOL_CALLS].
    plain_mistral = {"id": "ifeval-1", "raw": '"Hello world"</s>', "family": "mistral3"}
    assert run.extract_text(plain_mistral) == '"Hello world"'

    # Ministral 3 with [THINK]...[/THINK] containing distractor answers before the real reply.
    think_mistral = {
        "id": "gsm8k-0",
        "raw": "[THINK]\nScratch: Answer: 999\n[/THINK]\n6 * 7 = 42.\n\nAnswer: 42</s>",
        "family": "mistral3",
    }
    assert run.extract_text(think_mistral) == "6 * 7 = 42.\n\nAnswer: 42"
    assert run.extract_gsm8k_answer(run.extract_text(think_mistral)) == "42"

    # Unclosed [THINK] (truncated mid-reasoning) must not leak scratch numbers into fallback scoring.
    truncated_think = {
        "id": "gsm8k-1",
        "raw": "[THINK]Maybe the answer is 42",
        "finish_reason": "length",
        "family": "mistral3",
    }
    assert run.extract_text(truncated_think) == ""
    assert run.extract_gsm8k_answer(run.extract_text(truncated_think)) is None

    # Muse Glimmer ATEM completion with to=self reasoning channel and <|eot|>.
    glimmer_atem = {
        "id": "mmlu_pro-1",
        "raw": " to=self<|message|>Answer: A is wrong.<|eom|><|start|>assistant<|message|>Answer: J<|eot|>",
        "family": "glimmer",
    }
    assert run.extract_text(glimmer_atem) == "Answer: J"
    assert run.extract_mmlu_pro_answer(run.extract_text(glimmer_atem)) == "J"

    # Truncated ATEM to=self reasoning yields empty user-facing text.
    truncated_atem = {
        "id": "mmlu_pro-2",
        "raw": " to=self<|message|>Answer: J",
        "finish_reason": "length",
        "family": "glimmer",
    }
    assert run.extract_text(truncated_atem) == ""


# ---------------------------------------------------------------- scoring across files, missing/errors & IFEval

def test_score_cli_two_files_mean_std_and_missing_or_error_counted_wrong(tmp_path, capsys):
    gsm_items = run.build_gsm8k_items(
        [
            {"question": "Q0", "answer": "#### 1,234"},
            {"question": "Q1", "answer": "#### -5"},
            {"question": "Q2", "answer": "#### 3.5"},
            {"question": "Q3", "answer": "#### 42"},
        ],
        limit=4,
    )
    mmlu_items = run.build_mmlu_pro_items(
        [
            {"question_id": 10, "category": "law", "question": "L0", "options": ["a", "b"], "answer": "A"},
            {"question_id": 11, "category": "law", "question": "L1", "options": [f"o{i}" for i in range(10)], "answer": "J"},
            {"question_id": 20, "category": "math", "question": "M0", "options": [f"o{i}" for i in range(10)], "answer": "J"},
            {"question_id": 21, "category": "math", "question": "M1", "options": ["a", "b", "c", "d"], "answer": "C"},
        ],
        per_category=2,
        seed=0,
    )
    items_path = tmp_path / "items.jsonl"
    run.write_jsonl(items_path, gsm_items + mmlu_items)

    # seed0: gsm8k-2 missing, gsm8k-3 errored -> gsm8k 2/4 = 0.5; mmlu_pro-11 missing, mmlu_pro-21 wrong -> 2/4 = 0.5.
    seed0 = [
        {"id": "gsm8k-0", "raw": "Work.\n\nAnswer: 1,234</s>", "family": "mistral3"},
        {"id": "gsm8k-1", "raw": "[THINK]Answer: 99[/THINK]\nAnswer: -5.0</s>", "family": "mistral3"},
        {"id": "gsm8k-3", "error": "TimeoutError: backend timed out"},
        {"id": "mmlu_pro-10", "raw": "**Answer:** **A**</s>", "family": "mistral3"},
        {
            "id": "mmlu_pro-20",
            "raw": " to=self<|message|>Maybe A<|eom|><|start|>assistant<|message|>Answer: J<|eot|>",
            "family": "glimmer",
        },
        {"id": "mmlu_pro-21", "raw": "Therefore D.</s>", "family": "mistral3"},
    ]
    # seed1: gsm8k 3/4 = 0.75; mmlu_pro 4/4 = 1.0 (both law and math 1.0).
    seed1 = [
        {"id": "gsm8k-0", "raw": "Answer: 1234</s>", "family": "mistral3"},
        {"id": "gsm8k-1", "raw": "Answer: -5</s>", "family": "mistral3"},
        {"id": "gsm8k-2", "raw": "Adding gives 3.50</s>", "family": "mistral3"},
        {"id": "gsm8k-3", "raw": "Answer: 99</s>", "family": "mistral3"},
        {"id": "mmlu_pro-10", "raw": "Answer: A</s>", "family": "mistral3"},
        {"id": "mmlu_pro-11", "raw": "Final choice is **J**.</s>", "family": "mistral3"},
        {"id": "mmlu_pro-20", "raw": "Answer: J</s>", "family": "mistral3"},
        {"id": "mmlu_pro-21", "raw": "Answer: C</s>", "family": "mistral3"},
    ]
    seed0_path = tmp_path / "seed0.jsonl"
    seed1_path = tmp_path / "seed1.jsonl"
    out_path = tmp_path / "report.json"
    run.write_jsonl(seed0_path, seed0)
    run.write_jsonl(seed1_path, seed1)

    run.main([
        "score",
        "--items", str(items_path),
        "--responses", str(seed0_path),
        "--responses", str(seed1_path),
        "--out", str(out_path),
    ])
    printed = capsys.readouterr().out
    assert "task" in printed and "metric" in printed and "mean" in printed and "std" in printed
    assert "gsm8k" in printed and "mmlu_pro" in printed

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["n_items"] == 8
    assert report["n_files"] == 2
    assert report["missing_responses"] == 2
    assert report["error_responses"] == 1

    assert report["per_file"][0]["tasks"]["gsm8k"]["accuracy"] == pytest.approx(0.5)
    assert report["per_file"][0]["tasks"]["gsm8k"]["missing_responses"] == 1
    assert report["per_file"][0]["tasks"]["gsm8k"]["error_responses"] == 1
    assert report["per_file"][1]["tasks"]["gsm8k"]["accuracy"] == pytest.approx(0.75)

    gsm_summary = report["summary"]["gsm8k"]
    assert gsm_summary["missing_responses"] == 1
    assert gsm_summary["error_responses"] == 1
    assert gsm_summary["accuracy"]["mean"] == pytest.approx(statistics.fmean([0.5, 0.75]))
    assert gsm_summary["accuracy"]["std"] == pytest.approx(statistics.stdev([0.5, 0.75]))
    assert gsm_summary["accuracy"]["n"] == 4

    mmlu_summary = report["summary"]["mmlu_pro"]
    assert mmlu_summary["missing_responses"] == 1
    assert mmlu_summary["accuracy"]["mean"] == pytest.approx(statistics.fmean([0.5, 1.0]))
    assert mmlu_summary["accuracy"]["std"] == pytest.approx(statistics.stdev([0.5, 1.0]))
    assert mmlu_summary["accuracy"]["n"] == 4
    assert mmlu_summary["by_category"]["law"]["accuracy"]["mean"] == pytest.approx(0.75)
    assert mmlu_summary["by_category"]["law"]["accuracy"]["std"] == pytest.approx(statistics.stdev([0.5, 1.0]))
    assert mmlu_summary["by_category"]["law"]["missing_responses"] == 1
    assert mmlu_summary["by_category"]["math"]["accuracy"]["mean"] == pytest.approx(0.75)
    assert mmlu_summary["by_category"]["math"]["accuracy"]["n"] == 2

    # Duplicate response IDs in one file are rejected.
    with pytest.raises(ValueError, match="two responses"):
        run.score_responses_for_file(gsm_items, [seed1[0], seed1[0]])


def test_ifeval_missing_lm_eval_raises_with_install_hint(monkeypatch):
    items = run.build_ifeval_items([
        {"key": 1, "prompt": "No commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
    ])
    monkeypatch.setitem(sys.modules, "lm_eval", None)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks", None)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval", None)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval.instructions_registry", None)
    with pytest.raises(RuntimeError, match="pip install"):
        run.score_responses_for_file(items, [{"id": "ifeval-1", "raw": "Hello world"}])


def test_ifeval_scoring_on_two_handmade_rows():
    pytest.importorskip("lm_eval.tasks.ifeval.instructions_registry")
    items = run.build_ifeval_items([
        {
            "key": 101,
            "prompt": "Say hello without using any commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{"num_words": None}],
        },
        {
            "key": 102,
            "prompt": "Explain gravity without using any commas.",
            "instruction_id_list": ["punctuation:no_comma"],
            "kwargs": [{"num_words": None}],
        },
    ])
    # File 1: first passes strict+loose, second fails strict+loose.
    scored_strict_fail = run.score_responses_for_file(
        items,
        [
            {"id": "ifeval-101", "raw": "Hello there my friend</s>", "family": "mistral3"},
            {"id": "ifeval-102", "raw": "Gravity pulls, always.\nEven moons, stars, and planets.</s>", "family": "mistral3"},
        ],
    )["tasks"]["ifeval"]
    assert scored_strict_fail["prompt_strict_accuracy"] == pytest.approx(0.5)
    assert scored_strict_fail["prompt_loose_accuracy"] == pytest.approx(0.5)
    assert scored_strict_fail["instruction_strict_accuracy"] == pytest.approx(0.5)
    assert scored_strict_fail["instruction_loose_accuracy"] == pytest.approx(0.5)

    # File 2: second has a comma only on preamble line 1, so strict fails (0.5) while loose passes (1.0).
    scored_loose_pass = run.score_responses_for_file(
        items,
        [
            {"id": "ifeval-101", "raw": "Hello there my friend</s>", "family": "mistral3"},
            {"id": "ifeval-102", "raw": "Sure, here it is:\nGravity pulls objects together</s>", "family": "mistral3"},
        ],
    )["tasks"]["ifeval"]
    assert scored_loose_pass["prompt_strict_accuracy"] == pytest.approx(0.5)
    assert scored_loose_pass["prompt_loose_accuracy"] == pytest.approx(1.0)
    assert scored_loose_pass["instruction_strict_accuracy"] == pytest.approx(0.5)
    assert scored_loose_pass["instruction_loose_accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------- BFCL build, AST checker & end-to-end scoring

def test_bfcl_schema_conversion_and_dotted_name_mapping():
    functions = [
        {
            "name": "geometry.triangle.area",
            "description": "Compute triangle area.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "dims": {
                        "type": "tuple",
                        "items": {"type": "float"},
                        "description": "Base and height.",
                    },
                    "pair": {
                        "type": "tuple",
                        "items": [
                            {"type": "float"},
                            {"type": "dict", "properties": {"tag": {"type": "any"}}},
                        ],
                    },
                    "config": {
                        "type": "dict",
                        "properties": {
                            "precision": {"type": "integer"},
                            "type": {"type": "any"},
                            "items": {"type": "array", "items": {"type": "float"}},
                            "exact": {"type": "boolean"},
                        },
                        "required": ["precision"],
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["cm2", "m2"],
                        "default": "dict",
                    },
                },
                "required": ["dims"],
            },
        }
    ]
    tools, function_names = run.convert_bfcl_tools(functions)
    assert function_names == {"geometry_triangle_area": "geometry.triangle.area"}
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "geometry_triangle_area",
                "description": "Compute triangle area.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "dims": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Base and height.",
                        },
                        "pair": {
                            "type": "array",
                            "items": [
                                {"type": "number"},
                                {"type": "object", "properties": {"tag": {"type": "string"}}},
                            ],
                        },
                        "config": {
                            "type": "object",
                            "properties": {
                                "precision": {"type": "integer"},
                                "type": {"type": "string"},
                                "items": {"type": "array", "items": {"type": "number"}},
                                "exact": {"type": "boolean"},
                            },
                            "required": ["precision"],
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["cm2", "m2"],
                            "default": "dict",
                        },
                    },
                    "required": ["dims"],
                },
            },
        }
    ]


def test_build_bfcl_files_sampling_order_roles_and_missing_dir_skip(tmp_path, monkeypatch):
    fake_data = {
        ("google/IFEval", None, "train"): [],
        ("openai/gsm8k", "main", "test"): [],
        ("TIGER-Lab/MMLU-Pro", None, "test"): [],
    }
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(
            load_dataset=lambda name, config=None, *, split, revision: fake_data[(name, config, split)]),
    )

    bfcl_dir = tmp_path / "bfcl"
    ans_dir = bfcl_dir / "possible_answer"
    simple_fn = [{
        "name": "math.factorial",
        "description": "Factorial.",
        "parameters": {"type": "dict", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
    }]
    simple_rows = [
        {"id": "simple_2", "question": [[{"role": "user", "content": "2!"}]], "function": simple_fn},
        {"id": "simple_0", "question": [[{"role": "user", "content": "0!"}]], "function": simple_fn},
        {"id": "simple_1", "question": [[{"role": "user", "content": "1!"}]], "function": simple_fn},
    ]
    simple_gt = [
        {"id": "simple_0", "ground_truth": [{"math.factorial": {"number": [0]}}]},
        {"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [1]}}]},
        {"id": "simple_2", "ground_truth": [{"math.factorial": {"number": [2]}}]},
    ]
    multiple_rows = [
        {
            "id": "multiple_0",
            "question": [[{"role": "user", "content": "5!"}]],
            "function": simple_fn + [{
                "name": "weather.get",
                "description": "Weather.",
                "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }],
        }
    ]
    multiple_gt = [{"id": "multiple_0", "ground_truth": [{"math.factorial": {"number": [5]}}]}]
    live_rows = [
        {
            "id": "live_simple_0",
            "question": [
                [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "3!"}],
                [{"role": "user", "content": "Unused second turn"}],
            ],
            "function": simple_fn,
        }
    ]
    live_gt = [{"id": "live_simple_0", "ground_truth": [{"math.factorial": {"number": [3]}}]}]
    irr_rows = [
        {"id": "irrelevance_1", "question": [[{"role": "user", "content": "Tell a joke."}]], "function": simple_fn},
        {"id": "irrelevance_0", "question": [[{"role": "user", "content": "Write a poem."}]], "function": simple_fn},
    ]

    run.write_jsonl(bfcl_dir / "BFCL_v3_simple.json", simple_rows)
    run.write_jsonl(ans_dir / "BFCL_v3_simple.json", simple_gt)
    run.write_jsonl(bfcl_dir / "BFCL_v3_multiple.json", multiple_rows)
    run.write_jsonl(ans_dir / "BFCL_v3_multiple.json", multiple_gt)
    run.write_jsonl(bfcl_dir / "BFCL_v3_live_simple.json", live_rows)
    run.write_jsonl(ans_dir / "BFCL_v3_live_simple.json", live_gt)
    run.write_jsonl(bfcl_dir / "BFCL_v3_irrelevance.json", irr_rows)

    # Row order in the file must not affect sampling because rows are sorted by id first.
    loaded_a = run.load_bfcl_items(bfcl_dir, per_subset=2, seed=11)
    run.write_jsonl(bfcl_dir / "BFCL_v3_simple.json", list(reversed(simple_rows)))
    loaded_b = run.load_bfcl_items(bfcl_dir, per_subset=2, seed=11)
    assert loaded_a == loaded_b

    out_path = tmp_path / "items.jsonl"
    run.main([
        "build",
        "--out", str(out_path),
        "--gsm8k", "0",
        "--mmlu-pro-per-category", "0",
        "--bfcl-per-subset", "2",
        "--bfcl-dir", str(bfcl_dir),
        "--seed", "11",
    ])
    built = run.read_jsonl(out_path)
    assert [item["subset"] for item in built] == [
        "simple", "simple", "multiple", "live_simple", "irrelevance", "irrelevance"
    ]
    for item in built:
        assert set(item) == {"id", "task", "subset", "messages", "tools", "ground_truth", "function_names"}
        assert item["task"] == "bfcl"
        assert item["id"].startswith("bfcl-")

    live_item = next(item for item in built if item["subset"] == "live_simple")
    assert live_item["messages"] == [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "3!"},
    ]
    assert live_item["function_names"] == {"math_factorial": "math.factorial"}
    assert all(item["ground_truth"] == [] for item in built if item["subset"] == "irrelevance")

    # Missing --bfcl-dir warns and skips cleanly.
    with pytest.warns(UserWarning, match="BFCL directory"):
        skipped = run.load_bfcl_items(tmp_path / "missing_dir", per_subset=2, seed=0)
    assert skipped == []


def test_bfcl_ast_checker_cases():
    row = {
        "id": "simple_0",
        "question": [[{"role": "user", "content": "Compute area and locate."}]],
        "function": [
            {
                "name": "geo.area",
                "description": "Area.",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "base": {"type": "integer"},
                        "height": {"type": "float"},
                        "city": {"type": "string"},
                        "coords": {"type": "tuple", "items": {"type": "float"}},
                        "meta": {
                            "type": "dict",
                            "properties": {
                                "label": {"type": "string"},
                                "note": {"type": "string"},
                            },
                        },
                        "unit": {"type": "string"},
                        "strict_opt": {"type": "string"},
                    },
                    "required": ["base", "height"],
                },
            }
        ],
    }
    gt = [{
        "id": "simple_0",
        "ground_truth": [{
            "geo.area": {
                "base": [1],
                "height": [5],
                "city": ["New York, NY"],
                "coords": [[10, 20.5]],
                "meta": [{"label": ["Main_Plot"], "note": ["ok", ""]}],
                "unit": ["units", ""],
            }
        }],
    }]
    item = run.build_bfcl_subset_items("simple", [row], gt, per_subset=1, seed=0)[0]

    def resp(raw, **extra):
        return {"id": item["id"], "raw": raw, "family": "mistral3", **extra}

    def call_raw(args_dict, name="geo_area"):
        return f"[TOOL_CALLS]{name}[ARGS]{json.dumps(args_dict)}</s>"

    valid_args = {
        "base": 1,
        "height": 5,
        "city": "New York, NY",
        "coords": [10, 20.5],
        "meta": {"label": "Main_Plot", "note": "ok"},
        "unit": "units",
    }

    # 1. Correct call.
    assert run.check_bfcl_item(item, resp(call_raw(valid_args))) is True

    # 2. Wrong value.
    assert run.check_bfcl_item(item, resp(call_raw({**valid_args, "height": 6}))) is False

    # 3. Missing required parameter (`height` omitted).
    missing_req = {k: v for k, v in valid_args.items() if k != "height"}
    assert run.check_bfcl_item(item, resp(call_raw(missing_req))) is False

    # 4. Optional parameter left out when `""` is allowed (`unit` omitted, nested `note` omitted).
    omitted_opt = {k: v for k, v in valid_args.items() if k != "unit"}
    omitted_opt["meta"] = {"label": "Main_Plot"}
    assert run.check_bfcl_item(item, resp(call_raw(omitted_opt))) is True

    # Optional parameter in ground_truth WITHOUT `""` in allowed values cannot be omitted.
    item_no_empty = json.loads(json.dumps(item))
    item_no_empty["ground_truth"][0]["geo.area"]["strict_opt"] = ["must_pass"]
    assert run.check_bfcl_item(item_no_empty, resp(call_raw(valid_args))) is False

    # 5. Undeclared argument rejected.
    assert run.check_bfcl_item(item, resp(call_raw({**valid_args, "undeclared": 42}))) is False

    # Nested dict: missing non-optional key or extra key rejected.
    assert run.check_bfcl_item(item, resp(call_raw({**valid_args, "meta": {"note": "ok"}}))) is False
    assert run.check_bfcl_item(
        item, resp(call_raw({**valid_args, "meta": {"label": "Main_Plot", "extra_key": "x"}}))
    ) is False

    # 6. Int-vs-float matches numerically; bool NEVER matches a number (`True` != `1`).
    int_float_args = {**valid_args, "base": 1.0, "height": 5.0, "coords": [10.0, 20.5]}
    assert run.check_bfcl_item(item, resp(call_raw(int_float_args))) is True
    assert run.check_bfcl_item(item, resp(call_raw({**valid_args, "base": True}))) is False
    assert run.bfcl_value_matches(False, 0) is False
    assert run.bfcl_value_matches(0, False) is False

    # 7. String normalisation: lowercase and remove ` ,./-_*^`.
    norm_args = {
        **valid_args,
        "city": "new_york-ny./*^",
        "meta": {"label": "main.plot * ^ / - ,"},
    }
    assert run.check_bfcl_item(item, resp(call_raw(norm_args))) is True
    assert run.check_bfcl_item(item, resp(call_raw({**valid_args, "city": "Boston, MA"}))) is False

    # 8. Two calls in one reply -> wrong.
    two_calls = (
        f"[TOOL_CALLS]geo_area[ARGS]{json.dumps(valid_args)}"
        f"[TOOL_CALLS]geo_area[ARGS]{json.dumps(valid_args)}</s>"
    )
    assert run.check_bfcl_item(item, resp(two_calls)) is False

    # 9. Irrelevance without and with a call.
    irr_item = run.build_bfcl_subset_items("irrelevance", [row], None, per_subset=1, seed=0)[0]
    assert run.check_bfcl_item(irr_item, resp("No suitable tool is available.</s>")) is True
    assert run.check_bfcl_item(irr_item, resp(call_raw(valid_args))) is False

    # 10. Truncated replies count as wrong (both tool-call and irrelevance subsets).
    assert run.check_bfcl_item(item, resp('[TOOL_CALLS]geo_area[ARGS]{"base": 1, "height":')) is False
    truncated_call = f"[TOOL_CALLS]geo_area[ARGS]{json.dumps(valid_args)}"
    assert run.check_bfcl_item(item, resp(truncated_call, finish_reason="length")) is False
    assert run.check_bfcl_item(irr_item, resp("[THINK]Thinking without finishing", finish_reason="length")) is False
    assert run.check_bfcl_item(
        irr_item, {"id": irr_item["id"], "raw": " to=self<|message|>Still thinking", "family": "glimmer"}
    ) is False


def test_bfcl_ministral_end_to_end_and_existing_task_scores_unchanged(tmp_path, capsys):
    gsm_items = run.build_gsm8k_items(
        [
            {"question": "Q0", "answer": "#### 42"},
            {"question": "Q1", "answer": "#### 7"},
        ],
        limit=2,
    )
    mmlu_items = run.build_mmlu_pro_items(
        [
            {"question_id": 1, "category": "math", "question": "M?", "options": ["1", "2"], "answer": "B"},
            {"question_id": 2, "category": "law", "question": "L?", "options": ["x", "y"], "answer": "A"},
        ],
        per_category=1,
        seed=0,
    )
    existing_items = list(gsm_items) + list(mmlu_items)
    has_lm_eval = False
    try:
        import lm_eval.tasks.ifeval.instructions_registry  # noqa: F401
        has_lm_eval = True
    except ImportError:
        pass
    if has_lm_eval:
        existing_items = run.build_ifeval_items([
            {
                "key": 55,
                "prompt": "Say hello without commas.",
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            }
        ]) + existing_items

    factorial_fn = [{
        "name": "math.factorial",
        "description": "Compute n!.",
        "parameters": {
            "type": "dict",
            "properties": {"number": {"type": "integer", "description": "Non-negative integer."}},
            "required": ["number"],
        },
    }]
    bfcl_items = (
        run.build_bfcl_subset_items(
            "simple",
            [{"id": "simple_0", "question": [[{"role": "user", "content": "5!"}]], "function": factorial_fn}],
            [{"id": "simple_0", "ground_truth": [{"math.factorial": {"number": [5]}}]}],
            per_subset=1,
            seed=0,
        )
        + run.build_bfcl_subset_items(
            "multiple",
            [{
                "id": "multiple_0",
                "question": [[{"role": "user", "content": "6!"}]],
                "function": factorial_fn + [{
                    "name": "str.upper",
                    "description": "Uppercase.",
                    "parameters": {"type": "dict", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                }],
            }],
            [{"id": "multiple_0", "ground_truth": [{"math.factorial": {"number": [6]}}]}],
            per_subset=1,
            seed=0,
        )
        + run.build_bfcl_subset_items(
            "live_simple",
            [{"id": "live_simple_0", "question": [[{"role": "user", "content": "4!"}]], "function": factorial_fn}],
            [{"id": "live_simple_0", "ground_truth": [{"math.factorial": {"number": [4]}}]}],
            per_subset=1,
            seed=0,
        )
        + run.build_bfcl_subset_items(
            "irrelevance",
            [
                {"id": "irrelevance_0", "question": [[{"role": "user", "content": "Capital of France?"}]], "function": factorial_fn},
                {"id": "irrelevance_1", "question": [[{"role": "user", "content": "Who wrote Hamlet?"}]], "function": factorial_fn},
            ],
            per_subset=2,
            seed=0,
        )
    )

    base_seed0 = [
        {"id": "gsm8k-0", "raw": "Answer: 42</s>", "family": "mistral3"},
        {"id": "gsm8k-1", "raw": "Answer: 0</s>", "family": "mistral3"},
        {"id": "mmlu_pro-1", "raw": "Answer: B</s>", "family": "mistral3"},
        {"id": "mmlu_pro-2", "raw": "Answer: B</s>", "family": "mistral3"},
    ]
    base_seed1 = [
        {"id": "gsm8k-0", "raw": "Answer: 42</s>", "family": "mistral3"},
        {"id": "gsm8k-1", "raw": "Answer: 7</s>", "family": "mistral3"},
        {"id": "mmlu_pro-1", "raw": "Answer: B</s>", "family": "mistral3"},
        {"id": "mmlu_pro-2", "raw": "Answer: A</s>", "family": "mistral3"},
    ]
    if has_lm_eval:
        base_seed0.insert(0, {"id": "ifeval-55", "raw": "Hello friend</s>", "family": "mistral3"})
        base_seed1.insert(0, {"id": "ifeval-55", "raw": "Hello, friend</s>", "family": "mistral3"})

    # seed0: simple_0 passes via exact Ministral raw reply; multiple_0 wrong value; live_simple_0 pass;
    # irrelevance_0 no call (pass), irrelevance_1 false call (fail) -> bfcl 3/5 = 0.6, false_call_rate = 0.5.
    bfcl_seed0 = [
        {"id": "bfcl-simple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 5}</s>', "family": "mistral3"},
        {"id": "bfcl-multiple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 99}</s>', "family": "mistral3"},
        {"id": "bfcl-live_simple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 4.0}</s>', "family": "mistral3"},
        {"id": "bfcl-irrelevance_0", "raw": "Paris is the capital of France.</s>", "family": "mistral3"},
        {"id": "bfcl-irrelevance_1", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 1}</s>', "family": "mistral3"},
    ]
    # seed1: all 5 pass -> bfcl 5/5 = 1.0, false_call_rate = 0.0.
    bfcl_seed1 = [
        {"id": "bfcl-simple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 5}</s>', "family": "mistral3"},
        {"id": "bfcl-multiple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 6}</s>', "family": "mistral3"},
        {"id": "bfcl-live_simple_0", "raw": '[TOOL_CALLS]math_factorial[ARGS]{"number": 4}</s>', "family": "mistral3"},
        {"id": "bfcl-irrelevance_0", "raw": "Paris.</s>", "family": "mistral3"},
        {"id": "bfcl-irrelevance_1", "raw": "William Shakespeare.</s>", "family": "mistral3"},
    ]

    items_only_existing = tmp_path / "existing_items.jsonl"
    items_combined = tmp_path / "combined_items.jsonl"
    s0_existing = tmp_path / "s0_existing.jsonl"
    s1_existing = tmp_path / "s1_existing.jsonl"
    s0_combined = tmp_path / "s0_combined.jsonl"
    s1_combined = tmp_path / "s1_combined.jsonl"
    report_existing_path = tmp_path / "report_existing.json"
    report_combined_path = tmp_path / "report_combined.json"

    run.write_jsonl(items_only_existing, existing_items)
    run.write_jsonl(items_combined, existing_items + bfcl_items)
    run.write_jsonl(s0_existing, base_seed0)
    run.write_jsonl(s1_existing, base_seed1)
    run.write_jsonl(s0_combined, base_seed0 + bfcl_seed0)
    run.write_jsonl(s1_combined, base_seed1 + bfcl_seed1)

    run.main([
        "score",
        "--items", str(items_only_existing),
        "--responses", str(s0_existing),
        "--responses", str(s1_existing),
        "--out", str(report_existing_path),
    ])
    capsys.readouterr()
    run.main([
        "score",
        "--items", str(items_combined),
        "--responses", str(s0_combined),
        "--responses", str(s1_combined),
        "--out", str(report_combined_path),
    ])
    printed = capsys.readouterr().out

    report_existing = json.loads(report_existing_path.read_text(encoding="utf-8"))
    report_combined = json.loads(report_combined_path.read_text(encoding="utf-8"))

    # Existing tasks' scores must be identical with and without bfcl items.
    for task_name in report_existing["summary"]:
        assert report_combined["summary"][task_name] == report_existing["summary"][task_name]
        for file_idx in range(2):
            assert (
                report_combined["per_file"][file_idx]["tasks"][task_name]
                == report_existing["per_file"][file_idx]["tasks"][task_name]
            )

    bfcl_f0 = report_combined["per_file"][0]["tasks"]["bfcl"]
    bfcl_f1 = report_combined["per_file"][1]["tasks"]["bfcl"]
    assert bfcl_f0["accuracy"] == pytest.approx(0.6)
    assert bfcl_f0["by_subset"]["simple"]["accuracy"] == pytest.approx(1.0)
    assert bfcl_f0["by_subset"]["multiple"]["accuracy"] == pytest.approx(0.0)
    assert bfcl_f0["by_subset"]["live_simple"]["accuracy"] == pytest.approx(1.0)
    assert bfcl_f0["by_subset"]["irrelevance"]["accuracy"] == pytest.approx(0.5)
    assert bfcl_f0["by_subset"]["irrelevance"]["false_call_rate"] == pytest.approx(0.5)
    assert bfcl_f0["irrelevance_false_call_rate"] == pytest.approx(0.5)

    assert bfcl_f1["accuracy"] == pytest.approx(1.0)
    assert bfcl_f1["irrelevance_false_call_rate"] == pytest.approx(0.0)

    bfcl_sum = report_combined["summary"]["bfcl"]
    assert bfcl_sum["accuracy"]["mean"] == pytest.approx(0.8)
    assert bfcl_sum["accuracy"]["std"] == pytest.approx(statistics.stdev([0.6, 1.0]))
    assert bfcl_sum["accuracy"]["n"] == 5
    assert bfcl_sum["by_subset"]["simple"]["accuracy"]["mean"] == pytest.approx(1.0)
    assert bfcl_sum["by_subset"]["multiple"]["accuracy"]["mean"] == pytest.approx(0.5)
    assert bfcl_sum["by_subset"]["irrelevance"]["accuracy"]["mean"] == pytest.approx(0.75)
    assert bfcl_sum["irrelevance_false_call_rate"]["mean"] == pytest.approx(0.25)
    assert bfcl_sum["irrelevance_false_call_rate"]["std"] == pytest.approx(statistics.stdev([0.5, 0.0]))
    assert bfcl_sum["irrelevance_false_call_rate"]["n"] == 2

    assert "bfcl" in printed
    assert "subset:simple" in printed
    assert "subset:multiple" in printed
    assert "subset:live_simple" in printed
    assert "subset:irrelevance" in printed
    assert "bfcl_irrelevance" in printed
    assert "false_call_rate" in printed


def test_score_base_report_gives_paired_item_differences(tmp_path, monkeypatch, capsys):
    # IFEval checker stub: an instruction passes strictly when the reply has no comma.
    monkeypatch.setattr(run, "_load_ifeval_registry", lambda: None)
    monkeypatch.setattr(run, "check_ifeval_item",
                        lambda item, response, registry=None: ([True, "," not in response], [True, True]))
    ifeval_items = run.build_ifeval_items([
        {"key": key, "prompt": f"P{key}", "instruction_id_list": ["a:b", "c:d"], "kwargs": [{}, {}]}
        for key in (1, 2)
    ])
    gsm_items = run.build_gsm8k_items([{"question": f"Q{i}", "answer": f"#### {i}"} for i in range(4)], limit=4)
    no_tool = [{"name": "noop", "description": "Do nothing.", "parameters": {"type": "dict", "properties": {}}}]
    bfcl_items = run.build_bfcl_subset_items(
        "irrelevance",
        [{"id": f"irrelevance_{i}", "question": [[{"role": "user", "content": f"U{i}"}]], "function": no_tool}
         for i in range(2)],
        per_subset=2,
        seed=0,
    )
    items_path = tmp_path / "items.jsonl"
    run.write_jsonl(items_path, ifeval_items + gsm_items + bfcl_items)

    def reply(item_id, text):
        return {"id": item_id, "raw": f"{text}</s>", "family": "mistral3"}

    # Per item, base vs model: ifeval 0/1, 1/1; gsm8k 1/1, 1/1, 0/1, 0/0; irrelevance 1/1, 1/0.
    base = [reply("ifeval-1", "a, b"), reply("ifeval-2", "ab"),
            reply("gsm8k-0", "Answer: 0"), reply("gsm8k-1", "Answer: 1"),
            reply("gsm8k-2", "Answer: 9"), reply("gsm8k-3", "Answer: 9"),
            reply("bfcl-irrelevance_0", "No tool fits."), reply("bfcl-irrelevance_1", "No tool fits.")]
    model = [reply("ifeval-1", "ab"), reply("ifeval-2", "ab"),
             reply("gsm8k-0", "Answer: 0"), reply("gsm8k-1", "Answer: 1"),
             reply("gsm8k-2", "Answer: 2"), reply("gsm8k-3", "Answer: 9"),
             reply("bfcl-irrelevance_0", "No tool fits."), reply("bfcl-irrelevance_1", "[TOOL_CALLS]noop[ARGS]{}")]
    for name, rows in (("base", base), ("model", model)):
        run.write_jsonl(tmp_path / f"{name}.jsonl", rows)
    base_out = tmp_path / "base_report.json"
    model_out = tmp_path / "model_report.json"
    run.main(["score", "--items", str(items_path), "--responses", str(tmp_path / "base.jsonl"),
              "--out", str(base_out)])
    run.main(["score", "--items", str(items_path), "--responses", str(tmp_path / "model.jsonl"),
              "--out", str(model_out), "--base-report", str(base_out)])
    printed = capsys.readouterr().out

    report = json.loads(model_out.read_text(encoding="utf-8"))
    assert report["item_scores"]["ifeval"] == {"ids": ["ifeval-1", "ifeval-2"], "scores": [1.0, 1.0]}
    irrelevance = report["item_scores"]["bfcl:irrelevance"]
    assert dict(zip(irrelevance["ids"], irrelevance["scores"], strict=True)) == {
        "bfcl-irrelevance_0": 1.0, "bfcl-irrelevance_1": 0.0}
    comparison = report["base_comparison"]
    for group, differences in (("ifeval", [1, 0]), ("gsm8k", [0, 0, 1, 0]), ("bfcl", [0, -1]),
                               ("bfcl:irrelevance", [0, -1])):
        mean = statistics.fmean(differences)
        error = statistics.stdev(differences) / len(differences) ** 0.5
        assert comparison[group]["difference"] == pytest.approx(mean)
        assert comparison[group]["standard_error"] == pytest.approx(error)
        assert comparison[group]["ci_95"] == pytest.approx([mean - 1.96 * error, mean + 1.96 * error])
    assert comparison["gsm8k"]["base"] == pytest.approx(0.5)
    assert comparison["gsm8k"]["model"] == pytest.approx(0.75)
    assert "bfcl:irrelevance" in printed and "-0.5000" in printed

    other_items = tmp_path / "other_items.jsonl"
    run.write_jsonl(other_items, gsm_items)
    other_out = tmp_path / "other_report.json"
    run.main(["score", "--items", str(other_items), "--responses", str(tmp_path / "base.jsonl"),
              "--out", str(other_out)])
    with pytest.raises(ValueError, match="different item files"):
        run.main(["score", "--items", str(items_path), "--responses", str(tmp_path / "model.jsonl"),
                  "--out", str(model_out), "--base-report", str(other_out)])

