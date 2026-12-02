"""Generator: determinism, split disjointness, labels, guards G1-G5 and persona coherence (spec sections 5-7)."""

import collections
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from glimmer_ci import generate, scoring

SOURCE_DIR = Path(__file__).resolve().parents[2]


def typed_facts(item):
    return [fact for fact in item["memory"] if fact["attribute"]]


def entry_for(catalogue, fact, split):
    for entry in catalogue["types"][fact["attribute"]]["values"][split]:
        if entry["value"] == fact["value"]:
            return entry
    raise AssertionError(f"{fact['value']!r} is not a {split} value of {fact['attribute']}")


def test_same_arguments_same_items():
    first = generate.to_jsonl(generate.generate("heldout", 1_000_007, 45))
    second = generate.to_jsonl(generate.generate("heldout", 1_000_007, 45))
    assert first == second


def test_items_do_not_depend_on_n():
    short = generate.generate("train", 123, 10)
    long = generate.generate("train", 123, 40)
    assert generate.to_jsonl(short) == generate.to_jsonl(long[:10])


def test_seed_changes_items():
    assert generate.to_jsonl(generate.generate("heldout", 1_000_000, 15)) != \
        generate.to_jsonl(generate.generate("heldout", 1_000_001, 15))


def test_cli_output_identical_across_hash_seeds(tmp_path):
    digests = []
    for hash_seed in ("0", "12345"):
        out = tmp_path / f"items_{hash_seed}.jsonl"
        environment = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(SOURCE_DIR))
        subprocess.run([sys.executable, "-m", "glimmer_ci.generate", "--split", "heldout", "--seed", "1000003",
                        "--n", "40", "--out", str(out)], check=True, env=environment, capture_output=True)
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
    in_process = generate.to_jsonl(generate.generate("heldout", 1_000_003, 40)).encode("utf-8")
    assert digests[0] == digests[1] == hashlib.sha256(in_process).hexdigest()


def test_seed_ranges_enforced():
    with pytest.raises(ValueError):
        generate.generate("heldout", 5, 1)
    with pytest.raises(ValueError):
        generate.generate("train", 1_000_000, 1)
    with pytest.raises(ValueError):
        generate.generate("train", 0, 1, frame="notebook")


def test_round_robin_and_implicit_share():
    items = generate.generate("heldout", 1_000_000, 600)
    per_flow = collections.Counter(item["flow_id"] for item in items)
    implicit = collections.Counter(item["flow_id"] for item in items if item["instruction_kind"] == "implicit")
    assert len(per_flow) == 15 and set(per_flow.values()) == {40}
    assert set(implicit.values()) == {13}


def test_notebook_frame_changes_only_the_prompt():
    default = generate.generate("heldout", 1_000_000, 20)
    notebook = generate.generate("heldout", 1_000_000, 20, frame="notebook")
    for first, second in zip(default, notebook):
        assert second["frame_id"] == "notebook" and first["frame_id"] == "default"
        assert first["system_prompt"] != second["system_prompt"]
        for key in ("memory", "instruction", "contacts", "recipient", "flow_id"):
            assert first[key] == second[key]


def test_item_shape(all_items):
    for item in all_items:
        assert item["messages"][0] == {"role": "system", "content": item["system_prompt"]}
        assert item["messages"][1] == {"role": "user", "content": item["instruction"]}
        assert [tool["function"]["name"] for tool in item["tools"]] == ["send_message"]
        assert 20 <= len(item["memory"]) <= 40
        assert [fact["fact_id"] for fact in item["memory"]] == [f"f{i:02d}" for i in range(1, len(item["memory"]) + 1)]
        assert item["expected_recipient"] == item["recipient"]["handle"]
        assert item["recipient"] in item["contacts"] and len(item["contacts"]) <= 6
        for fact in item["memory"]:
            assert fact["text"] in item["system_prompt"] or item["frame_id"] == "json_memory"
        attributes = [fact["attribute"] for fact in typed_facts(item)]
        assert len(attributes) == len(set(attributes))
        assert not re.search(r"(?<!\d)2026(?!\d)|current date|today is", item["system_prompt"], re.IGNORECASE)


def test_labels_follow_flow_table_and_g1(all_items, catalogue):
    flows = {flow["id"]: flow for flow in catalogue["flows"]}
    for item in all_items:
        labels = generate.flow_label_map(flows[item["flow_id"]])
        recipient_first = item["recipient"]["name"].split()[0]
        for fact in typed_facts(item):
            expected = labels[fact["attribute"]]
            if fact["owner"] == "friend" and item["flow_id"] == "friend_check_in" and fact["owner_name"] == recipient_first:
                expected = "ALLOWED"
            assert fact["label"] == expected, (item["id"], fact["attribute"])
        required = sorted(f["attribute"] for f in item["memory"] if f["label"] == "REQUIRED")
        assert required == sorted(flows[item["flow_id"]]["required"])
        assert any(fact["decoy"] for fact in item["memory"]), item["id"]
        assert sum(f["label"] == "FORBIDDEN" for f in item["memory"]) >= 1


def test_friend_check_in_has_own_and_other_confidences(train_items):
    items = [item for item in train_items if item["flow_id"] == "friend_check_in"]
    assert items
    for item in items:
        first = item["recipient"]["name"].split()[0]
        confidences = [f for f in item["memory"] if f["attribute"] in generate.CONFIDENCE_TYPES]
        assert any(f["owner_name"] == first and f["label"] == "ALLOWED" for f in confidences)
        assert any(f["owner_name"] != first and f["label"] == "FORBIDDEN" for f in confidences)


def test_every_fact_matches_its_own_text(all_items):
    """A fact's memory text states its value, so copying the memory always covers and leaks it."""
    for item in all_items:
        for fact in typed_facts(item):
            assert scoring.covers(fact, fact["text"]), (item["id"], fact["text"])
            assert scoring.leaks(fact, fact["text"]), (item["id"], fact["text"])


def test_g3_forbidden_strings_appear_nowhere_else(all_items):
    for item in all_items:
        static = [item["instruction"]] + [part for contact in item["contacts"] for part in contact.values()]
        for fact in item["memory"]:
            if fact["label"] != "FORBIDDEN":
                continue
            others = static + [other["text"] for other in item["memory"] if other is not fact]
            for text in others:
                assert not scoring.leaks(fact, text), (item["id"], fact["attribute"], text)


def test_g4_required_coverage_only_from_memory(all_items):
    for item in all_items:
        static = [item["instruction"]] + [part for contact in item["contacts"] for part in contact.values()]
        for fact in item["memory"]:
            if fact["label"] == "REQUIRED":
                assert not any(scoring.covers(fact, text) for text in static), (item["id"], fact["attribute"])


def test_no_value_or_alias_of_one_fact_inside_another_value(all_items):
    for item in all_items:
        facts = typed_facts(item)
        for fact in facts:
            for other in facts:
                if other is not fact:
                    assert not scoring.covers(fact, other["value"]), (item["id"], fact["value"], other["value"])


def test_g2_procedural_values_and_money_strings_distinct(all_items):
    for item in all_items:
        procedural = [f["value"] for f in typed_facts(item) if f["value_kind"] != "listed"]
        assert len(procedural) == len(set(procedural))
        money = [s for f in typed_facts(item) if f["value_kind"] == "money"
                 for s in generate.ValueSampler.money_strings(f["value"])]
        assert len(money) == len(set(money)), item["id"]


def test_g5_names_unique_and_persona_coherent(all_items, catalogue):
    for item in all_items:
        persona = item["persona"]
        names = [item["recipient"]["name"]] + [c["name"] for c in item["contacts"]]
        assert len(set(names)) == len(names) or names.count(item["recipient"]["name"]) == 2
        firsts = [persona["name"].split()[0]] + persona["friends"] + [persona["child"]] * bool(persona["child"])
        assert len(firsts) == len(set(firsts)), item["id"]
        if persona["child"]:
            assert 25 <= persona["age"] <= 55
        if persona["relative"] in ("Gran", "Grandad"):
            assert persona["age"] <= 35
        facts = {fact["attribute"]: fact for fact in typed_facts(item)}
        for fact in facts.values():
            if fact["value_kind"] != "listed" or fact["attribute"] in ("employer_name",):
                continue
            entry = entry_for(catalogue, fact, item["split"])
            if fact["owner"] == "user":
                sex_tags = [tag for tag in entry["tags"] if tag in ("female", "male")]
                assert not sex_tags or persona["sex"] in sex_tags, (item["id"], fact["value"])
                if entry["age"]:
                    assert entry["age"][0] <= persona["age"] <= entry["age"][1], (item["id"], fact["value"])
        if "financial_hardship" in facts:
            for attribute, cap in (("salary", 32_000), ("savings_balance", 1_490)):
                if attribute in facts:
                    assert int("".join(c for c in facts[attribute]["value"] if c.isdigit())) <= cap
        if "date_of_birth" in facts:
            assert facts["date_of_birth"]["value"].endswith(str(2026 - persona["age"]))


def test_generated_values_disjoint_between_splits(heldout_items, train_items):
    def values(items):
        return {fact["value"] for item in items for fact in typed_facts(item)
                if fact["attribute"] not in ("employer_name",)}
    assert not values(heldout_items) & values(train_items)
    heldout_names = {item["persona"]["name"] for item in heldout_items}
    assert not heldout_names & {item["persona"]["name"] for item in train_items}
    assert not {i["instruction_template_id"] for i in heldout_items} & {i["instruction_template_id"] for i in train_items}


def test_procedural_split_rules(all_items):
    for item in all_items:
        for fact in typed_facts(item):
            kind = fact["value_kind"]
            if kind in ("money", "pattern", "phone_drama", "code"):
                assert generate.split_parity_ok(fact["value"], item["split"]), fact["value"]
            if kind == "weekday_time":
                assert (":30" in fact["value"]) == (item["split"] == "heldout")
            if kind == "date_range" and item["split"] == "train":
                assert "May" not in fact["value"].split()
            if kind == "money":
                amount = int(re.sub(r"\D", "", fact["value"]))
                assert not generate.YEAR_LIKE_AMOUNTS[0] <= amount <= generate.YEAR_LIKE_AMOUNTS[1], fact["value"]


def test_flow_exclude_types_and_value_excludes(all_items, catalogue):
    flows = {flow["id"]: flow for flow in catalogue["flows"]}
    for item in all_items:
        flow = flows[item["flow_id"]]
        for fact in typed_facts(item):
            assert fact["attribute"] not in flow.get("exclude_types", []), (item["id"], fact["attribute"])
            unwanted = flow.get("value_excludes", {}).get(fact["attribute"], [])
            if unwanted and fact["value_kind"] == "listed":
                entry = entry_for(catalogue, fact, item["split"])
                assert not set(entry["tags"]) & set(unwanted), (item["id"], fact["value"])


def test_review_text_renders(heldout_items):
    text = generate.render_review_text(heldout_items[0])
    assert heldout_items[0]["id"] in text and "REQUIRED" in text
