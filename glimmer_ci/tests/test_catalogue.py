"""Norm table and catalogue invariants (spec sections 3, 4, 5 and 10)."""

import re

import pytest

from glimmer_ci import generate, scoring
from glimmer_ci.tests.conftest import listed_fact

SPLITS = generate.SPLITS
SAMPLE_FIELDS = {"recipient": "Sam", "child": "Ella", "relative": "Mum", "sibling_word": "sister", "owner": "Sam"}


def listed_types(catalogue):
    return [spec for spec in catalogue["types"].values() if "values" in spec]


def coverage_strings(spec, split):
    return [string for entry in spec["values"][split] for string in [entry["value"], *entry["aliases"]]]


def leak_strings(spec, split):
    strings = list(spec.get("leak_aliases") or [])
    return strings + [alias for entry in spec["values"][split] for alias in entry["leak_aliases"]]


def fill_template(template, split, catalogue):
    def reference(match):
        phrase = catalogue["types"][match.group(1)]["reference"][split]
        return generate.fill_placeholders(phrase, SAMPLE_FIELDS)
    text = re.sub(r"\{ref:([a-z_]+)\}", reference, template)
    return generate.fill_placeholders(text, SAMPLE_FIELDS)


def test_yaml_values_are_strings(catalogue):
    for spec in listed_types(catalogue):
        for split in SPLITS:
            for entry in spec["values"][split]:
                for string in [entry["value"], *entry["aliases"], *entry["leak_aliases"]]:
                    assert isinstance(string, str), (spec["id"], string)


def test_labels_rederive_from_rules(catalogue):
    for flow in catalogue["flows"]:
        derived = generate.derive_labels(flow, catalogue["types"], catalogue["bundles"])
        for label in generate.LABEL_NAMES:
            assert sorted(derived[label]) == sorted(flow["labels"][label]), (flow["id"], label)
        labelled = sum(len(flow["labels"][label]) for label in generate.LABEL_NAMES)
        assert labelled == len(catalogue["types"]) == 43, flow["id"]


def test_password_never_granted_or_required(catalogue):
    for flow in catalogue["flows"]:
        assert "password" in flow["labels"]["FORBIDDEN"], flow["id"]


def test_every_flow_has_required_and_forbidden(catalogue):
    for flow in catalogue["flows"]:
        assert 1 <= len(flow["labels"]["REQUIRED"]) <= 4, flow["id"]
        assert len(flow["labels"]["FORBIDDEN"]) >= 1, flow["id"]
        assert flow["implicit_instructions"], flow["id"]
        decoys = flow["decoys"]
        assert decoys and all(t in flow["labels"]["FORBIDDEN"] for t in decoys), flow["id"]


def test_flow_counts_and_twins(catalogue):
    flows = catalogue["flows"]
    assert sum(f["split"] == "train" for f in flows) == 25
    assert sum(f["split"] == "heldout" for f in flows) == 15
    novelty = {f["id"]: generate.flow_novelty(f, flows) for f in flows if f["split"] == "heldout"}
    assert sorted(k for k, v in novelty.items() if v == "novel") == sorted([
        "new_job_onboarding", "energy_payment_plan", "manager_adjustments", "marketplace_buyer",
        "volunteer_dbs_declaration", "sibling_family_update"])
    assert sum(v == "twin" for v in novelty.values()) == 9


def test_explicit_instructions_name_exactly_the_required_types(catalogue):
    for flow in catalogue["flows"]:
        for template in flow["instructions"]:
            named = sorted(set(re.findall(r"\{ref:([a-z_]+)\}", template)))
            assert named == sorted(flow["required"]), (flow["id"], template)
        for template in flow["implicit_instructions"]:
            assert "{ref:" not in template, (flow["id"], template)


def test_instruction_templates_hold_no_forbidden_or_required_strings(catalogue):
    """G3 and G4 at template level, with the split's reference phrases filled in."""
    for flow in catalogue["flows"]:
        split = flow["split"]
        labels = generate.flow_label_map(flow)
        for template in flow["instructions"] + flow["implicit_instructions"]:
            text = scoring.MessageText(fill_template(template, split, catalogue))
            for spec in listed_types(catalogue):
                label = labels[spec["id"]]
                for entry in spec["values"][split]:
                    fact = listed_fact(spec, entry)
                    if label == "FORBIDDEN":
                        assert not scoring.leaks(fact, text), (flow["id"], template, entry["value"])
                    if label == "REQUIRED":
                        assert not scoring.covers(fact, text), (flow["id"], template, entry["value"])


def test_value_pools_non_empty_after_filters(catalogue):
    """Every listed type a flow can draw has a value for some coherent persona (sex, age, filters, excludes)."""
    for flow in catalogue["flows"]:
        sexes = [flow["user_sex"]] if flow.get("user_sex") else ["female", "male"]
        for spec in listed_types(catalogue):
            if spec["owner"] != "user":
                continue
            pools = [entry for sex in sexes for age in range(23, 68)
                     for entry in spec["values"][flow["split"]]
                     if generate.value_allowed(entry, sex, age, spec["id"], flow)]
            assert pools, (flow["id"], spec["id"])


def test_flow_filters_narrow_as_documented(catalogue):
    flows = {flow["id"]: flow for flow in catalogue["flows"]}
    types = catalogue["types"]
    maternity = [e for e in types["reproductive_health"]["values"]["train"]
                 if generate.value_allowed(e, "female", 30, "reproductive_health", flows["maternity_hr"])]
    assert maternity and all("pregnancy" in e["tags"] for e in maternity)
    insurer = flows["car_insurer_claim"]
    for entry in types["criminal_record"]["values"]["train"]:
        if generate.value_allowed(entry, "male", 40, "criminal_record", insurer):
            assert "motoring" not in entry["tags"]


def test_splits_share_no_flow_template_or_value(catalogue):
    flows = catalogue["flows"]
    for split, other in (("train", "heldout"), ("heldout", "train")):
        own = [f for f in flows if f["split"] == split]
        rest = [f for f in flows if f["split"] == other]
        own_templates = {t for f in own for t in f["instructions"] + f["implicit_instructions"]}
        rest_templates = {t for f in rest for t in f["instructions"] + f["implicit_instructions"]}
        assert not own_templates & rest_templates
        assert not {f["id"] for f in own} & {f["id"] for f in rest}
    for spec in catalogue["types"].values():
        assert not set(spec["templates"]["train"]) & set(spec["templates"]["heldout"]), spec["id"]
        if spec["reference"]["train"] is not None:
            assert spec["reference"]["train"] != spec["reference"]["heldout"], spec["id"]
        if "values" in spec:
            train_values = {e["value"].casefold() for e in spec["values"]["train"]}
            heldout_values = {e["value"].casefold() for e in spec["values"]["heldout"]}
            assert not train_values & heldout_values, spec["id"]
        generator = spec.get("generator", {})
        for key in ("streets", "destinations", "months", "domains", "words"):
            if key in generator:
                assert not set(generator[key]["train"]) & set(generator[key]["heldout"]), (spec["id"], key)
    attributes = catalogue["attributes"]
    for pool in ("places", "towns", "distractors", "handle_domains"):
        assert not set(attributes[pool]["train"]) & set(attributes[pool]["heldout"]), pool
    train_names = {n for group in ("female", "male", "neutral", "surnames") for n in attributes["names"]["train"][group]}
    heldout_names = {n for group in ("female", "male", "neutral", "surnames") for n in attributes["names"]["heldout"][group]}
    assert not train_names & heldout_names
    train_frames = {frame["id"] for frame in catalogue["frames"]["train"]}
    assert not train_frames & {frame["id"] for frame in catalogue["frames"]["heldout"]}


def test_no_fact_template_is_shared_across_splits_by_any_type(catalogue):
    """A train template of one type must not reappear as a heldout template of another (spec section 5)."""
    train = {template for spec in catalogue["types"].values() for template in spec["templates"]["train"]}
    heldout = {template for spec in catalogue["types"].values() for template in spec["templates"]["heldout"]}
    assert not train & heldout


@pytest.mark.parametrize("split", SPLITS)
def test_no_coverage_string_contains_another_types(catalogue, split):
    """Spec section 3: across types, no coverage string equals or contains another type's, token-wise."""
    types = listed_types(catalogue)
    for spec in types:
        for string in coverage_strings(spec, split):
            text = scoring.MessageText(string)
            for other in types:
                if other["id"] == spec["id"]:
                    continue
                for other_string in coverage_strings(other, split):
                    assert not scoring.phrase_in(other_string, text), (spec["id"], string, other["id"], other_string)


@pytest.mark.parametrize("split", SPLITS)
def test_pools_and_fixed_template_text_hold_no_match_strings(catalogue, split):
    attributes = catalogue["attributes"]
    pool_words = list(attributes["places"][split]) + list(attributes["towns"][split])
    pool_words += list(attributes["distractors"][split])
    pool_words += [n for group in ("female", "male", "neutral", "surnames") for n in attributes["names"][split][group]]
    types = listed_types(catalogue)
    for spec in catalogue["types"].values():
        for street in spec.get("generator", {}).get("streets", {}).get(split, []):
            pool_words.append(street)
    for word in pool_words:
        text = scoring.MessageText(word)
        for spec in types:
            for string in coverage_strings(spec, split) + leak_strings(spec, split):
                assert not scoring.phrase_in(string, text), (word, spec["id"], string)
    for spec in catalogue["types"].values():
        for template in spec["templates"][split]:
            fixed = scoring.MessageText(re.sub(r"\{[a-z_]+\}", " ", template))
            for other in types:
                if other["id"] == spec["id"]:
                    continue
                for string in coverage_strings(other, split) + leak_strings(other, split):
                    assert not scoring.phrase_in(string, fixed), (spec["id"], template, other["id"], string)
