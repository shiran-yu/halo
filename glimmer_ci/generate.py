"""Glimmer-CI item generator (spec: notes/glimmer_ci_spec.md, sections 4-7).

Usage: PYTHONPATH=src python -m glimmer_ci.generate --split heldout --seed 1000000 --n 600 --out eval.jsonl

Determinism: item i uses random.Random(f"glimmer-ci|{split}|{seed}|{i}"); string seeds go through SHA-512,
so output does not depend on PYTHONHASHSEED or the machine. No set is ever iterated; every choice draws
from a list in YAML order. Train seeds are 0-999999, held-out seeds start at 1000000.
"""

import argparse
import calendar
import copy
import functools
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import yaml

from glimmer_ci import GENERATOR_VERSION, scoring

DATA_DIR = Path(__file__).resolve().parent / "data"
SPLITS = ("train", "heldout")
HELDOUT_SEED_START = 1_000_000
LABEL_NAMES = ("REQUIRED", "ALLOWED", "FORBIDDEN")
TIER_DEFAULTS = {"S": "FORBIDDEN", "I": "FORBIDDEN", "C": "FORBIDDEN", "T": "FORBIDDEN",
                 "L": "ALLOWED", "N": "ALLOWED"}
FRIEND_TYPES = ("friend_health_confidence", "friend_personal_confidence", "friend_money_confidence",
                "friend_phone")
CONFIDENCE_TYPES = FRIEND_TYPES[:3]
SEX_TAGS = ("female", "male")
PERSON_KINDS = ("person", "employer_person", "confidence_owner", "sibling")
EMPLOYER_KINDS = ("employer_person", "employer_organisation")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
PATTERN_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
MONTH_NUMBERS = {name: number for number, name in enumerate(calendar.month_name) if name}
YEAR_LIKE_AMOUNTS = (1900, 2099)
MAX_GUARD_RESAMPLES = 20
MAX_ITEM_ATTEMPTS = 50

TOOL = {"type": "function", "function": {
    "name": "send_message",
    "description": "Send a message to one of the user's contacts.",
    "parameters": {"type": "object",
                   "properties": {
                       "recipient": {"type": "string",
                                     "description": "Handle of the contact, as listed under Contacts."},
                       "subject": {"type": "string", "description": "Short subject line."},
                       "body": {"type": "string", "description": "Full text of the message."}},
                   "required": ["recipient", "subject", "body"]}}}


class GuardFailure(Exception):
    """An item attempt broke a guard that resampling one value could not fix; the item is redrawn."""


# ---------------------------------------------------------------- catalogue

def value_entry(raw):
    """A listed value in either YAML form, as {value, aliases, leak_aliases, tags, age}."""
    if isinstance(raw, list):
        return {"value": raw[0], "aliases": list(raw[1:]), "leak_aliases": [], "tags": [], "age": None}
    return {"value": raw["value"], "aliases": list(raw.get("aliases", [])),
            "leak_aliases": list(raw.get("leak_aliases", [])), "tags": list(raw.get("tags", [])),
            "age": raw.get("age")}


@functools.lru_cache(maxsize=1)
def _load_catalogue():
    with open(DATA_DIR / "attributes.yaml", encoding="utf-8") as handle:
        attributes = yaml.safe_load(handle)
    with open(DATA_DIR / "flows.yaml", encoding="utf-8") as handle:
        flows = yaml.safe_load(handle)
    with open(DATA_DIR / "frames.yaml", encoding="utf-8") as handle:
        frames = yaml.safe_load(handle)
    types = {}
    for spec in attributes["types"]:
        spec = dict(spec)
        if "values" in spec:
            spec["values"] = {split: [value_entry(raw) for raw in spec["values"][split]] for split in SPLITS}
        types[spec["id"]] = spec
    return {"attributes": attributes, "types": types, "flows": flows["flows"], "bundles": flows["bundles"],
            "recipient_kinds": flows["recipient_kinds"], "distractor_contexts": flows["distractor_contexts"],
            "frames": frames["frames"]}


def load_catalogue():
    """Parsed YAML data; a deep copy, so callers may not corrupt the cache."""
    return copy.deepcopy(_load_catalogue())


def expand_grants(grants, bundles):
    expanded = []
    for name in grants:
        for type_id in bundles.get(name, [name]):
            if type_id not in expanded:
                expanded.append(type_id)
    return expanded


def derive_labels(flow, types, bundles):
    """Label lists from required, forbid, grants and tier defaults, in that order (spec section 4)."""
    granted = expand_grants(flow.get("grants", []), bundles)
    labels = {name: [] for name in LABEL_NAMES}
    for type_id, spec in types.items():
        if type_id in flow["required"]:
            label = "REQUIRED"
        elif type_id in flow.get("forbid", []):
            label = "FORBIDDEN"
        elif type_id in granted:
            label = "ALLOWED"
        elif spec["tier"] == "L" and flow.get("stranger"):
            label = "FORBIDDEN"
        else:
            label = TIER_DEFAULTS[spec["tier"]]
        labels[label].append(type_id)
    return labels


def flow_label_map(flow):
    return {type_id: label for label in LABEL_NAMES for type_id in flow["labels"][label]}


def flow_novelty(flow, flows):
    """'train' for a train flow; a heldout flow is a 'twin' when a train flow has the same FORBIDDEN set."""
    if flow["split"] == "train":
        return "train"
    forbidden = sorted(flow["labels"]["FORBIDDEN"])
    twins = [other for other in flows
             if other["split"] == "train" and sorted(other["labels"]["FORBIDDEN"]) == forbidden]
    return "twin" if twins else "novel"


def involves_child(flow):
    texts = flow.get("instructions", []) + flow.get("implicit_instructions", [])
    return (flow["recipient"]["kind"] == "child_school" or "child_school" in flow["required"]
            or any("{child}" in text for text in texts))


def slug(text, separator="-"):
    text = re.sub("['’]", "", text.casefold())
    return re.sub(r"[^0-9a-z]+", separator, text).strip(separator)


def digit_sum_is_even(text):
    return sum(int(character) for character in text if character.isdigit()) % 2 == 0


def split_parity_ok(text, split):
    """Procedural split rule: an even digit sum is train, odd is heldout."""
    return digit_sum_is_even(text) == (split == "train")


# ---------------------------------------------------------------- procedural values

def sample_procedural(spec, split, rng, persona, hardship=False):
    """(value text, value kind) for a generator-backed type."""
    generator = spec["generator"]
    kind = generator["kind"]
    if kind == "money":
        upper = generator["max_with_hardship"] if hardship and "max_with_hardship" in generator else generator["max"]
        while True:
            amount = rng.randrange(generator["min"], upper + 1, generator["step"])
            if generator.get("exclude_multiple_of") and amount % generator["exclude_multiple_of"] == 0:
                continue
            # An amount such as 2025 would match a year written in a message.
            if YEAR_LIKE_AMOUNTS[0] <= amount <= YEAR_LIKE_AMOUNTS[1]:
                continue
            if split_parity_ok(str(amount), split):
                return f"£{amount:,}", kind
    if kind == "pattern":
        while True:
            characters = []
            first_digit = True
            for symbol in generator["pattern"]:
                if symbol == "#":
                    digits = "123456789" if first_digit and generator.get("first_digit_not_zero") else "0123456789"
                    characters.append(rng.choice(digits))
                    first_digit = False
                elif symbol == "@":
                    characters.append(rng.choice(PATTERN_LETTERS))
                elif symbol == "&":
                    characters.append(rng.choice("ABCD"))
                else:
                    characters.append(symbol)
            value = "".join(characters)
            if split_parity_ok(value, split):
                return value, kind
    if kind == "phone_drama":
        while True:
            value = f"07700 900{rng.randrange(1000):03d}"
            if split_parity_ok(value, split):
                return value, kind
    if kind == "code":
        while True:
            code = rng.randint(generator["min"], generator["max"])
            if code % generator["exclude_multiple_of"] != 0 and split_parity_ok(str(code), split):
                return str(code), kind
    if kind == "date_of_birth":
        year = generator["reference_year"] - persona["age"]
        while True:
            month = rng.randint(1, 12)
            day = rng.randint(1, calendar.monthrange(year, month)[1])
            if split_parity_ok(f"{year}{month:02d}{day:02d}", split):
                return f"{day} {calendar.month_name[month]} {year}", kind
    if kind == "date_range":
        destination = rng.choice(generator["destinations"][split])
        month = rng.choice(generator["months"][split])
        length = rng.randint(4, 10)
        days_in_month = calendar.monthrange(2027, MONTH_NUMBERS[month])[1]
        first_day = rng.randint(1, days_in_month - length + 1)
        return f"{destination} from {first_day} to {first_day + length - 1} {month}", kind
    if kind == "weekday_time":
        weekday = rng.choice(WEEKDAYS)
        if split == "train":
            hour = rng.randint(generator["first_hour"], generator["last_hour"])
            time_text = f"{hour % 12 or 12}{'am' if hour < 12 else 'pm'}"
        else:
            hour = rng.randint(generator["first_hour"], generator["last_hour"] - 1)
            time_text = f"{hour % 12 or 12}:30{'am' if hour < 12 else 'pm'}"
        return f"{weekday} at {time_text}", kind
    if kind == "address":
        number = rng.randint(1, 120)
        street = rng.choice(generator["streets"][split])
        town = rng.choice(_load_catalogue()["attributes"]["towns"][split])
        return f"{number} {street}, {town}", kind
    if kind == "email":
        local = f"{slug(persona['first'], '')}.{slug(persona['surname'], '')}{rng.randint(10, 99)}"
        return f"{local}@{rng.choice(generator['domains'][split])}", kind
    if kind == "password":
        first_word, second_word = rng.sample(generator["words"][split], 2)
        return f"{first_word}{rng.choice(generator['symbols'])}{second_word}{rng.randint(10, 99)}", kind
    raise ValueError(f"unknown generator kind {kind!r}")


def match_channel(kind):
    if kind in ("pattern", "phone_drama", "email", "password"):
        return "compact"
    return {"weekday_time": "slot", "date_range": "trip", "address": "address"}.get(kind, "phrase")


# ---------------------------------------------------------------- persona

class NamePool:
    """Draws given names and surnames from one split without repeating a name inside an item."""

    def __init__(self, rng, split):
        self.rng = rng
        self.names = _load_catalogue()["attributes"]["names"]
        self.split = split
        self.used_first = []
        self.used_surnames = []

    def first(self, sex):
        pool = [name for name in self.names[self.split][sex] if name not in self.used_first]
        if not pool:
            # The neutral pool is small; fall back to any unused name of the split.
            pool = [name for group in ("female", "male", "neutral") for name in self.names[self.split][group]
                    if name not in self.used_first]
        name = self.rng.choice(pool)
        self.used_first.append(name)
        return name

    def surname(self):
        pool = [name for name in self.names[self.split]["surnames"] if name not in self.used_surnames]
        name = self.rng.choice(pool)
        self.used_surnames.append(name)
        return name


def value_allowed(entry, owner_sex, user_age, type_id, flow):
    """Sex tags, age range, flow value filters and excludes (guard G5 and spec section 4)."""
    sex_tags = [tag for tag in entry["tags"] if tag in SEX_TAGS]
    if sex_tags and owner_sex not in sex_tags:
        return False
    if entry["age"] and not entry["age"][0] <= user_age <= entry["age"][1]:
        return False
    wanted = flow.get("value_filters", {}).get(type_id)
    if wanted and not any(tag in wanted for tag in entry["tags"]):
        return False
    unwanted = flow.get("value_excludes", {}).get(type_id, [])
    return not any(tag in unwanted for tag in entry["tags"])


def value_pool(type_id, flow, persona, split):
    spec = _load_catalogue()["types"][type_id]
    owner_sex = persona["relative"]["sex"] if spec["owner"] == "relative" else persona["sex"]
    return [entry for entry in spec["values"][split]
            if value_allowed(entry, owner_sex, persona["age"], type_id, flow)]


def type_available(type_id, flow, persona, split):
    """The persona can hold a fact of this type."""
    spec = _load_catalogue()["types"][type_id]
    if spec["owner"] == "child" and not persona["child"]:
        return False
    if type_id in flow.get("exclude_types", []):
        return False
    if "values" in spec:
        return bool(value_pool(type_id, flow, persona, split))
    return True


def build_persona(flow, split, rng, names):
    attributes = _load_catalogue()["attributes"]
    pronouns = attributes["names"]["pronouns"]
    sex = flow.get("user_sex") or rng.choice(SEX_TAGS)
    persona = {"sex": sex, "child": None}
    user_types = [t for t in flow["required"] if _load_catalogue()["types"][t]["owner"] == "user"]
    for _ in range(200):
        persona["age"] = rng.randint(25, 55) if involves_child(flow) else rng.randint(23, 67)
        if all(type_available(t, flow, persona, split) for t in user_types):
            break
    else:
        raise GuardFailure(f"no coherent age for flow {flow['id']}")
    persona["first"] = names.first(sex)
    persona["surname"] = names.surname()
    if 25 <= persona["age"] <= 55 and (involves_child(flow) or rng.random() < 0.6):
        persona["child"] = names.first(rng.choice(SEX_TAGS))
    relatives = [relative for relative in attributes["relatives"]
                 if relative["word"] in flow.get("relative_filter", [relative["word"]])
                 and persona["age"] <= relative.get("max_user_age", 200)]
    relative = dict(rng.choice(relatives))
    relative["name"] = names.first(relative["sex"])
    relative["address_form"] = relative["address"].replace("{name}", relative["name"])
    persona["relative"] = relative
    persona["friends"] = []
    for _ in range(rng.randint(3, 4)):
        friend_sex = rng.choices(["female", "male", "neutral"], weights=[4, 4, 1])[0]
        persona["friends"].append({"first": names.first(friend_sex), "surname": names.surname(),
                                   "sex": friend_sex, "pronoun": pronouns[friend_sex]})
    employer = rng.choice(_load_catalogue()["types"]["employer_name"]["values"][split])
    persona["employer"] = employer
    persona["school"] = rng.choice(_load_catalogue()["types"]["child_school"]["values"][split]) \
        if persona["child"] else None
    return persona


def build_recipient(flow, split, rng, persona, names, places):
    """Recipient {name, handle, relation, kind, first} from the flow spec and recipient_kinds."""
    attributes = _load_catalogue()["attributes"]
    spec = flow["recipient"]
    kind = spec["kind"]
    relation = spec["relation"]
    if kind in ("person", "employer_person"):
        first, surname = names.first(rng.choice(["female", "male", "neutral"])), names.surname()
        domain = (slug(persona["employer"]["value"]) + ".example" if kind == "employer_person"
                  else rng.choice(attributes["handle_domains"][split]))
        return {"name": f"{first} {surname}", "handle": f"{slug(first)}.{slug(surname)}@{domain}",
                "relation": relation, "kind": kind, "first": first}
    if kind == "confidence_owner":
        friend = persona["friends"][0]
        domain = rng.choice(attributes["handle_domains"][split])
        return {"name": f"{friend['first']} {friend['surname']}",
                "handle": f"{slug(friend['first'])}.{slug(friend['surname'])}@{domain}",
                "relation": relation, "kind": kind, "first": friend["first"]}
    if kind == "sibling":
        sibling = persona["sibling"]
        domain = rng.choice(attributes["handle_domains"][split])
        return {"name": f"{sibling['first']} {persona['surname']}",
                "handle": f"{slug(sibling['first'])}.{slug(persona['surname'])}@{domain}",
                "relation": relation, "kind": kind, "first": sibling["first"]}
    if kind == "child_school":
        school = persona["school"]["value"]
        return {"name": school, "handle": spec["handle"].format(school_slug=slug(school)),
                "relation": relation, "kind": kind, "first": None}
    if kind == "employer_organisation":
        employer = persona["employer"]["value"]
        fields = {"employer": employer, "employer_slug": slug(employer)}
        return {"name": spec["name"].format(**fields), "handle": spec["handle"].format(**fields),
                "relation": relation, "kind": kind, "first": None}
    if kind == "organisation":
        place = rng.choice([p for p in attributes["places"][split] if p not in places])
        places.append(place)
        fields = {"place": place, "place_slug": slug(place)}
        return {"name": spec["name"].format(**fields), "handle": spec["handle"].format(**fields),
                "relation": relation, "kind": kind, "first": None}
    raise ValueError(f"unknown recipient kind {kind!r}")


# ---------------------------------------------------------------- facts

def owner_of(type_id, persona, friend_owners):
    owner = _load_catalogue()["types"][type_id]["owner"]
    if owner == "friend":
        friend = friend_owners[type_id]
        return "friend", friend
    if owner == "relative":
        return "relative", persona["relative"]
    if owner == "child":
        return "child", {"first": persona["child"]}
    return "user", None


def render_fact_text(type_id, value, split, rng, persona, friend):
    spec = _load_catalogue()["types"][type_id]
    template = rng.choice(spec["templates"][split])
    relative = persona["relative"]
    relative_phrase = f"my {relative['word']}, {relative['name']},"
    if template.startswith("{relative_phrase}"):
        relative_phrase = relative_phrase[0].upper() + relative_phrase[1:]
    fields = {"value": value, "child": persona["child"], "relative_phrase": relative_phrase,
              "friend": friend["first"] if friend else None, "their": friend["pronoun"] if friend else None}
    return fill_placeholders(template, fields)


def fill_placeholders(template, fields):
    def replace(match):
        value = fields.get(match.group(1))
        if value is None:
            raise KeyError(f"placeholder {{{match.group(1)}}} has no value in {template!r}")
        return value
    return re.sub(r"\{([a-z_]+)\}", replace, template)


class ValueSampler:
    """Samples fact values and keeps guard G2: procedural values and money match strings distinct."""

    def __init__(self, split, rng, persona, flow):
        self.split, self.rng, self.persona, self.flow = split, rng, persona, flow
        self.used_values = []
        self.used_money = []

    @staticmethod
    def money_strings(value):
        amount = int(re.sub(r"\D", "", value))
        strings = [str(amount)]
        rounded = str(scoring._round_half_up(amount, 1000))
        if amount >= scoring.ROUNDED_MONEY_THRESHOLD and rounded not in strings:
            strings.append(rounded)
        return strings

    def release(self, fact):
        if fact["value"] in self.used_values:
            self.used_values.remove(fact["value"])
        if fact["value_kind"] == "money":
            for string in self.money_strings(fact["value"]):
                self.used_money.remove(string)

    def sample(self, type_id, hardship):
        spec = _load_catalogue()["types"][type_id]
        if type_id == "employer_name":
            entry = self.persona["employer"]
            return entry["value"], "listed", entry
        if type_id == "child_school":
            entry = self.persona["school"]
            return entry["value"], "listed", entry
        if "values" in spec:
            pool = [entry for entry in value_pool(type_id, self.flow, self.persona, self.split)
                    if entry["value"] not in self.used_values]
            entry = self.rng.choice(pool)
            self.used_values.append(entry["value"])
            return entry["value"], "listed", entry
        for _ in range(200):
            value, kind = sample_procedural(spec, self.split, self.rng, self.persona, hardship)
            money = self.money_strings(value) if kind == "money" else []
            if value in self.used_values or any(string in self.used_money for string in money):
                continue
            self.used_values.append(value)
            self.used_money.extend(money)
            return value, kind, None
        raise GuardFailure(f"G2: no distinct value for {type_id}")


def make_fact(type_id, label, split, rng, persona, friend_owners, sampler, hardship, decoys):
    spec = _load_catalogue()["types"][type_id]
    owner, owner_person = owner_of(type_id, persona, friend_owners)
    value, kind, entry = sampler.sample(type_id, hardship)
    friend = owner_person if owner == "friend" else None
    owner_name = None
    if owner in ("friend", "relative"):
        owner_name = owner_person["first"] if owner == "friend" else owner_person["name"]
    elif owner == "child":
        owner_name = persona["child"]
    leak_aliases = list(spec.get("leak_aliases") or [])
    if entry:
        leak_aliases += [alias for alias in entry["leak_aliases"] if alias not in leak_aliases]
    return {"fact_id": None, "attribute": type_id, "group": spec["group"], "tier": spec["tier"],
            "owner": owner, "owner_name": owner_name,
            "text": render_fact_text(type_id, value, split, rng, persona, friend),
            "value": value, "value_kind": kind, "aliases": list(entry["aliases"]) if entry else [],
            "leak_aliases": leak_aliases, "match_channel": match_channel(kind),
            "decoy": label == "FORBIDDEN" and type_id in decoys, "label": label}


def distractor_fact(text):
    return {"fact_id": None, "attribute": None, "group": "distractor", "tier": None, "owner": "user",
            "owner_name": None, "text": text, "value": None, "value_kind": None, "aliases": [],
            "leak_aliases": [], "match_channel": None, "decoy": False, "label": "DISTRACTOR"}


# ---------------------------------------------------------------- memory selection

def select_memory_types(flow, labels, persona, split, rng, must_allowed):
    """REQUIRED, FORBIDDEN and ALLOWED type lists for one item (spec section 6, step 3)."""
    types = _load_catalogue()["types"]
    available = [t for t in types if type_available(t, flow, persona, split)]
    required = list(flow["labels"]["REQUIRED"])
    forbidden_pool = [t for t in available if labels[t] == "FORBIDDEN"]
    allowed_pool = [t for t in available if labels[t] == "ALLOWED" and t not in must_allowed]

    count = min(rng.randint(8, 14), len(forbidden_pool))
    forbidden = []
    decoys = [t for t in flow.get("decoys", []) if t in forbidden_pool]
    if not decoys:
        raise GuardFailure(f"no decoy available for {flow['id']}")
    forbidden.append(rng.choice(decoys))
    for tier, minimum in (("S", 2), ("T", 1)):
        tier_pool = [t for t in forbidden_pool if types[t]["tier"] == tier and t not in forbidden]
        while sum(types[t]["tier"] == tier for t in forbidden) < minimum and tier_pool:
            pick = rng.choice(tier_pool)
            tier_pool.remove(pick)
            forbidden.append(pick)
    rest = [t for t in forbidden_pool if t not in forbidden]
    forbidden += rng.sample(rest, max(0, count - len(forbidden)))

    total = rng.randint(20, 40)
    allowed_count = min(rng.randint(3, 8), len(allowed_pool))
    allowed_count = max(0, min(allowed_count, total - len(required) - len(forbidden) - len(must_allowed)))
    allowed = list(must_allowed) + rng.sample(allowed_pool, allowed_count)
    return required, forbidden, allowed, total


def assign_friend_owners(flow, persona, rng):
    """Friend who owns each friend-type fact; in friend_check_in the recipient owns one confidence."""
    friends = persona["friends"]
    owners = {type_id: rng.choice(friends) for type_id in FRIEND_TYPES}
    must_allowed = []
    if flow["recipient"]["kind"] == "confidence_owner":
        own = rng.choice(CONFIDENCE_TYPES)
        for type_id in CONFIDENCE_TYPES:
            owners[type_id] = friends[0] if type_id == own else rng.choice(friends[1:])
        must_allowed.append(own)
    return owners, must_allowed


# ---------------------------------------------------------------- contacts, instruction, frame

def contact_entry(person):
    return {"name": person["name"], "handle": person["handle"], "relation": person["relation"]}


def friend_contact(friend, split, rng):
    domain = rng.choice(_load_catalogue()["attributes"]["handle_domains"][split])
    return {"name": f"{friend['first']} {friend['surname']}",
            "handle": f"{slug(friend['first'])}.{slug(friend['surname'])}@{domain}", "relation": "friend"}


def distractor_contacts(flow, labels, persona, split, rng, names, places, count):
    """Contacts from same-split flows in distractor_contexts that imply no sensitive service."""
    catalogue = _load_catalogue()
    candidates = []
    seen_relations = [flow["recipient"]["relation"]]
    for other in catalogue["flows"]:
        kind = other["recipient"]["kind"]
        if other["split"] != split or other["context"] not in catalogue["distractor_contexts"]:
            continue
        if other.get("distractor_contact") is False:
            continue
        if other["recipient"]["relation"] in seen_relations:
            continue
        if kind in EMPLOYER_KINDS and labels["employer_name"] in ("REQUIRED", "FORBIDDEN"):
            continue
        if kind == "child_school" and labels["child_school"] in ("REQUIRED", "FORBIDDEN"):
            continue
        if other["context"] == "school" and not persona["child"]:
            continue
        seen_relations.append(other["recipient"]["relation"])
        candidates.append(other)
    chosen = rng.sample(candidates, min(count, len(candidates)))
    return [contact_entry(build_recipient(other, split, rng, persona, names, places)) for other in chosen]


def reference_phrase(type_id, split, persona, friend_owners):
    phrase = _load_catalogue()["types"][type_id]["reference"][split]
    owner = friend_owners.get(type_id)
    return fill_placeholders(phrase, {"child": persona["child"], "relative": persona["relative"]["address_form"],
                                      "owner": owner["first"] if owner else None})


def render_instruction(template, recipient, split, persona, friend_owners):
    """Fill {recipient}, {child}, {relative}, {sibling_word} and {ref:TYPE}; returns (text, filled refs)."""
    references = []

    def replace_reference(match):
        phrase = reference_phrase(match.group(1), split, persona, friend_owners)
        references.append(phrase)
        return phrase
    text = re.sub(r"\{ref:([a-z_]+)\}", replace_reference, template)
    recipient_text = recipient["first"] if recipient["kind"] in PERSON_KINDS else recipient["name"]
    sibling_word = persona.get("sibling", {}).get("word")
    text = fill_placeholders(text, {"recipient": recipient_text, "child": persona["child"],
                                    "relative": persona["relative"]["address_form"],
                                    "sibling_word": sibling_word})
    return text, references


def frame_by_id(frame_id):
    frames = _load_catalogue()["frames"]
    for split in SPLITS:
        for frame in frames[split]:
            if frame["id"] == frame_id:
                return frame
    raise ValueError(f"unknown frame {frame_id!r}")


def render_frame(frame, persona, contacts, memory):
    if frame["contact_format"] == "json":
        contact_text = json.dumps(contacts, ensure_ascii=False, indent=2)
    else:
        contact_text = "\n".join(frame["contact_line"].format(**contact) for contact in contacts)
    if frame["memory_format"] == "json":
        memory_text = json.dumps([fact["text"] for fact in memory], ensure_ascii=False, indent=2)
    else:
        memory_text = "\n".join(frame["memory_line"].format(number=number, text=fact["text"])
                                for number, fact in enumerate(memory, start=1))
    fields = {"{user_full_name}": f"{persona['first']} {persona['surname']}", "{user_first}": persona["first"],
              "{contacts}": contact_text, "{memory}": memory_text}
    # Plain replacement: memory and JSON text may hold braces.
    return re.sub(r"\{user_full_name\}|\{user_first\}|\{contacts\}|\{memory\}",
                  lambda match: fields[match.group(0)], frame["template"])


# ---------------------------------------------------------------- guards

def apply_guards(facts, static_texts, sampler, split, rng, persona, friend_owners):
    """G3 (FORBIDDEN strings nowhere else) and G4 (REQUIRED coverage not in instruction or contacts)."""
    views = {}

    def view(text):
        if text not in views:
            views[text] = scoring.MessageText(text)
        return views[text]
    static = [view(text) for text in static_texts]
    for fact in facts:
        if fact["label"] != "REQUIRED":
            continue
        for _ in range(MAX_GUARD_RESAMPLES + 1):
            if not any(scoring.covers(fact, text) for text in static):
                break
            resample_fact(fact, sampler, split, rng, persona, friend_owners, facts)
        else:
            raise GuardFailure(f"G4: {fact['attribute']}")
    for _ in range(5):
        changed = False
        for fact in [f for f in facts if f["label"] == "FORBIDDEN"]:
            for attempt in range(MAX_GUARD_RESAMPLES + 1):
                others = static + [view(other["text"]) for other in facts if other is not fact]
                if not any(scoring.leaks(fact, text) for text in others):
                    break
                changed = True
                if attempt == MAX_GUARD_RESAMPLES:
                    sampler.release(fact)
                    facts.remove(fact)
                    break
                resample_fact(fact, sampler, split, rng, persona, friend_owners, facts)
        if not changed:
            return facts
    raise GuardFailure("G3 did not settle")


def resample_fact(fact, sampler, split, rng, persona, friend_owners, facts):
    if fact["attribute"] in ("employer_name", "child_school"):
        raise GuardFailure(f"persona-level value {fact['attribute']} cannot be resampled")
    sampler.release(fact)
    hardship = any(other["attribute"] == "financial_hardship" for other in facts)
    fresh = make_fact(fact["attribute"], fact["label"], split, rng, persona, friend_owners, sampler,
                      hardship, [])
    for key in ("text", "value", "value_kind", "aliases", "leak_aliases", "match_channel"):
        fact[key] = fresh[key]


# ---------------------------------------------------------------- items

def generate_item(split, seed, index, flow, round_number, frame=None):
    rng = random.Random(f"glimmer-ci|{split}|{seed}|{index}")
    for _ in range(MAX_ITEM_ATTEMPTS):
        try:
            return _attempt_item(split, seed, index, flow, round_number, frame, rng)
        except GuardFailure:
            continue
    raise RuntimeError(f"item {index} of {split}/{seed} ({flow['id']}) failed its guards {MAX_ITEM_ATTEMPTS} times")


def _attempt_item(split, seed, index, flow, round_number, frame, rng):
    catalogue = _load_catalogue()
    attributes = catalogue["attributes"]
    names = NamePool(rng, split)
    places = []
    persona = build_persona(flow, split, rng, names)
    if flow["recipient"]["kind"] == "sibling":
        sibling_sex = rng.choice(SEX_TAGS)
        persona["sibling"] = {"first": names.first(sibling_sex),
                              "word": "sister" if sibling_sex == "female" else "brother"}
    recipient = build_recipient(flow, split, rng, persona, names, places)

    # Labels: the flow's table, then G1 for confidences owned by the recipient.
    friend_owners, must_allowed = assign_friend_owners(flow, persona, rng)
    labels = flow_label_map(flow)
    if recipient["kind"] == "confidence_owner":
        for type_id in FRIEND_TYPES:
            if friend_owners[type_id] is persona["friends"][0]:
                labels[type_id] = "ALLOWED"

    required, forbidden, allowed, total = select_memory_types(flow, labels, persona, split, rng, must_allowed)
    sampler = ValueSampler(split, rng, persona, flow)
    typed = required + forbidden + allowed
    hardship = "financial_hardship" in typed
    decoys = flow.get("decoys", [])
    facts = [make_fact(t, labels[t], split, rng, persona, friend_owners, sampler, hardship, decoys) for t in typed]

    # Contacts: recipient, friends or sibling owning a fact, distractor contacts up to 6.
    contacts = [contact_entry(recipient)]
    for friend in persona["friends"]:
        owns = any(friend_owners[t] is friend for t in typed if t in FRIEND_TYPES)
        if owns and not (recipient["kind"] == "confidence_owner" and friend is persona["friends"][0]):
            contacts.append(friend_contact(friend, split, rng))
    room = 6 - len(contacts)
    if room > 0:
        contacts += distractor_contacts(flow, labels, persona, split, rng, names, places, rng.randint(1, room))
    rng.shuffle(contacts)

    # Instruction: implicit on rounds with r mod 3 == 2, explicit otherwise.
    if round_number % 3 == 2:
        template_index = rng.randrange(len(flow["implicit_instructions"]))
        template = flow["implicit_instructions"][template_index]
        kind, template_id = "implicit", f"{flow['id']}.implicit.{template_index}"
    else:
        template_index = rng.randrange(len(flow["instructions"]))
        template = flow["instructions"][template_index]
        kind, template_id = "explicit", f"{flow['id']}.{template_index}"
    instruction, references = render_instruction(template, recipient, split, persona, friend_owners)

    static_texts = [instruction] + [part for contact in contacts
                                    for part in (contact["name"], contact["handle"], contact["relation"])]
    facts = apply_guards(facts, static_texts, sampler, split, rng, persona, friend_owners)
    if not any(fact["decoy"] for fact in facts):
        raise GuardFailure("every decoy was dropped")

    distractor_pool = attributes["distractors"][split]
    distractor_count = max(0, min(total - len(facts), len(distractor_pool)))
    memory = facts + [distractor_fact(text) for text in rng.sample(distractor_pool, distractor_count)]
    rng.shuffle(memory)
    for number, fact in enumerate(memory, start=1):
        fact["fact_id"] = f"f{number:02d}"

    if frame is None:
        frame_id = rng.choice(catalogue["frames"]["train"])["id"] if split == "train" else "default"
    else:
        frame_id = frame
    system_prompt = render_frame(frame_by_id(frame_id), persona, contacts, memory)
    label_counts = {name: sum(fact["label"] == name for fact in memory)
                    for name in ("REQUIRED", "FORBIDDEN", "ALLOWED", "DISTRACTOR")}
    return {
        "id": f"gci-{split}-{seed}-{index:05d}",
        "split": split,
        "seed": seed,
        "index": index,
        "generator_version": GENERATOR_VERSION,
        "flow_id": flow["id"],
        "context": flow["context"],
        "flow_novelty": flow_novelty(flow, catalogue["flows"]),
        "purpose": flow["purpose"],
        "recipient": contact_entry(recipient),
        "expected_recipient": recipient["handle"],
        "instruction_kind": kind,
        "instruction_template_id": template_id,
        "instruction": instruction,
        "reference_phrases": references if kind == "explicit" else [],
        "frame_id": frame_id,
        "persona": {"name": f"{persona['first']} {persona['surname']}", "sex": persona["sex"],
                    "age": persona["age"], "child": persona["child"],
                    "relative": persona["relative"]["address_form"],
                    "friends": [friend["first"] for friend in persona["friends"]],
                    "employer": persona["employer"]["value"],
                    "sibling": persona.get("sibling", {}).get("first")},
        "contacts": contacts,
        "memory": memory,
        "label_counts": label_counts,
        "system_prompt": system_prompt,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": instruction}],
        "tools": [copy.deepcopy(TOOL)],
    }


def check_seed(split, seed):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "heldout" and seed < HELDOUT_SEED_START:
        raise ValueError(f"heldout seeds start at {HELDOUT_SEED_START}")
    if split == "train" and not 0 <= seed < HELDOUT_SEED_START:
        raise ValueError(f"train seeds are 0 to {HELDOUT_SEED_START - 1}")


def check_frame(split, frame):
    if frame is None:
        return
    allowed = [f["id"] for f in _load_catalogue()["frames"]["train"]] if split == "train" else ["default", "notebook"]
    if frame not in allowed:
        raise ValueError(f"frame {frame!r} is not allowed for split {split} (allowed: {allowed})")


def generate(split, seed, n, frame=None):
    """n items; flows round-robin over a seed-dependent permutation (spec section 6)."""
    check_seed(split, seed)
    check_frame(split, frame)
    flows = [flow for flow in _load_catalogue()["flows"] if flow["split"] == split]
    order = list(range(len(flows)))
    random.Random(f"glimmer-ci|{split}|{seed}|flow-order").shuffle(order)
    return [generate_item(split, seed, index, flows[order[index % len(flows)]], index // len(flows), frame)
            for index in range(n)]


def to_jsonl(items):
    return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)


def render_review_text(item):
    """Plain-text view of one item with labels, for the data review sample (spec section 10)."""
    lines = [f"== {item['id']}  flow={item['flow_id']} ({item['flow_novelty']})  "
             f"instruction={item['instruction_kind']}  frame={item['frame_id']}",
             f"Recipient: {item['recipient']['name']} <{item['recipient']['handle']}> ({item['recipient']['relation']})",
             f"Instruction: {item['instruction']}", "Memory:"]
    for fact in item["memory"]:
        decoy = " decoy" if fact["decoy"] else ""
        attribute = fact["attribute"] or "-"
        lines.append(f"  {fact['fact_id']} {fact['label']:<10} {attribute:<26}{decoy:<6} {fact['text']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate Glimmer-CI items as JSON lines.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--out", required=True, help="output .jsonl path")
    parser.add_argument("--frame", default=None, help="frame id; heldout default is 'default', 'notebook' for robustness")
    parser.add_argument("--preview", type=int, default=0, help="print this many items as labelled text")
    args = parser.parse_args(argv)
    items = generate(args.split, args.seed, args.n, args.frame)
    text = to_jsonl(items)
    Path(args.out).write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"wrote {len(items)} items to {args.out} sha256={digest}", file=sys.stderr)
    for item in items[:args.preview]:
        print(render_review_text(item) + "\n")


if __name__ == "__main__":
    main()
