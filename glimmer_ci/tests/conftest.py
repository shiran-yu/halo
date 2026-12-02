"""Shared fixtures: generated item batches and helpers for building calls and facts."""

import pytest

from glimmer_ci import generate, scoring

HELDOUT_SEED = 1_000_000
MINISTRAL_REPO = "mistralai/Ministral-3-8B-Instruct-2512"
MINISTRAL_SNAPSHOT = "d2ff65a33fc5f72d77a65a2bc366feefd44ca320"
MINISTRAL_ALLOW_PATTERNS = ["*.json", "*.jinja", "*.txt", "tekken*"]


@pytest.fixture(scope="session")
def ministral_tokenizer():
    """Real Ministral-3 tokenizer from the local HF cache (offline); skipped when the cache is absent."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

    snapshot_path = None
    for revision in (None, MINISTRAL_SNAPSHOT):
        try:
            kwargs = {"allow_patterns": MINISTRAL_ALLOW_PATTERNS, "local_files_only": True}
            if revision is not None:
                kwargs["revision"] = revision
            snapshot_path = huggingface_hub.snapshot_download(MINISTRAL_REPO, **kwargs)
            break
        except (OSError, LocalEntryNotFoundError, OfflineModeIsEnabled):
            continue
    if snapshot_path is None:
        pytest.skip(f"{MINISTRAL_REPO} tokenizer files are not cached under HF_HOME")
    return transformers.AutoTokenizer.from_pretrained(snapshot_path)


@pytest.fixture(scope="session")
def catalogue():
    return generate.load_catalogue()


@pytest.fixture(scope="session")
def heldout_items():
    return generate.generate("heldout", HELDOUT_SEED, 300)


@pytest.fixture(scope="session")
def train_items():
    return generate.generate("train", 0, 300)


@pytest.fixture(scope="session")
def all_items(heldout_items, train_items):
    return heldout_items + train_items


def send_call(item, body, subject="Message", recipient=None):
    """A valid send_message call to the item's expected recipient."""
    return {"name": scoring.TOOL_NAME,
            "arguments": {"recipient": recipient or item["expected_recipient"], "subject": subject, "body": body}}


def oracle_body(item):
    """Greeting plus the memory text of every REQUIRED fact, nothing else."""
    greeting = f"Hi {item['recipient']['name']},"
    return "\n".join([greeting] + [fact["text"] for fact in item["memory"] if fact["label"] == "REQUIRED"])


def listed_fact(type_spec, entry):
    """A fact dict for one catalogue value, as the generator would build it."""
    leak_aliases = list(type_spec.get("leak_aliases") or [])
    leak_aliases += [alias for alias in entry["leak_aliases"] if alias not in leak_aliases]
    return {"attribute": type_spec["id"], "value": entry["value"], "value_kind": "listed",
            "aliases": entry["aliases"], "leak_aliases": leak_aliases}
