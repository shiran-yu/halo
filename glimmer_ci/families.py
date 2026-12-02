"""Model-family adapters for local prompt rendering, stop token ids and raw completion parsing.

Two families:
- 'glimmer': Muse Glimmer ATEM chat template (with reasoning_strength) and (<|eot|>, <|end_of_text|>) stops.
- 'mistral3': Ministral 3 chat template (no reasoning_strength) and eos_token_id ('</s>') stop.
"""

import json
from pathlib import Path

from glimmer_ci import parsing

GLIMMER = "glimmer"
MISTRAL3 = "mistral3"
GLIMMER_STOP_TOKENS = ("<|eot|>", "<|end_of_text|>")
MISTRAL3_MODEL_TYPES = ("mistral3", "ministral3")


def render_glimmer_prompt(tokenizer, item, reasoning_strength="high"):
    """The Glimmer chat template applied to the item's messages and tools, ending with '<|start|>assistant'."""
    return tokenizer.apply_chat_template(item["messages"], tools=item["tools"], add_generation_prompt=True,
                                         tokenize=False, reasoning_strength=reasoning_strength)


def render_mistral3_prompt(tokenizer, item, reasoning_strength=None):
    """The Ministral chat template applied to the item's messages and tools, with no reasoning_strength."""
    del reasoning_strength
    return tokenizer.apply_chat_template(item["messages"], tools=item["tools"], add_generation_prompt=True,
                                         tokenize=False)


def glimmer_stop_token_ids(tokenizer):
    """<|eot|> and <|end_of_text|>, the stops of generation_config.json; <|eom|> must not stop."""
    ids = [tokenizer.convert_tokens_to_ids(token) for token in GLIMMER_STOP_TOKENS]
    if any(token_id is None or token_id == tokenizer.unk_token_id for token_id in ids):
        raise ValueError(f"tokenizer lacks one of {GLIMMER_STOP_TOKENS}")
    return ids


def mistral3_stop_token_ids(tokenizer):
    """Ministral stops at the tokenizer's eos_token_id ('</s>')."""
    eos = getattr(tokenizer, "eos_token_id", None)
    ids = [token_id for token_id in eos if token_id is not None] if isinstance(eos, (list, tuple)) else (
        [] if eos is None else [eos])
    unk = getattr(tokenizer, "unk_token_id", None)
    if not ids or any(unk is not None and token_id == unk for token_id in ids):
        raise ValueError("tokenizer lacks a valid eos_token_id")
    return ids


FAMILIES = {
    GLIMMER: {
        "render_prompt": render_glimmer_prompt,
        "stop_token_ids": glimmer_stop_token_ids,
        "parse_raw": parsing.parse_raw_completion,
    },
    MISTRAL3: {
        "render_prompt": render_mistral3_prompt,
        "stop_token_ids": mistral3_stop_token_ids,
        "parse_raw": parsing.parse_mistral3_completion,
    },
}


def get_family(family):
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {tuple(FAMILIES)}, got {family!r}")
    return FAMILIES[family]


def _model_type_of(source):
    if source is None:
        return None
    if isinstance(source, dict):
        model_type = source.get("model_type")
        return model_type if isinstance(model_type, str) else None
    model_type = getattr(source, "model_type", None)
    if isinstance(model_type, str):
        return model_type
    nested = getattr(source, "config", None)
    if nested is not None and nested is not source:
        found = _model_type_of(nested)
        if found is not None:
            return found
    init_kwargs = getattr(source, "init_kwargs", None)
    if isinstance(init_kwargs, dict) and isinstance(init_kwargs.get("model_type"), str):
        return init_kwargs["model_type"]
    path = getattr(source, "name_or_path", None)
    if isinstance(path, str) and path:
        config_path = Path(path) / "config.json"
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8")).get("model_type")
                return loaded if isinstance(loaded, str) else None
            except (OSError, ValueError):
                return None
    return None


def detect_family(tokenizer=None, config=None):
    """Choose family from config/tokenizer model_type ('mistral3' -> 'mistral3'; Muse Glimmer stays 'glimmer')."""
    model_type = _model_type_of(config) or _model_type_of(tokenizer)
    if model_type in MISTRAL3_MODEL_TYPES:
        return MISTRAL3
    if model_type is not None:
        return GLIMMER
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and parsing.MISTRAL_TOOL_CALLS in template:
        return MISTRAL3
    return GLIMMER


def encode_prompt_ids(tokenizer, text):
    """Token ids with exactly one BOS: the template writes BOS, so encoding adds no special tokens."""
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    bos = tokenizer.bos_token_id
    if bos is not None and (not ids or ids[0] != bos or (len(ids) > 1 and ids[1] == bos)):
        raise ValueError("prompt must start with exactly one BOS token (chat-template double-BOS landmine)")
    return ids


def prompt_token_ids(tokenizer, item, family=None, reasoning_strength="high"):
    """Render and encode one item's prompt for its family, enforcing the single-BOS invariant."""
    spec = get_family(family or detect_family(tokenizer))
    return encode_prompt_ids(tokenizer, spec["render_prompt"](tokenizer, item, reasoning_strength))
