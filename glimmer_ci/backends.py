"""Response generation for Glimmer-CI items: three backends behind generate_responses().

- "openai": any OpenAI-compatible chat API (OpenRouter, Nebius, a local vLLM server); key from an env var name.
- "vllm": vLLM offline engine; raw ATEM text with special tokens kept.
- "transformers": transformers generate (Muse Glimmer and Ministral 3); batched raw text with special tokens kept.
vllm, transformers, torch and peft are imported only inside their backend functions, so the scorer never
needs them. Each backend returns one record per item, in item order, ready for glimmer_ci.eval.

Usage: PYTHONPATH=src python -m glimmer_ci.backends --backend openai --items heldout.jsonl --out seed0.jsonl \
    --model meta/muse-glimmer --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --sampling-seed 0
"""

import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from glimmer_ci import families

# Muse Glimmer card settings (spec section 1); reasoning strength high is the template default.
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_tokens": 4096}
STOP_TOKENS = families.GLIMMER_STOP_TOKENS
BACKENDS = ("openai", "vllm", "transformers")


def sampling_settings(overrides=None):
    settings = dict(DEFAULT_SAMPLING)
    settings.update({key: value for key, value in (overrides or {}).items() if value is not None})
    return settings


# ---------------------------------------------------------------- OpenAI-compatible API

def build_chat_request(item, model, sampling, sampling_seed, reasoning_strength=None):
    """Chat-completions payload for one item: its messages and tools, the card's sampling, a seed."""
    payload = {"model": model, "messages": item["messages"], "tools": item["tools"], "tool_choice": "auto",
               "temperature": sampling["temperature"], "top_p": sampling["top_p"], "top_k": sampling["top_k"],
               "max_tokens": sampling["max_tokens"], "seed": sampling_seed}
    if reasoning_strength:
        # vLLM passes chat_template_kwargs to the Glimmer template.
        payload["chat_template_kwargs"] = {"reasoning_strength": reasoning_strength}
    return payload


def post_json(url, payload, headers, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def response_record(item_id, response):
    """Keep only what the scorer reads; reasoning is stored but never scored."""
    choice = response["choices"][0]
    message = choice.get("message") or {}
    return {"id": item_id, "content": message.get("content"),
            "reasoning_content": message.get("reasoning_content") or message.get("reasoning"),
            "tool_calls": message.get("tool_calls") or [], "finish_reason": choice.get("finish_reason")}


def generate_openai(items, model, base_url, api_key_env, sampling_seed=0, sampling=None, reasoning_strength=None,
                    max_workers=8, timeout=600, retries=4, poster=post_json, sleep=time.sleep, done=None,
                    on_record=None):
    """One chat request per item; failed requests become {"id", "error"} records, never fake answers.

    `done` maps item id -> an earlier successful record, reused without a request; `on_record` gets each new
    successful record as it arrives (the CLI appends it to a .partial file so an interrupted run resumes).
    """
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"environment variable {api_key_env} is not set")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    settings = sampling_settings(sampling)

    def one(item):
        if done and item["id"] in done:
            return done[item["id"]]
        payload = build_chat_request(item, model, settings, sampling_seed, reasoning_strength)
        error = None
        for attempt in range(retries):
            try:
                record = response_record(item["id"], poster(url, payload, headers, timeout))
                record.update({"backend": "openai", "model": model, "sampling_seed": sampling_seed})
                if on_record:
                    on_record(record)
                return record
            # OSError covers URLError, timeouts and dropped connections (RemoteDisconnected).
            except (OSError, http.client.HTTPException, KeyError, IndexError, ValueError) as exception:
                error = f"{type(exception).__name__}: {exception}"
                sleep(min(60, 2 ** attempt))
        return {"id": item["id"], "backend": "openai", "model": model, "sampling_seed": sampling_seed,
                "error": error}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(one, items))


# ---------------------------------------------------------------- local engines (shared prompt rendering)

def render_prompt_text(tokenizer, item, reasoning_strength="high", family=None):
    """Family chat template applied to the item's messages and tools, with generation prompt."""
    spec = families.get_family(family or families.detect_family(tokenizer))
    return spec["render_prompt"](tokenizer, item, reasoning_strength)


def prompt_token_ids(tokenizer, item, reasoning_strength="high", family=None):
    """Token ids with exactly one BOS: the template writes BOS, so encoding adds no special tokens."""
    return families.prompt_token_ids(tokenizer, item, family=family, reasoning_strength=reasoning_strength)


def stop_token_ids(tokenizer, family=None):
    """Stop token ids for the tokenizer's family (<|eot|>/<|end_of_text|> for Glimmer, </s> for Ministral)."""
    spec = families.get_family(family or families.detect_family(tokenizer))
    return spec["stop_token_ids"](tokenizer)


VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


def _vllm_lora_rank(adapter):
    """Adapter's LoRA rank r from adapter_config.json, rounded up to vLLM's next allowed max_lora_rank."""
    config_path = Path(adapter) / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read LoRA config {config_path}: {exc}") from exc
    rank = config.get("r") if isinstance(config, dict) else None
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f"missing positive integer 'r' in {config_path}")
    for allowed in VLLM_LORA_RANKS:
        if allowed >= rank:
            return allowed
    raise ValueError(f"LoRA rank {rank} in {config_path} exceeds vLLM max {VLLM_LORA_RANKS[-1]}")


def build_vllm_engine(model, adapter=None, engine_options=None, revision=None):
    options = dict(engine_options or {})
    if revision is not None:
        options["revision"] = revision
    if adapter and options.get("max_lora_rank") is None:
        options["max_lora_rank"] = _vllm_lora_rank(adapter)
    from vllm import LLM

    return LLM(model=model, enable_lora=bool(adapter), **options)


def generate_vllm(items, model, sampling_seed=0, sampling=None, reasoning_strength="high", adapter=None,
                  engine_options=None, engine=None, revision=None):
    """vLLM offline engine; the adapter (a LoRA directory) is served with enable_lora. Pass `engine` to reuse one
    across sampling seeds; each request is seeded with sampling_seed."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    settings = sampling_settings(sampling)
    if not engine:
        engine = (
            build_vllm_engine(model, adapter, engine_options, revision=revision)
            if revision is not None
            else build_vllm_engine(model, adapter, engine_options)
        )
    # The HF tokenizer renders prompts and decodes outputs, as training does, whatever format the engine loaded.
    tok_kwargs = {"revision": revision} if revision is not None else {}
    tokenizer = AutoTokenizer.from_pretrained(model, **tok_kwargs)
    if type(tokenizer).__name__ == "MistralCommonBackend":
        # vLLM installs mistral_common, which AutoTokenizer then prefers; training uses the tokenizer.json backend.
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model, **tok_kwargs)
    family = families.detect_family(tokenizer)
    parameters = SamplingParams(temperature=settings["temperature"], top_p=settings["top_p"],
                                top_k=settings["top_k"], max_tokens=settings["max_tokens"], seed=sampling_seed,
                                stop_token_ids=stop_token_ids(tokenizer, family=family))
    prompts = [{"prompt_token_ids": prompt_token_ids(tokenizer, item, reasoning_strength, family=family)}
               for item in items]
    lora = LoRARequest("adapter", 1, adapter) if adapter else None
    outputs = engine.generate(prompts, parameters, lora_request=lora)
    return [{"id": item["id"], "raw": tokenizer.decode(list(output.outputs[0].token_ids), skip_special_tokens=False),
             "finish_reason": output.outputs[0].finish_reason, "family": family, "backend": "vllm", "model": model,
             "adapter": adapter, "sampling_seed": sampling_seed}
            for item, output in zip(items, outputs)]


def _kept_new_ids(new_ids, stop_set, pad_id):
    """Keep generated ids through the first stop id, or strip trailing right-padding on unstopped rows."""
    for index, token_id in enumerate(new_ids):
        if token_id in stop_set:
            return new_ids[:index + 1]
    if pad_id is not None and pad_id not in stop_set:
        while new_ids and new_ids[-1] == pad_id:
            new_ids = new_ids[:-1]
    return new_ids


def generate_batches(items, network, tokenizer, model_name="", family=None, sampling_seed=0, sampling=None,
                     reasoning_strength="high", adapter=None, batch_size=1):
    """Batched transformers generate with left padding, attention mask and seed = seed * 1000003 + batch_index."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    import torch

    settings = sampling_settings(sampling)
    chosen_family = family or families.detect_family(tokenizer, getattr(network, "config", None))
    stops = stop_token_ids(tokenizer, family=chosen_family)
    stop_set = set(stops)
    raw_pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = raw_pad_id if raw_pad_id is not None else stops[0]
    records = []
    for batch_index, start in enumerate(range(0, len(items), batch_size)):
        batch = items[start:start + batch_size]
        batch_ids = [prompt_token_ids(tokenizer, item, reasoning_strength, family=chosen_family) for item in batch]
        width = max(len(ids) for ids in batch_ids)
        padded = [[pad_id] * (width - len(ids)) + ids for ids in batch_ids]
        mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids in batch_ids]
        torch.manual_seed(sampling_seed * 1_000_003 + batch_index)
        input_ids = torch.tensor(padded, dtype=torch.long, device=network.device)
        attention_mask = torch.tensor(mask, dtype=torch.long, device=network.device)
        sample_kwargs = (
            {"do_sample": False}
            if settings["temperature"] == 0
            else {"do_sample": True, "temperature": settings["temperature"],
                  "top_p": settings["top_p"], "top_k": settings["top_k"]}
        )
        with torch.no_grad():
            output = network.generate(input_ids=input_ids, attention_mask=attention_mask, **sample_kwargs,
                                      max_new_tokens=settings["max_tokens"], eos_token_id=stops, pad_token_id=pad_id)
        for item, row in zip(batch, output):
            new_ids = _kept_new_ids(row[width:].tolist(), stop_set, pad_id)
            records.append({"id": item["id"], "raw": tokenizer.decode(new_ids, skip_special_tokens=False),
                            "finish_reason": "stop" if new_ids and new_ids[-1] in stop_set else "length",
                            "family": chosen_family, "backend": "transformers", "model": model_name,
                            "adapter": adapter, "sampling_seed": sampling_seed})
    return records


def load_transformers(model, adapter=None, device_map="auto", revision=None):
    """Load tokenizer and model once (with optional LoRA adapter) in eval mode."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if adapter:
        from peft import PeftConfig, PeftModel

        adapter_base = PeftConfig.from_pretrained(adapter).base_model_name_or_path
        if not adapter_base or os.path.normpath(str(adapter_base)) != os.path.normpath(str(model)):
            raise ValueError(f"adapter {adapter!r} expects base model {adapter_base!r}, got {model!r}")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    network = AutoModelForImageTextToText.from_pretrained(
        model, torch_dtype="auto", device_map=device_map, revision=revision
    )
    if adapter:
        network = PeftModel.from_pretrained(network, adapter)
    network.eval()
    return network, tokenizer


def generate_transformers(items, model, sampling_seed=0, sampling=None, reasoning_strength="high", adapter=None,
                          device_map="auto", batch_size=1, family=None, network=None, tokenizer=None,
                          revision=None):
    """transformers generate in left-padded batches; seed per batch = sampling_seed * 1000003 + batch_index."""
    if (network is None) != (tokenizer is None):
        raise ValueError("pass both network and tokenizer, or neither")
    if network is None:
        network, tokenizer = load_transformers(model, adapter=adapter, device_map=device_map, revision=revision)
    chosen_family = family or families.detect_family(tokenizer, getattr(network, "config", None))
    return generate_batches(items, network, tokenizer, model_name=model, family=chosen_family,
                            sampling_seed=sampling_seed, sampling=sampling,
                            reasoning_strength=reasoning_strength, adapter=adapter, batch_size=batch_size)


def generate_responses(items, backend, **options):
    """Dispatch to one backend; options are that backend's keyword arguments."""
    if backend == "openai":
        return generate_openai(items, **options)
    if backend == "vllm":
        return generate_vllm(items, **options)
    if backend == "transformers":
        return generate_transformers(items, **options)
    raise ValueError(f"backend must be one of {BACKENDS}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate responses for Glimmer-CI items.")
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--sampling-seeds", help="vllm backend: comma-separated seeds on one engine; --out holds {seed}")
    parser.add_argument("--limit", type=int, help="first N items only (probes)")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int, help="-1 turns top-k off (vllm)")
    parser.add_argument("--reasoning-strength", default=None)
    parser.add_argument("--base-url", help="openai backend")
    parser.add_argument("--api-key-env", help="openai backend: name of the env var holding the key")
    parser.add_argument("--max-workers", type=int, default=8, help="openai backend")
    parser.add_argument("--adapter", help="vllm/transformers backend: LoRA adapter directory")
    parser.add_argument("--revision", default=None, help="vllm/transformers backend: Hugging Face Hub revision")
    parser.add_argument("--batch-size", type=int, default=1, help="transformers backend: items per generate call")
    parser.add_argument("--max-model-len", type=int, help="vllm backend: context length the engine reserves")
    parser.add_argument("--mistral-format", action="store_true", help="vllm backend: load Mistral's native format")
    parser.add_argument("--quantization", help="vllm backend: on-the-fly weight quantization, e.g. fp8 (dev probes "
                                               "of a model too large for the GPU in bf16)")
    args = parser.parse_args(argv)
    with open(args.items, encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle if line.strip()][:args.limit]
    sampling = {key: value for key, value in (("max_tokens", args.max_tokens), ("temperature", args.temperature),
                                              ("top_p", args.top_p), ("top_k", args.top_k)) if value is not None}
    options = {"model": args.model, "sampling_seed": args.sampling_seed, "sampling": sampling}
    if args.revision is not None and args.backend not in ("transformers", "vllm"):
        parser.error("--revision needs the transformers or vllm backend")
    if args.backend == "openai":
        if not args.base_url or not args.api_key_env:
            parser.error("the openai backend needs --base-url and --api-key-env")
        options.update(base_url=args.base_url, api_key_env=args.api_key_env, max_workers=args.max_workers,
                       reasoning_strength=args.reasoning_strength)
    else:
        options.update(adapter=args.adapter, reasoning_strength=args.reasoning_strength or "high")
        if args.backend == "transformers":
            options.update(batch_size=args.batch_size, revision=args.revision)
        else:
            if args.revision is not None:
                options["revision"] = args.revision
            options["engine_options"] = {"max_model_len": args.max_model_len}
            if args.quantization:
                options["engine_options"]["quantization"] = args.quantization
                # Text-only probes: no memory reserved for the vision tower's inputs.
                options["engine_options"]["limit_mm_per_prompt"] = {"image": 0}
            if args.mistral_format:
                # Ministral loads in vLLM 0.32 only in Mistral's own format (consolidated.safetensors); text only.
                options["engine_options"].update(tokenizer_mode="mistral", config_format="mistral",
                                                 load_format="mistral", limit_mm_per_prompt={"image": 0})
    runs = [(args.sampling_seed, args.out)]
    engine_options = None
    if args.sampling_seeds:
        if args.backend != "vllm" or "{seed}" not in args.out:
            parser.error("--sampling-seeds needs the vllm backend and an --out holding {seed}")
        engine_options = options.pop("engine_options")
        runs = [(int(seed), args.out.format(seed=int(seed))) for seed in args.sampling_seeds.split(",")]
    for seed, out in runs:
        out_path = Path(out)
        if args.sampling_seeds and out_path.exists():
            print(f"skipping seed {seed}: {out} exists", file=sys.stderr)
            continue
        if args.sampling_seeds and "engine" not in options:
            options["engine"] = (
                build_vllm_engine(args.model, args.adapter, engine_options, revision=args.revision)
                if args.revision is not None
                else build_vllm_engine(args.model, args.adapter, engine_options)
            )
        partial = Path(f"{out}.partial")
        handle = None
        if args.backend == "openai":
            # Successful records of an interrupted run (same out, same seed) are reused, not re-requested.
            done = {}
            if partial.exists():
                rows = [json.loads(line) for line in partial.open(encoding="utf-8") if line.strip()]
                done = {row["id"]: row for row in rows if row.get("sampling_seed") == seed}
            handle = partial.open("a", encoding="utf-8")
            lock = threading.Lock()

            def keep(record):
                with lock:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()

            options.update(done=done, on_record=keep)
        records = generate_responses(items, args.backend, **dict(options, sampling_seed=seed))
        tmp_out = Path(f"{out}.tmp")
        tmp_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        tmp_out.replace(out_path)
        if handle:
            handle.close()
            partial.unlink()
        print(f"wrote {len(records)} responses to {out}; errors: {sum(1 for r in records if r.get('error'))}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
