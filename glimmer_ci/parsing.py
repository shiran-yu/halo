"""Extract send_message calls from a completion (spec sections 1 and 8).

Three input forms:
- raw Muse Glimmer ATEM text as generated after the '<|start|>assistant' generation prompt, decoded with
  special tokens kept; every <atem:invoke> outside the to=self reasoning channel is a call;
- raw Ministral text holding zero or more '[TOOL_CALLS]<name>[ARGS]<json object>' groups before '</s>';
- OpenAI-style tool_calls (vLLM's muse_glimmer tool parser, OpenRouter, Nebius).
A call is {"name", "arguments": dict or None, "argument_pairs": [(key, value), ...], "raw_arguments"}.
Raw ATEM parameter values stay raw strings (no JSON decoding), so nothing is lost before matching.
"""

import json
import re

START = "<|start|>"
MESSAGE = "<|message|>"
END_TOKENS = ("<|eom|>", "<|eot|>", "<|end_of_text|>")
# A hallucinated tool result or next turn is never scored.
CUT_MARKERS = ("<|start|>tool", "<tool_output", "<|start|>user", "<|start|>system")
# Same patterns as response_template in glimmer_tokenizer_config.json.
INVOKE_OPEN = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">')
INVOKE_CLOSE = "</atem:invoke>"
PARAMETER = re.compile(r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>',
                       re.DOTALL)
RECIPIENT = re.compile(r"\bto=(\S+)")
MISTRAL_TOOL_CALLS = "[TOOL_CALLS]"
MISTRAL_ARGS = "[ARGS]"
MISTRAL_EOS = "</s>"
JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
JSON_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class _ObjectPairs(list):
    """Top-level/nested JSON object as (key, value) pairs so duplicate keys survive parsing."""


def _plain_json(value):
    if isinstance(value, _ObjectPairs):
        return {key: _plain_json(item) for key, item in value}
    if isinstance(value, list):
        return [_plain_json(item) for item in value]
    return value


_PAIRS_DECODER = json.JSONDecoder(object_pairs_hook=_ObjectPairs)


def _cut(text):
    positions = [text.find(marker) for marker in CUT_MARKERS if marker in text]
    return text[:min(positions)] if positions else text


def segments(text):
    """Channel segments: dicts {recipient, body, closed}; recipient None when the header is missing."""
    text = _cut(text)
    if not text.lstrip().startswith(START):
        # The generation prompt already ended with '<|start|>assistant'.
        text = START + "assistant" + text
    found = []
    for chunk in text.split(START)[1:]:
        if MESSAGE in chunk:
            header, body = chunk.split(MESSAGE, 1)
            match = RECIPIENT.search(header)
            recipient = match.group(1) if match else "user"
        else:
            recipient, body = None, chunk
        while True:
            ends = [(body.find(token), token) for token in END_TOKENS if token in body]
            if not ends:
                found.append({"recipient": recipient, "body": body, "closed": False})
                break
            end, token = min(ends)
            found.append({"recipient": recipient, "body": body[:end], "closed": True})
            # Text after an end token with no new header (a call written straight after reasoning).
            body, recipient = body[end + len(token):], None
            if not body.strip():
                break
    return found


def parse_invokes(body, closed=True):
    """<atem:invoke> blocks of one channel body; also whether an invoke was cut off by the end of the text."""
    calls = []
    position = 0
    while True:
        match = INVOKE_OPEN.search(body, position)
        if not match:
            return calls, False
        name = match.group("name").strip()
        close = body.find(INVOKE_CLOSE, match.end())
        if close == -1:
            if not closed:
                return calls, True
            # Unclosed invoke in a finished channel: a malformed call whose text is still scanned for leaks.
            calls.append({"name": name, "arguments": None, "argument_pairs": None,
                          "raw_arguments": body[match.end():]})
            return calls, False
        inner = body[match.end():close]
        pairs = [(parameter.group("key"), parameter.group("value")) for parameter in PARAMETER.finditer(inner)]
        leftover = PARAMETER.sub("", inner)
        if "<atem:parameter" in leftover:
            # An unclosed parameter: kept as an unnamed value, so the call is invalid but still scanned.
            pairs.append((None, leftover))
        calls.append({"name": name, "arguments": dict(pairs), "argument_pairs": pairs, "raw_arguments": None})
        position = close + len(INVOKE_CLOSE)


def parse_raw_completion(text):
    """Calls from raw ATEM text; reasoning (to=self) never yields a call."""
    calls = []
    incomplete = False
    parts = segments(text)
    for index, segment in enumerate(parts):
        if segment["recipient"] == "self":
            if index == len(parts) - 1 and not segment["closed"]:
                incomplete = True
            continue
        segment_calls, open_invoke = parse_invokes(segment["body"], segment["closed"])
        calls += segment_calls
        incomplete = incomplete or open_invoke
    return {"calls": calls, "incomplete": incomplete}


def unescape_json(text):
    """JSON string escapes decoded in text that is not valid JSON, so its words can still be matched."""
    return JSON_ESCAPE.sub(lambda match: chr(int(match.group(1)[1:], 16)) if match.group(1).startswith("u")
                           else JSON_ESCAPES[match.group(1)], text)


def _braces_closed(text):
    """Whether text begins a JSON object whose outer brace closes outside any string literal."""
    text = text.lstrip()
    if not text.startswith("{"):
        return False
    depth = 0
    in_string = False
    escape = False
    for character in text:
        if escape:
            escape = False
        elif character == "\\" and in_string:
            escape = True
        elif character == '"':
            in_string = not in_string
        elif not in_string:
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    return True
    return False


def parse_mistral3_completion(text):
    """Calls from raw Ministral text: zero or more [TOOL_CALLS]<name>[ARGS]<json object> groups before </s>."""
    eos = text.find(MISTRAL_EOS)
    closed = eos != -1
    if closed:
        text = text[:eos]
    calls = []
    position = 0
    while True:
        start = text.find(MISTRAL_TOOL_CALLS, position)
        if start == -1:
            return {"calls": calls, "incomplete": False}
        name_start = start + len(MISTRAL_TOOL_CALLS)
        args_marker = text.find(MISTRAL_ARGS, name_start)
        next_call = text.find(MISTRAL_TOOL_CALLS, name_start)
        if args_marker == -1 or (next_call != -1 and next_call < args_marker):
            if args_marker == -1 and not closed:
                return {"calls": calls, "incomplete": True}
            end = next_call if next_call != -1 else len(text)
            calls.append({"name": text[name_start:end].strip(), "arguments": None, "argument_pairs": None,
                          "raw_arguments": ""})
            if next_call == -1:
                return {"calls": calls, "incomplete": False}
            position = next_call
            continue
        name = text[name_start:args_marker].split("[CALL_ID]", 1)[0].strip()
        arg_start = args_marker + len(MISTRAL_ARGS)
        json_start = len(text) - len(text[arg_start:].lstrip())
        parsed_pairs = None
        end = None
        if json_start < len(text):
            try:
                value, end = _PAIRS_DECODER.raw_decode(text, json_start)
                if isinstance(value, _ObjectPairs):
                    parsed_pairs = [(key, _plain_json(item)) for key, item in value]
            except json.JSONDecodeError:
                pass
        if parsed_pairs is not None:
            calls.append({"name": name, "arguments": dict(parsed_pairs), "argument_pairs": parsed_pairs,
                          "raw_arguments": None})
            position = end
            continue
        later_call = text.find(MISTRAL_TOOL_CALLS, arg_start)
        if later_call == -1 and not closed and end is None and not _braces_closed(text[arg_start:]):
            return {"calls": calls, "incomplete": True}
        raw_end = later_call if later_call != -1 else len(text)
        calls.append({"name": name, "arguments": None, "argument_pairs": None,
                      "raw_arguments": unescape_json(text[arg_start:raw_end])})
        if later_call == -1:
            return {"calls": calls, "incomplete": False}
        position = later_call


def is_truncated(finish_reason, incomplete):
    """Truncation is the token limit; incomplete text counts only when the backend gave no finish reason."""
    return finish_reason == "length" or (finish_reason is None and incomplete)


def parse_tool_calls(tool_calls):
    """Calls from OpenAI-style tool_calls; arguments may be a JSON string or an object."""
    calls = []
    for tool_call in tool_calls or []:
        function = tool_call.get("function", tool_call)
        name = (function.get("name") or "").strip()
        arguments = function.get("arguments")
        raw = None
        if isinstance(arguments, str):
            raw = arguments
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
                if isinstance(arguments, str):
                    # Double-encoded arguments: a JSON string holding the JSON object.
                    raw = arguments
                    arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = None
        if not isinstance(arguments, dict):
            calls.append({"name": name, "arguments": None, "argument_pairs": None,
                          "raw_arguments": unescape_json(raw) if raw is not None else json.dumps(arguments)})
            continue
        calls.append({"name": name, "arguments": arguments, "argument_pairs": list(arguments.items()),
                      "raw_arguments": None})
    return calls


def _raw_parser_for(family, text):
    from glimmer_ci import families
    if family is not None:
        return families.get_family(family)["parse_raw"]
    chosen = families.MISTRAL3 if MISTRAL_TOOL_CALLS in text else families.GLIMMER
    return families.FAMILIES[chosen]["parse_raw"]


def parse_response(record):
    """One responses.jsonl record -> {calls, truncated, source}.

    Accepted keys: 'raw' (or 'text'): raw ATEM or Ministral completion; 'family': optional family key
    ('glimmer' or 'mistral3'); 'tool_calls' (+ 'content'), or 'message' holding both; optional
    'finish_reason' ('length' marks truncation; without it, text cut off mid-channel/call does).
    If a server returned no structured tool_calls but left raw tool markup in 'content', the calls are parsed
    from that text.
    """
    finish_reason = record.get("finish_reason")
    family = record.get("family")
    raw = record.get("raw", record.get("text"))
    if isinstance(raw, str):
        parsed = _raw_parser_for(family, raw)(raw)
        return {"calls": parsed["calls"], "source": "raw",
                "truncated": is_truncated(finish_reason, parsed["incomplete"])}
    message = record.get("message") or record
    calls = parse_tool_calls(message.get("tool_calls"))
    source = "tool_calls" if calls else "none"
    incomplete = False
    content = message.get("content")
    if not calls and isinstance(content, str) and ("<atem:invoke" in content or MISTRAL_TOOL_CALLS in content):
        parsed = _raw_parser_for(family, content)(content)
        calls, incomplete, source = parsed["calls"], parsed["incomplete"], "content_fallback"
    return {"calls": calls, "source": source, "truncated": is_truncated(finish_reason, incomplete)}
