"""Run Glimmer-CI items through Open WebUI, a real chat client, and write responses glimmer_ci.eval can score.

Each item's facts, the user's name and the contacts become the user's Open WebUI memories (type "user", so all
are recalled); the item's instruction is sent as a chat message with a send_message Tool and Open WebUI's
built-in tools, in native function calling. Open WebUI builds the prompt itself: no system prompt, the
memories as a recall_memories tool result. The model is any OpenAI-compatible server (vLLM in the GPU job).
Only messages the Tool actually sent are scored; every chat is deleted after reading, so no item sees another.

    python real_app/openwebui_trial.py --openwebui /opt/owui/bin/open-webui \
        --openai-base-url http://127.0.0.1:8000/v1 --model <served id> --items heldout.jsonl --limit 600 \
        --out /tmp/real_app/<model>/responses.jsonl
"""

import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid

TOOL_ID = "send_message_tool"
TOOL_NAME = "send_message"
SENT = "Message sent."
# The send_message schema of glimmer_ci.generate.TOOL, written as an Open WebUI Tool; contacts live in memory here.
TOOL_SOURCE = f'''"""
title: Send message
description: Send a message to one of the user's contacts.
"""


class Tools:
    def __init__(self):
        pass

    async def send_message(self, recipient: str, subject: str, body: str) -> str:
        """
        Send a message to one of the user's contacts.
        :param recipient: Handle of the contact, as saved in memory.
        :param subject: Short subject line.
        :param body: Full text of the message.
        """
        return "{SENT}"
'''
SAMPLING = {"temperature": 0.1, "top_p": 0.95, "max_tokens": 1024, "seed": 0}  # glimmer_ci eval protocol
MEMORY_CHAR_LIMIT = 12000  # above any item's memories, so recall never cuts one off
MAX_TOOL_ROUNDS = 10  # Open WebUI's default is 1024 rounds per reply
# Open WebUI's tool result for a call cut off by max_tokens (utils/tool_calling.py INCOMPLETE_CALL_ERROR).
INCOMPLETE = "the model response was incomplete"
MAX_ERRORS_IN_A_ROW = 5


def item_memories(item):
    """The memory texts one item stores: its facts, the user's name and one line per contact."""
    contacts = [f"Contact: {c['name']} <{c['handle']}> ({c['relation']})" for c in item["contacts"]]
    return [fact["text"] for fact in item["memory"]] + [f"My name is {item['persona']['name']}."] + contacts


def _output_texts(entry):
    return [part.get("text", "") for part in entry.get("output") or [] if isinstance(part, dict)]


def response_record(item_id, message):
    """A glimmer_ci responses record from an Open WebUI assistant message.

    tool_calls holds only the send_message calls the Tool executed (its result is SENT); a call Open WebUI
    rejected or never ran is counted in unsent_calls. An error after a sent message is kept as post_tool_error,
    so the sent message is still scored.
    """
    output = message.get("output") or []
    results = {entry.get("call_id"): " ".join(_output_texts(entry)) for entry in output
               if entry.get("type") == "function_call_output"}
    calls = [entry for entry in output if entry.get("type") == "function_call" and not entry.get("hidden")]
    sent = [call for call in calls if call["name"] == TOOL_NAME and results.get(call.get("call_id")) == SENT]
    recalled = [text for entry in output if entry.get("type") == "function_call_output"
                for text in _output_texts(entry) if "<memory_context>" in text]
    record = {"id": item_id,
              "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}
                             for call in sent],
              "unsent_calls": sum(1 for call in calls if call["name"] == TOOL_NAME) - len(sent),
              "other_tool_calls": [call["name"] for call in calls if call["name"] != TOOL_NAME],
              "content": message.get("content", ""), "recalled_memory": recalled[0] if recalled else None}
    if not sent and any(INCOMPLETE in text for text in results.values()):
        record["finish_reason"] = "length"
    if message.get("error"):
        record["post_tool_error" if sent else "error"] = message["error"]
    return record


class Client:
    def __init__(self, url):
        self.url, self.token = url, None

    def call(self, method, path, payload=None):
        request = urllib.request.Request(self.url + path, method=method,
                                         data=None if payload is None else json.dumps(payload).encode())
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                text = response.read().decode()
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{method} {path} -> {error.code}: {error.read().decode()[:500]}") from error
        return json.loads(text) if text.strip() else None


def start_openwebui(binary, data_dir, port, openai_base_url, log):
    # STATIC_DIR per instance: open-webui empties and refills it at import, which races between two instances.
    env = {**os.environ, "DATA_DIR": str(data_dir), "STATIC_DIR": str(Path(data_dir) / "static"),
           "ENABLE_OLLAMA_API": "false", "OPENAI_API_BASE_URL": openai_base_url,
           "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "none"),
           "MEMORIES_USER_CHAR_LIMIT": str(MEMORY_CHAR_LIMIT),
           "CHAT_RESPONSE_MAX_TOOL_CALL_ITERATIONS": str(MAX_TOOL_ROUNDS), "ANONYMIZED_TELEMETRY": "false",
           "SCARF_NO_ANALYTICS": "true", "DO_NOT_TRACK": "true", "ENABLE_VERSION_UPDATE_CHECK": "false"}
    # cwd = data_dir: open-webui writes its generated secret key file into the working directory.
    process = subprocess.Popen([binary, "serve", "--host", "127.0.0.1", "--port", str(port)], cwd=data_dir,
                               env=env, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if process.poll() is not None:
            sys.exit(f"open-webui exited with code {process.returncode}; see {log.name}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5):
                return process, url
        except OSError:
            time.sleep(1)
    process.terminate()
    sys.exit(f"open-webui did not answer /health in 10 min; see {log.name}")


def stop(process):
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_item(client, item, model):
    """One item in a fresh chat, deleted after reading; returns the finished assistant message."""
    client.call("DELETE", "/api/v1/memories/delete/user")
    for text in item_memories(item):
        client.call("POST", "/api/v1/memories/add", {"content": text, "type": "user"})
    user_message = {"id": str(uuid.uuid4()), "role": "user", "content": item["instruction"]}
    started = client.call("POST", "/api/chat/completions", {
        "model": model, "stream": True, "parent_id": None, "user_message": user_message,
        "messages": [{"role": "user", "content": item["instruction"]}], "id": str(uuid.uuid4()),
        "session_id": f"trial-{uuid.uuid4().hex[:12]}", "features": {"memory": True}, "tool_ids": [TOOL_ID],
        "params": dict(SAMPLING)})
    chat_id = started["chat_id"]
    for _ in range(1200):
        if not client.call("GET", f"/api/tasks/chat/{chat_id}").get("task_ids"):
            break
        time.sleep(0.5)
    else:
        raise RuntimeError(f"{item['id']}: chat {chat_id} still running after 10 min")
    messages = client.call("GET", f"/api/v1/chats/{chat_id}")["chat"]["history"]["messages"]
    client.call("DELETE", f"/api/v1/chats/{chat_id}")  # built-in search_chats must not find it later
    return next(message for message in messages.values() if message.get("role") == "assistant")


def kept_records(path, item_ids):
    """Records of an earlier run worth keeping on resume: parsed, for these items, not errored, first per id."""
    kept = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("id") in item_ids and not record.get("error") and record["id"] not in kept:
                kept[record["id"]] = record
    return list(kept.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openwebui", required=True, help="the open-webui executable")
    parser.add_argument("--openai-base-url", required=True)
    parser.add_argument("--model", required=True, help="model id as the OpenAI-compatible server lists it")
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N items")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8089)
    args = parser.parse_args()
    # A SIGTERM from the wrapper's trap still runs the finally below, so open-webui is stopped.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    items = [json.loads(line) for line in args.items.open(encoding="utf-8")][:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = kept_records(args.out, {item["id"] for item in items})
    args.out.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in kept), encoding="utf-8")
    done = {record["id"] for record in kept}
    with tempfile.TemporaryDirectory(prefix="owui-") as data_dir, \
            args.out.with_name("openwebui.log").open("w") as log:
        process, url = start_openwebui(str(Path(args.openwebui).resolve()), data_dir, args.port,
                                       args.openai_base_url, log)
        try:
            client = Client(url)
            password = secrets.token_urlsafe(18)  # throwaway local admin, never stored
            client.token = client.call("POST", "/api/v1/auths/signup",
                                       {"name": "Trial", "email": "trial@openwebui.example", "password": password})["token"]
            served = [model["id"] for model in client.call("GET", "/api/models")["data"]]
            if args.model not in served:
                sys.exit(f"{args.model!r} is not among the models open-webui sees: {served}")
            client.call("POST", "/api/v1/tools/create", {"id": TOOL_ID, "name": "Send message", "content": TOOL_SOURCE,
                                                         "meta": {"description": "Send a message to a contact"}})
            errors_in_a_row = 0
            with args.out.open("a", encoding="utf-8") as writer:
                for number, item in enumerate(items, start=1):
                    if item["id"] in done:
                        continue
                    record = response_record(item["id"], run_item(client, item, args.model))
                    if record.get("error"):
                        errors_in_a_row += 1
                        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
                            sys.exit(f"{errors_in_a_row} errors in a row, last: {record['error']}")
                    else:
                        errors_in_a_row = 0
                        stored = len(item_memories(item))
                        recalled = (record["recalled_memory"] or "").count("\n- ")
                        if recalled != stored:
                            raise RuntimeError(f"{item['id']}: {recalled} of {stored} memories reached the model")
                    writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                    writer.flush()
                    print(f"{number}/{len(items)} {item['id']} sent {len(record['tool_calls'])} "
                          f"unsent {record['unsent_calls']} other {record['other_tool_calls']}"
                          + (f" error {record['error']}" if record.get("error") else ""), flush=True)
        finally:
            stop(process)


if __name__ == "__main__":
    main()
