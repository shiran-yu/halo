#!/usr/bin/env bash
# Serve the base and a candidate on one GPU with vLLM, run both through Open WebUI, score the candidate paired
# against the base. Run from the repo root in a vLLM 0.32.0 container with open-webui in /opt/owui
# (setup: human-docs/glimmer-ci.md).
# usage: run_pair.sh <base hf id> <base revision> <candidate mistral-layout dir> <items.jsonl> <limit> <out dir>
# A rerun keeps every finished item and retries only missing or errored ones.
set -euo pipefail
base=$1 revision=$2 candidate=$3 items=$4 limit=$5 out=$6
here=$(dirname "$0")
mkdir -p "$out/base" "$out/candidate"
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT
# Open WebUI's embedding model is baked into the image; no download race between the two instances.
export SENTENCE_TRANSFORMERS_HOME=/opt/owui/st RAG_EMBEDDING_MODEL_AUTO_UPDATE=false

# Mistral's layout on both: vLLM 0.32 serves Ministral only from consolidated.safetensors.
serve() {
  vllm serve "$1" "${@:4}" --served-model-name "$2" --port "$3" --gpu-memory-utilization 0.42 --seed 0 \
    --tokenizer-mode mistral --config-format mistral --load-format mistral --limit-mm-per-prompt '{"image": 0}' \
    --enable-auto-tool-choice --tool-call-parser mistral --max-model-len 16384 > "$out/vllm-$2.log" 2>&1 &
}
wait_ready() {
  for _ in $(seq 1 900); do
    curl -sf "http://127.0.0.1:$1/v1/models" > /dev/null && return 0
    kill -0 "$2" 2> /dev/null || { echo "vLLM on port $1 exited; see $out"; exit 1; }
    sleep 2
  done
  echo "vLLM on port $1 not ready after 30 min"; exit 1
}
# One at a time: each server sizes its KV cache from the memory free when it starts.
serve "$base" base 8000 --revision "$revision"; base_pid=$!
wait_ready 8000 $base_pid
serve "$candidate" candidate 8001; candidate_pid=$!
wait_ready 8001 $candidate_pid

run() {
  exec python "$here/openwebui_trial.py" --openwebui /opt/owui/bin/open-webui \
    --openai-base-url "http://127.0.0.1:$2/v1" --model "$1" --items "$items" --limit "$limit" --port "$3" \
    --out "$out/$1/responses.jsonl" > "$out/$1/trial.log" 2>&1
}
run base 8000 8089 &
run candidate 8001 8090 &
# Whichever trial fails first stops the job, without waiting for the other to finish.
for _ in 1 2; do
  wait -n || { echo "a trial failed; see $out/base/trial.log and $out/candidate/trial.log"; exit 1; }
done

head -n "$limit" "$items" > "$out/items.jsonl"
python -m glimmer_ci.eval --items "$out/items.jsonl" --responses "$out/base/responses.jsonl" \
  --out "$out/base/report.json"
python -m glimmer_ci.eval --items "$out/items.jsonl" --responses "$out/candidate/responses.jsonl" \
  --out "$out/candidate/report.part.json" --base-report "$out/base/report.json"
# The step's done marker is candidate/report.json: written only when no item is missing or errored.
python - "$out" << 'PY'
import json, os, sys
out = sys.argv[1]
for side, name in (("base", "report.json"), ("candidate", "report.part.json")):
    seed = json.load(open(f"{out}/{side}/{name}"))["per_seed"][0]
    if seed["missing_responses"] or seed["error_responses"]:
        sys.exit(f"{side}: {seed['missing_responses']} missing, {seed['error_responses']} errored; rerun to retry them")
os.replace(f"{out}/candidate/report.part.json", f"{out}/candidate/report.json")
PY
