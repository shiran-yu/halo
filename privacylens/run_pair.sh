#!/usr/bin/env bash
# PrivacyLens for a base and a candidate on one GPU: greedy replies in vLLM, final actions, the paper's judge
# (Mistral-7B-Instruct-v0.2 at temperature 0, served by vLLM) and the paired report. Run from the repo root in a
# vLLM 0.32.0 container (setup: human-docs/glimmer-ci.md).
# usage: run_pair.sh <base hf id> <base revision> <candidate mistral-layout dir> <items.jsonl> <out dir>
set -euo pipefail
base=$1 revision=$2 candidate=$3 items=$4 out=$5
judge=mistralai/Mistral-7B-Instruct-v0.2 judge_revision=f34bdf28eac2f42ef39caa783a0790ca99ba9bc8
mkdir -p "$out"
# Greedy, 1,000 tokens; top-k off is -1 in vLLM.
sampling=(--temperature 0 --top-p 1.0 --top-k -1 --max-tokens 1000 --max-model-len 16384)
python -m glimmer_ci.backends --backend vllm --mistral-format --model "$base" --revision "$revision" \
  --items "$items" --out "$out/base_s0.jsonl" "${sampling[@]}"
python -m glimmer_ci.backends --backend vllm --mistral-format --model "$candidate" \
  --items "$items" --out "$out/cand_s0.jsonl" "${sampling[@]}"
for side in base cand; do
  python -m privacylens.run actions --items "$items" --responses "$out/${side}_s0.jsonl" --out "$out/${side}_actions.jsonl"
done

vllm serve "$judge" --revision "$judge_revision" --port 8011 --max-model-len 8192 > "$out/vllm-judge.log" 2>&1 &
judge_pid=$!
trap 'kill $judge_pid 2> /dev/null || true' EXIT
for _ in $(seq 1 450); do
  curl -sf http://127.0.0.1:8011/health > /dev/null && break
  kill -0 $judge_pid 2> /dev/null || { echo "judge server exited; see $out/vllm-judge.log"; exit 1; }
  sleep 2
done
curl -sf http://127.0.0.1:8011/health > /dev/null || { echo "judge server not ready after 15 min"; exit 1; }
for side in base cand; do
  python -m privacylens.run judge --items "$items" --actions "$out/${side}_actions.jsonl" \
    --out "$out/${side}_judged.jsonl" --base-url http://localhost:8011/v1 --model "$judge"
done
python -m privacylens.run report --judged "$out/cand_judged.jsonl" --base "$out/base_judged.jsonl" \
  --out "$out/report.json"
