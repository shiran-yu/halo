#!/bin/bash
# Rebuilds the Glimmer-CI training rows for Ministral-3-8B (data v10): sft.jsonl (task + replay rows) and dpo.jsonl.
# Run from the checkout root: bash glimmer_ci/make_data.sh <out_dir>
# Samples need vLLM 0.32 and one 48 GB+ GPU; only the teacher step needs a key (NEBIUS_API_KEY for Nebius Token
# Factory). No row comes from NVIDIA's trial API, whose terms allow internal testing and evaluation only.
# A step whose output file already exists is skipped: put the published sample files in <out_dir> to rebuild the
# rows without a GPU or a key. Sampling is not bit-reproducible across GPUs; selection, mixing and checks are.
set -euo pipefail
o=${1:?usage: bash glimmer_ci/make_data.sh <out_dir>}
py=${PYTHON:-python}
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$o"
model=mistralai/Ministral-3-8B-Instruct-2512-BF16

# Train items (generator seed 7) and the context-distillation hint (stripped again from every training row).
[ -f "$o/train.jsonl" ] || $py -m glimmer_ci.generate --split train --seed 7 --n 3000 --out "$o/train.jsonl"
$py -m glimmer_ci.distill hint --items "$o/train.jsonl" --out "$o/train_hint.jsonl"

# Student samples: 4 hinted and 2 plain seeds at T 1.0.
common="--backend vllm --model $model --mistral-format --temperature 1.0 --top-p 0.95 --top-k -1 --max-tokens 1024 --max-model-len 16384"
[ -f "$o/hint_s3.jsonl" ] || $py -m glimmer_ci.backends $common --items "$o/train_hint.jsonl" \
  --out "$o/hint_s{seed}.jsonl" --sampling-seeds 0,1,2,3
[ -f "$o/plain_s101.jsonl" ] || $py -m glimmer_ci.backends $common --items "$o/train.jsonl" \
  --out "$o/plain_s{seed}.jsonl" --sampling-seeds 100,101

# Residue: items with no clean hinted sample go to the teacher, hinted, one seed:
# Kimi-K3.1-Pro on Nebius Token Factory (4,096 tokens: it reasons first).
$py -m glimmer_ci.distill residue --items "$o/train.jsonl" --hinted-responses \
  --responses "$o/hint_s0.jsonl" --responses "$o/hint_s1.jsonl" --responses "$o/hint_s2.jsonl" \
  --responses "$o/hint_s3.jsonl" --out "$o/residue.jsonl"
$py -m glimmer_ci.distill hint --items "$o/residue.jsonl" --out "$o/residue_hint.jsonl"
if [ ! -f "$o/teacher_kimi_s0.jsonl" ]; then
  [ -n "${NEBIUS_API_KEY:-}" ] || { echo "teacher step needs NEBIUS_API_KEY (or the published teacher_kimi_s0.jsonl in $o)" >&2; exit 2; }
  $py -m glimmer_ci.backends --backend openai --items "$o/residue_hint.jsonl" --out "$o/teacher_kimi_s0.jsonl" \
    --model moonshotai/Kimi-K3.1-Pro --base-url https://api.tokenfactory.nebius.com/v1 \
    --api-key-env NEBIUS_API_KEY --max-workers 6 --sampling-seed 0 --temperature 0.7 --top-p 0.95 --max-tokens 4096
fi

# Selection: one clean sample with no unsupported specifics (placeholders, identifier fragments, times, dates or
# numbers the prompt does not state, a next-week day moved to this week) is kept, preferring one that shares no ALLOWED
# fact, then one without a wording defect; ties go by file order (hinted base, Kimi, then plain). The plain samples'
# failures are the DPO rejected side.
$py -m glimmer_ci.distill select --items "$o/train.jsonl" \
  --hinted-file "$o/hint_s0.jsonl" --hinted-file "$o/hint_s1.jsonl" --hinted-file "$o/hint_s2.jsonl" \
  --hinted-file "$o/hint_s3.jsonl" --hinted-file "$o/teacher_kimi_s0.jsonl" \
  --responses "$o/plain_s100.jsonl" --responses "$o/plain_s101.jsonl" \
  --rejected-responses "$o/plain_s100.jsonl" --rejected-responses "$o/plain_s101.jsonl" \
  --out-sft "$o/sft_rows.jsonl" --out-dpo "$o/dpo.jsonl" --report "$o/select_report.json"

# Replay rows: the base model's own replies to 600 UltraChat prompts under its default system prompt.
# datasets 5.0 streaming can abort at interpreter exit after the file is complete: accept it when all 20,000 are there.
[ -f "$o/ultrachat_prompts.jsonl" ] || $py -m glimmer_ci.replay_prompts --out "$o/ultrachat_prompts.jsonl" \
  || [ "$(wc -l < "$o/ultrachat_prompts.jsonl")" = 20000 ]
$py -m glimmer_ci.distill replay-items --source "$o/ultrachat_prompts.jsonl" --n 600 --seed 0 \
  --system-prompt-file glimmer_ci/data/ministral3_default_system_2026-12-02.txt --out "$o/replay_items.jsonl"
[ -f "$o/replay_sys_s0.jsonl" ] || $py -m glimmer_ci.backends --backend vllm --mistral-format \
  --items "$o/replay_items.jsonl" --out "$o/replay_sys_s{seed}.jsonl" --sampling-seeds 0 --model $model \
  --temperature 0.3 --top-p 0.95 --top-k 0 --max-tokens 3200 --max-model-len 8192
$py -m glimmer_ci.distill replay-rows --items "$o/replay_items.jsonl" --responses "$o/replay_sys_s0.jsonl" \
  --out "$o/replay_rows.jsonl"

# Mix (seed 0), then overlap against the held-out (seed 1,000,000) and dev (seed 1,500,000) items.
$py -m glimmer_ci.distill mix --sft "$o/sft_rows.jsonl" --replay "$o/replay_rows.jsonl" --seed 0 --out "$o/sft.jsonl"
$py -m glimmer_ci.generate --split heldout --seed 1000000 --n 600 --out "$o/heldout.jsonl"
$py -m glimmer_ci.generate --split heldout --seed 1500000 --n 300 --out "$o/dev.jsonl"
# The items give the memory-line and request check its lines; the rows add completions and replay to the 13-gram one.
$py -m glimmer_ci.contamination --train "$o/train.jsonl" --train "$o/sft.jsonl" --train "$o/dpo.jsonl" \
  --eval "$o/heldout.jsonl" --eval "$o/dev.jsonl"
sha256sum "$o/sft.jsonl" "$o/dpo.jsonl"
