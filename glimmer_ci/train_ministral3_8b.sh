#!/bin/bash
# Glimmer-CI on Ministral 3 8B, one GPU, in the Halo image, from the checkout root:
#   bash glimmer_ci/train_ministral3_8b.sh <out_dir> <stages>
# stages: sft, sft,dpo, sft,grpo, sft,dpo,grpo, sft,dpo,dpo2 or sft,dpo,grpo2 (default sft,dpo). Each stage trains
# a LoRA on the previous stage's merged model and merges its final checkpoint into <out_dir>/<stage>-merged; a stage
# whose merged model already exists is skipped, so a later call can add a stage. The last merged model is the result.
# Recipes default to examples/ (they read data/glimmer_ci/{sft,dpo}.jsonl in the checkout, report_to none);
# SFT_RECIPE, DPO_RECIPE, GRPO_RECIPE, DPO2_RECIPE and GRPO2_RECIPE override them for dev runs on local rows.
# <out_dir> must sit outside the checkout on a large disk (~17 GB per merged model plus adapters).
set -euo pipefail
out=${1:?usage: bash glimmer_ci/train_ministral3_8b.sh <out_dir> <stages>}
stages=${2:-sft,dpo}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
sft_recipe=${SFT_RECIPE:-examples/sft/ministral3/ministral3-8b-glimmer-ci-sft-lora.yaml}
dpo_recipe=${DPO_RECIPE:-examples/preference/ministral3/ministral3-8b-glimmer-ci-dpo-lora.yaml}
grpo_recipe=${GRPO_RECIPE:-examples/grpo/offline/ministral3/ministral3-8b-glimmer-ci-offline-grpo-lora.yaml}
dpo2_recipe=${DPO2_RECIPE:-examples/preference/ministral3/ministral3-8b-glimmer-ci-dpo-lora.yaml}
grpo2_recipe=${GRPO2_RECIPE:-examples/grpo/offline/ministral3/ministral3-8b-glimmer-ci-offline-grpo-lora.yaml}
mkdir -p "$out"
case "$(realpath "$out")/" in "$(realpath .)"/*) echo "out_dir must be outside the checkout" >&2; exit 2;; esac
# A fresh checkout holds no rows: the default recipes then read the published ones.
if [ -z "${SFT_RECIPE:-}${DPO_RECIPE:-}" ] && { [ ! -f data/glimmer_ci/sft.jsonl ] || [ ! -f data/glimmer_ci/dpo.jsonl ]; }; then
  # Pinned to the commit holding the shipped rows (sft.jsonl sha256 21709794..., dpo.jsonl a902f6e5...).
  hf download shiran-yu/glimmer-ci-train sft.jsonl dpo.jsonl --repo-type dataset --local-dir data/glimmer_ci \
    --revision f0da72ce39a3fcf5d5ad87caedca83f240c00615
fi

# Halo saves only checkpoint-<step> (trainer_state.json last); the merge takes the final one of a finished run.
final_checkpoint() {
  local ck
  ck=$1/checkpoint-$(ls -d "$1"/checkpoint-* | sed 's/.*checkpoint-//' | sort -n | tail -1)
  python -c 'import json, sys; s = json.load(open(sys.argv[1])); sys.exit(s["global_step"] != s["max_steps"])' \
    "$ck/trainer_state.json" || { echo "$ck is not the last step of a finished run" >&2; return 3; }
  echo "$ck"
}

IFS=, read -ra list <<< "$stages"
case ",$stages," in
  ,sft,|,sft,dpo,|,sft,grpo,|,sft,dpo,grpo,|,sft,dpo,dpo2,|,sft,dpo,grpo2,) ;;
  *) echo "stages must be sft, sft,dpo, sft,grpo, sft,dpo,grpo, sft,dpo,dpo2 or sft,dpo,grpo2, got: $stages" >&2; exit 2;;
esac
model=""
for stage in "${list[@]}"; do
  case $stage in
    sft) script=scripts/training/sft.py; recipe=$sft_recipe;;
    dpo) script=scripts/training/preference/dpo.py; recipe=$dpo_recipe;;
    grpo) script=scripts/training/grpo/offline.py; recipe=$grpo_recipe;;
    dpo2) script=scripts/training/preference/dpo.py; recipe=$dpo2_recipe;;
    grpo2) script=scripts/training/grpo/offline.py; recipe=$grpo2_recipe;;
  esac
  # Stamp beside $out/$stage (Halo refuses a non-empty fresh output_dir); merge via .tmp so a killed merge leaves no config.json.
  rsha=$(sha256sum < "$recipe")
  stamp="parent=${model:-base} recipe=${rsha:0:16}"
  stamp_file=$out/$stage.stamp
  cks=("$out/$stage"/checkpoint-*)
  if [ -f "$out/$stage-merged/config.json" ] || [ -e "${cks[0]}" ]; then
    if [ ! -f "$stamp_file" ] || [ "$(cat "$stamp_file")" != "$stamp" ]; then
      echo "$stage: trained from a different parent or recipe; use a new out_dir (tag)" >&2
      exit 4
    fi
  fi
  if [ ! -f "$out/$stage-merged/config.json" ]; then
    over=()
    [ "$stage" = sft ] || over+=(--model_name_or_path="$model")
    if [ -e "${cks[0]}" ]; then
      over+=(--resume_from_checkpoint=true)
    else
      printf '%s\n' "$stamp" > "$stamp_file"
    fi
    # A finished run only needs its merge: resuming it trains one step past max_steps.
    if ! ck=$(final_checkpoint "$out/$stage" 2>/dev/null); then
      python "$script" "$recipe" --output_dir="$out/$stage" "${over[@]}"
      ck=$(final_checkpoint "$out/$stage")
    fi
    rm -rf "$out/$stage-merged.tmp"
    python scripts/after_training/merge_peft_adapters.py --adapter_dir "$ck" --output_dir "$out/$stage-merged.tmp"
    rm -rf "$out/$stage-merged"
    mv "$out/$stage-merged.tmp" "$out/$stage-merged"
  fi
  model=$out/$stage-merged
done
echo "final model: $model"
