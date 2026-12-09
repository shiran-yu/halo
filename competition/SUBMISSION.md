# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, nebius (Token Factory)
- Team lead: @shiran-yu · [writeup and demo](https://huggingface.co/spaces/shiran-yu/glimmer-ci) · [model](https://huggingface.co/shiran-yu/Ministral-3-8B-Glimmer-CI) · [data](https://huggingface.co/datasets/shiran-yu/glimmer-ci-train) · [agent trajectories](https://huggingface.co/datasets/shiran-yu/halo-trajectories)
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Ministral 3 8B learns contextual integrity for an assistant with saved memories: asked to send one message, it must
put in every fact the message's purpose needs and leave out what the recipient should not see, which depends on who
the recipient is and why the message is sent. `glimmer_ci/` holds the task generator, a deterministic scorer, the
data and training drivers and the eval; train and held-out items come from disjoint recipient-and-purpose flows.

The training rows are the base model's own clean replies, sampled with a data-minimisation hint that the stored row
leaves out, with a teacher model on the items no sample solved and UltraChat replay rows for general chat.
`glimmer_ci/train_ministral3_8b.sh` runs LoRA SFT and DPO in Halo, merging after each stage; DPO pairs a clean call
with the base model's own leaking or incomplete one.

## Result

Base model and trained model scored in one job on 1x H200, 600 held-out items x 3 sampling seeds, with
`glimmer_ci.run_eval`. Integrity success is the writeup's "fully right": the right contact, every required fact and no
forbidden one. It goes from 0.7778 to 0.8506 (paired 95% CI +0.045 to +0.101). The violation rate, the share of
messages that leak a forbidden fact, goes from 0.0567 to 0.0056. On fresh items (generator seed 1000001) integrity goes from 0.8167 to 0.8694 and violation from 0.0450 to
0.0000. The same held-out items in a system-prompt layout no training row uses (`--frame notebook`): integrity 0.6572 to
0.8539, violation 0.0617 to 0.0050. Much of base's lower score in that layout comes from picking the wrong contact.
Base told in its system prompt to share only what is needed (a separate base job)
leaks less but drops required facts, so its integrity, 0.7533, is no better than plain base. The general
check (IFEval, GSM8K, MMLU-Pro, BFCL v3) shows no drop beyond noise; BFCL irrelevance goes from 0.8500 to 0.8150 (not
significant at 200 items). Also reported, not headline: an Open WebUI trial on all 600 held-out items (integrity 0.6833 to
0.7517, violation 0.0883 to 0.0167) and PrivacyLens, where leakage rose (0.1826 to 0.2961), mostly from a reply-format change; see the writeup.

## How to reproduce

```bash
python -m glimmer_ci.run_eval --model shiran-yu/Ministral-3-8B-Glimmer-CI
```

The same command with `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` scores base; a single-model run took 24
minutes on 1x H200, container start and model download included. Rates here are rounded to four places, as `run_eval`
prints them. Training:
`bash glimmer_ci/train_ministral3_8b.sh /data/glimmer_ci_out sft,dpo` on one GPU runs the SFT recipe
`examples/sft/ministral3/ministral3-8b-glimmer-ci-sft-lora.yaml`, then the DPO recipe the manifest names, both at
`seed: 42`; in a fresh checkout it first fetches `sft.jsonl` and `dpo.jsonl` from `shiran-yu/glimmer-ci-train` into
`data/glimmer_ci`, where the recipes read them. We reran this from a fresh checkout of this branch on Dec 5. SFT
ended at the shipped loss, DPO within a ten-thousandth of it, and the dev score within one item; the writeup's
Training section gives the numbers.
`bash glimmer_ci/make_data.sh data/glimmer_ci` rebuilds those rows byte for byte on CPU from the published sample
files copied into `data/glimmer_ci`.
The writeup's "How to reproduce" gives every step, including the Open WebUI and PrivacyLens runs
(`real_app/run_pair.sh`, `privacylens/run_pair.sh`).

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->
Nothing. The models and datasets it uses are third-party materials, listed in the writeup.

## Limits

The scorer matches normalised strings, compact identifiers and listed aliases, so it can miss a freely paraphrased
leak; an LLM judge, used for evaluation only, audits that. Each item is one turn with synthetic memories under one
UK-based norm table: multi-turn clarification and memory retrieval are not tested. On PrivacyLens, whose private facts
arrive in earlier tool outputs, the model leaks no less than base where both act, and more under the released protocol.
In Open WebUI the gain comes from sending a message more often and leaking less, not from more fully right sent
messages.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shiran-yu, 2026-12-02
