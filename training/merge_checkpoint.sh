#!/usr/bin/env bash
# Merge a sharded verl checkpoint into a Hugging Face model that scripts/generate_solutions.py can load.
#
#   bash training/merge_checkpoint.sh checkpoints/bigcodebench-sft-qwen-2.5-7b/global_step_28 merged/sft-7b
#   bash training/merge_checkpoint.sh checkpoints/bigcodebench-ppo-qwen-2.5-7b/global_step_40/actor merged/ppo-7b
set -euo pipefail
python -m verl.model_merger merge --backend fsdp --local_dir "$1" --target_dir "$2"
