#!/usr/bin/env bash
# Generate and evaluate every model of the main experiments (Sections 5.1-5.3), then print the paper's tables.
#
#   bash scripts/run_paper_experiments.sh [qwen-instruct|qwen-coder|llama ...]      (default: all three)
#
# BATCH_SIZE and TENSOR_PARALLEL are passed on to generate_solutions.py.
set -euo pipefail
cd "$(dirname "$0")/.."

groups=("$@")
if [ ${#groups[@]} -eq 0 ]; then groups=(qwen-instruct qwen-coder llama); fi

for group in "${groups[@]}"; do
  variants=(original code_rewriting)
  if [ "$group" = qwen-instruct ]; then variants+=(paraphrase); fi   # rewording control, Appendix D
  models=$(python -c "from hmi import models as m; print(*{'qwen-instruct': m.QWEN_INSTRUCT, 'qwen-coder': m.QWEN_CODER, 'llama': m.LLAMA}['$group'])")

  for dataset in mbppplus bigcodebench; do
    for model in $models; do
      for variant in "${variants[@]}"; do
        python scripts/generate_solutions.py --model "$model" --dataset "$dataset" --variant "$variant" \
          --batch-size "${BATCH_SIZE:-8}" --tensor-parallel "${TENSOR_PARALLEL:-1}"
      done
      python scripts/evaluate.py --model "$model" --dataset "$dataset" --variants "${variants[@]}"
    done

    report() { echo; echo "== $group / $dataset $*"; python scripts/compute_hmi.py --models "$group" --dataset "$dataset" "$@"; }
    report
    if [ "$group" != llama ]; then
      report --by-type
      report --ablation similarity
      report --ablation weights
    fi
    if [ "$group" = qwen-instruct ]; then report --rewording; fi
  done
done
