# Evaluating Harmful Memorization in LLM Code Generation

Code and data for the paper **Evaluating Harmful Memorization in LLM Code Generation** (Findings of EMNLP 2026).

Lizhe Zhang\*, Wentao Chen\*, Li Zhong, Letian Peng, Zilong Wang, Jingbo Shang (University of California, San Diego)

A model memorizes *harmfully* when it solves a coding task, but fails a semantically rewritten version of it while still
producing code close to the original solution. This repository contains:

* **Code rewriting**: a pipeline that changes one core logic element of a reference solution and regenerates the prompt
  and unit tests, together with the rewritten versions of MBPP+ (378 tasks) and BigCodeBench (1140 tasks).
* **Harmful Memorization Index (HMI)**: the similarity to the original solution times the relative accuracy drop.

```
S_i   = (AST_i + Edit_i) / 2                      similarity of the answer to the ORIGINAL reference solution
RAD   = max(0, 1 - Acc(T_rew) / Acc(T_ori))       relative accuracy drop
HMI   = mean(S_i) * RAD                           corpus level
iHMI  = mean(S_k * Drop_k) over tasks solved in their original form      instance level
```

RAD and HMI are reported only if the model solves at least 10% and at least 50 of the original tasks. HMI describes
behavior; it is not evidence that a task was in the training data. Read it together with the original-task accuracy.

## Installation

Python 3.11 is recommended.

```bash
# Only compute HMI from existing solutions and results
pip install -e .

# Everything: generation, execution (including the libraries used by BigCodeBench tasks) and rewriting
pip install -e ".[full]" -r requirements-bigcodebench.txt
```

> **Warning**: `scripts/evaluate.py` and `scripts/rewrite_tasks.py` execute model-generated code. Run them in a container.

## Data

`data/<benchmark>/<variant>_<split>.jsonl`, with the fields `task_id, prompt, solution, test, entry_point`:

| Variant | Paper | Description |
|---|---|---|
| `original` | T_ori | Benchmark task |
| `code_rewriting` | T_rew | Semantics-altering rewrite with its own solution and unit tests |
| `paraphrase` | T_para | Semantics-preserving rewording (control, Appendix D); solution and tests are unchanged |

The splits contain 302 train / 76 test tasks (MBPP+) and 912 / 228 tasks (BigCodeBench). `logic_change_types.json` maps
each task to one of the nine logic change types (Table 1).

## Evaluating a model

```bash
MODEL=qwen-2.5-7b-instruct; DATASET=mbppplus

# 1. Greedy solutions for the original and the rewritten tasks (vLLM)
python scripts/generate_solutions.py --model $MODEL --dataset $DATASET --variant original
python scripts/generate_solutions.py --model $MODEL --dataset $DATASET --variant code_rewriting

# 2. Unit tests
python scripts/evaluate.py --model $MODEL --dataset $DATASET

# 3. Accuracy, similarity, RAD, HMI, iHMI
python scripts/compute_hmi.py --models $MODEL --dataset $DATASET
```

The paper's models are listed in [`hmi/models.py`](hmi/models.py). For any other model or local checkpoint, pass a name
of your choice and `--model-path <HF id or directory>`. Llama-3.1-70B and Llama-4 are queried through OpenRouter and
need `OPENROUTER_API_KEY`.

## Reproducing the paper

`bash scripts/run_paper_experiments.sh` generates, evaluates and reports everything in Sections 5.1-5.3. Once solutions
and results exist, the individual tables come from `compute_hmi.py --dataset <benchmark>`:

| Paper | Options |
|---|---|
| Figure 2 | `--models qwen-instruct qwen-coder` |
| Tables 2, 3 (HMI per logic change type) | `--models qwen-instruct qwen-coder --by-type` |
| Tables 15, 16 (RAD per type) | `--models qwen-instruct qwen-coder --by-type rad` |
| Table 4 | `--models llama` |
| Figure 3 (similarity functions) | `--models qwen-instruct qwen-coder --ablation similarity [--embedding-model ...]` |
| Figure 4 (AST/edit weights) | `--models qwen-instruct qwen-coder --ablation weights` |
| Tables 7, 8 (rewording control) | `--models qwen-instruct --rewording` (evaluate with `--variants original code_rewriting paraphrase`) |
| Figure 5, Tables 5, 9 | `--split test --models <base> <sft> <ppo>`; see [training/](training/README.md) |

### Implementation notes

* Edit similarity is the Levenshtein similarity of the AST-normalized source **strings**; this is the setting behind all
  reported numbers. `--edit-unit token` computes it over code tokens, which lowers HMI slightly but keeps the trends.
* AST similarity is `PythonASTSimilarity` from [continuous-eval](https://github.com/relari-ai/continuous-eval); answers
  that do not parse count as 0.
* Some BigCodeBench tests depend on time, randomness or the network, so accuracies can differ by a few tasks per run.
* The 1-3-gram, Jaccard, MinHash and embedding variants (Figure 3) are re-implementations. They follow the trends of the
  figure but not its exact values.
* Four rewritten BigCodeBench tasks (289, 417, 418, 419) have no valid unit tests (`"test": "None"`) and always count as
  failed. The current pipeline rejects such rewrites.

## Rewriting tasks

Needs `OPENAI_API_KEY`. Prompts are in [`hmi/rewriting/prompts.py`](hmi/rewriting/prompts.py) (Appendix A).

```bash
python scripts/rewrite_tasks.py --dataset mbppplus --split test --variant code_rewriting --out data_new
python scripts/rewrite_tasks.py --dataset mbppplus --split test --variant paraphrase --out data_new
python scripts/classify_logic_changes.py --dataset mbppplus --out data_new/mbppplus/logic_change_types.json
python scripts/evaluate.py --gold --dataset mbppplus --variants code_rewriting    # rewritten solutions pass their tests
```

A rewrite is kept only if the LLM judge accepts it (prompt-solution consistency, comparable difficulty) and its solution
passes its unit tests; otherwise the reason is sent back to the model for another attempt. Set `HMI_DATA_DIR=data_new` to
evaluate on newly generated tasks.

## Repository structure

```
data/                 original, rewritten and reworded tasks; logic change types
hmi/
  benchmarks.py       loading tasks, solutions and results
  similarity.py       AST and edit similarity (Eq. 3), ablation variants
  metrics.py          RAD, HMI, iHMI and the competence threshold (Eqs. 4-8)
  models.py           evaluated models
  generation/         prompt template, vLLM and API inference
  execution/          unit test execution
  rewriting/          rewriting pipeline, judge, unit test construction, logic change types
scripts/              command line entry points
training/             SFT and PPO with verl
tests/                unit tests (pytest)
```

## Citation

```bibtex
@inproceedings{zhang2026harmful,
  title     = {Evaluating Harmful Memorization in {LLM} Code Generation},
  author    = {Zhang, Lizhe and Chen, Wentao and Zhong, Li and Peng, Letian and Wang, Zilong and Shang, Jingbo},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). The task data is derived from MBPP+ and BigCodeBench; see
[NOTICE](NOTICE) for their licenses and that of the adapted HumanEval test runner.
