# SFT and PPO case studies

Section 3.2, Section 5.4, Appendices E and F. Both methods start independently from the same base model
(Qwen-2.5-7B, Qwen-2.5-Coder-7B, Llama-3.1-8B), train on the BigCodeBench **training** split, and are evaluated on the
**test** split. We use [verl](https://github.com/volcengine/verl) 0.5 on two GPUs; no changes to verl are needed.

```bash
pip install -e ".[full]" -r requirements-bigcodebench.txt    # the PPO reward runs the BigCodeBench tests
pip install verl==0.5.0

python training/prepare_data.py --dataset bigcodebench
bash training/run_sft.sh Qwen/Qwen2.5-7B qwen-2.5-7b          # Table 12
bash training/run_ppo.sh Qwen/Qwen2.5-7B qwen-2.5-7b          # Table 13
```

Merge a checkpoint and evaluate it like any other model:

```bash
bash training/merge_checkpoint.sh checkpoints/bigcodebench-sft-qwen-2.5-7b/global_step_<N> merged/sft-7b

for variant in original code_rewriting; do
  python scripts/generate_solutions.py --model sft-7b --model-path merged/sft-7b \
    --dataset bigcodebench --split test --variant $variant
done
python scripts/evaluate.py --model sft-7b --dataset bigcodebench --split test
python scripts/compute_hmi.py --models qwen-2.5-7b sft-7b --dataset bigcodebench --split test
```

**Checkpoint selection.** SFT: the epoch right before validation loss starts to rise (`<model>-SFT`), and the last epoch
(`<model>-SFT-overfit`). PPO: the checkpoint with the highest validation reward (`<model>-PPO`).

| File | Purpose |
|---|---|
| `prepare_data.py` | Exports the tasks to parquet |
| `sft_dataset.py` | Applies the prompt template of Appendix F in verl's SFT trainer |
| `reward.py` | Binary reward: 1 if all unit tests pass, else 0 |
| `run_sft.sh`, `run_ppo.sh` | Launch scripts with the paper's hyperparameters |
| `merge_checkpoint.sh` | Converts a sharded checkpoint to Hugging Face format |
