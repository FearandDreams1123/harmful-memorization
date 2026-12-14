#!/usr/bin/env bash
# Supervised fine-tuning with verl (Appendix F.1.1, Table 12).
#
#   bash training/run_sft.sh Qwen/Qwen2.5-7B qwen-2.5-7b [extra verl overrides ...]
#
# One checkpoint is saved per epoch. The paper evaluates the checkpoint right before validation loss starts to rise
# and the last one; the learning rate was tuned between 5e-6 and 1e-5 (LR=...).
set -euxo pipefail
cd "$(dirname "$0")/.."

model_path=$1
model_name=$2
shift 2
dataset=${DATASET:-bigcodebench}
batch_size=64
num_tasks=$(python -c "import pandas; print(len(pandas.read_parquet('training/data/$dataset/train.parquet')))")
steps_per_epoch=$((num_tasks / batch_size))   # verl drops the last incomplete batch

# data.max_length bounds prompt + solution; verl's SFT trainer has no separate prompt limit.
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m verl.trainer.fsdp_sft_trainer \
    data.train_files="training/data/$dataset/train.parquet" \
    data.val_files="training/data/$dataset/test.parquet" \
    data.custom_cls.path=training/sft_dataset.py \
    data.custom_cls.name=CodeSFTDataset \
    data.prompt_key=extra_info \
    data.prompt_dict_keys="['question']" \
    data.response_key=extra_info \
    data.response_dict_keys="['answer']" \
    data.max_length=2048 \
    data.train_batch_size=$batch_size \
    data.micro_batch_size_per_gpu=8 \
    optim.lr="${LR:-1e-5}" \
    model.partial_pretrain="$model_path" \
    model.fsdp_config.model_dtype=bf16 \
    model.fsdp_config.offload_params=true \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true \
    trainer.total_epochs=20 \
    trainer.save_freq=$steps_per_epoch \
    trainer.test_freq=$steps_per_epoch \
    trainer.seed=42 \
    trainer.logger="['console']" \
    trainer.default_hdfs_dir=null \
    trainer.project_name=hmi-sft \
    trainer.experiment_name="$dataset-sft-$model_name" \
    trainer.default_local_dir="checkpoints/$dataset-sft-$model_name" \
    "$@"
