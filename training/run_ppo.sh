#!/usr/bin/env bash
# PPO with verl (Appendix F.1.2, Table 13). Actor, critic and reference start from the same base model.
#
#   bash training/run_ppo.sh Qwen/Qwen2.5-7B qwen-2.5-7b [extra verl overrides ...]
#
# The paper evaluates the checkpoint with the highest validation reward.
set -euxo pipefail
cd "$(dirname "$0")/.."

model_path=$1
model_name=$2
shift 2
dataset=${DATASET:-bigcodebench}

python -m verl.trainer.main_ppo \
    data.train_files="training/data/$dataset/train.parquet" \
    data.val_files="training/data/$dataset/test.parquet" \
    data.train_batch_size=256 \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    ++data.seed=42 \
    custom_reward_function.path=training/reward.py \
    algorithm.adv_estimator=gae \
    algorithm.use_kl_in_reward=false \
    actor_rollout_ref.model.path="$model_path" \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=false \
    ++actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    critic.model.path="$model_path" \
    critic.model.use_remove_padding=false \
    critic.model.enable_gradient_checkpointing=true \
    ++critic.model.fsdp_config.model_dtype=bf16 \
    critic.model.fsdp_config.param_offload=true \
    critic.model.fsdp_config.optimizer_offload=true \
    critic.optim.lr=1e-5 \
    critic.ppo_micro_batch_size_per_gpu=8 \
    trainer.critic_warmup=0 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=2 \
    trainer.total_epochs=20 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.logger="['console']" \
    trainer.project_name=hmi-ppo \
    trainer.experiment_name="$dataset-ppo-$model_name" \
    trainer.default_local_dir="checkpoints/$dataset-ppo-$model_name" \
    "$@"
