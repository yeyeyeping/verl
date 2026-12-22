#!/usr/bin/env bash
# MiniMax M3 VL, 4 x 8 Ascend NPUs. Run once on the existing Ray head.
# MODEL_PATH=/shared/m3 DATA_DIR=/shared/geo3k bash examples/grpo_trainer/run_minimax_m3_veomni_lora.sh
# Append --cfg job --resolve to inspect the job without starting training.
set -euo pipefail

# Reuse the full-parameter recipe's R3, NPU kernels, prefetch, optimizer offload
# and TP8 x DP4 rollout. One replica occupies all four nodes.
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_minimax_m3_veomni.sh"
exec bash "$base" \
    trainer.nnodes=4 \
    trainer.experiment_name=minimax_m3_veomni_lora_r3_32p \
    "trainer.total_training_steps=${TOTAL_STEPS:-200}" \
    trainer.test_freq=5 \
    algorithm.filter_groups.enable=False \
    data.gen_batch_size=null \
    data.train_batch_size=32 \
    data.max_prompt_length=2048 \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora.merge=True \
    +actor_rollout_ref.model.lora.forward_mode=merged \
    +actor_rollout_ref.model.lora.preserve_frozen_dtype=True \
    'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
    "actor_rollout_ref.model.exclude_modules='.*[.](vision_tower|indexer)[.].*'" \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.veomni.fsdp_size=32 \
    actor_rollout_ref.actor.veomni.expert_parallel_size=32 \
    actor_rollout_ref.actor.veomni.enable_reentrant=False \
    actor_rollout_ref.actor.veomni.low_precision_reduce_scatter_comm=False \
    actor_rollout_ref.ref.veomni.fsdp_size=32 \
    actor_rollout_ref.ref.veomni.ulysses_parallel_size=1 \
    actor_rollout_ref.ref.veomni.expert_parallel_size=32 \
    actor_rollout_ref.ref.veomni.minimax_sparse_attention_implementation=torch_npu \
    actor_rollout_ref.ref.veomni.rms_norm_implementation=torch_npu \
    actor_rollout_ref.ref.veomni.param_offload=True \
    actor_rollout_ref.rollout.max_model_len=4096 \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.disable_log_stats=False \
    "$@"
