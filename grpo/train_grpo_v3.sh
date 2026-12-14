#!/usr/bin/env bash
# Unified v3 launcher for Gate 1 (val_only), Gate 2 (6-step lr probe), and
# Gate 3 (3-Arm Single-Variable Factorial Ablation: Arm 1 G2', Arm 2 G3'-std, Arm 3 G3').
#
# Preserves EVERY verified veRL 0.7 + Qwen3.5-9B compatibility switch:
#   - NO top_p < 1.0 (248K vocab Triton _topp_sb_* hang safeguard)
#   - ++actor_rollout_ref.actor.checkpoint.save_lora_only=True (268MB/ckpt)
#   - ++actor_rollout_ref.model.override_config.attn_implementation=sdpa
#   - actor_rollout_ref.rollout.load_format=auto
#   - actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
#   - actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable
#   - max_tool_response_length=1024, max_response_length=8192
#   - rollout.n=8, train_batch_size=6, ppo_mini_batch_size=3 (2 updates/step, 45 steps = 90 updates)
#   - 10 tool calls + Turn-11 forced wrap-up (max_assistant_turns=11, max_user_turns=11)

set -xeuo pipefail

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODEL_PATH=${MODEL_PATH:-/root/autodl-tmp/models/aiops-qwen3.5-9b-v9-merged}
TRAIN_FILES=${TRAIN_FILES:-grpo/verl_data/train_v3_clean.jsonl}
VAL_FILES=${VAL_FILES:-grpo/verl_data/val_v3_frozen.jsonl}

export AIOPS_TARGET_HOSTS=${AIOPS_TARGET_HOSTS:-root@127.0.0.1:22}
export AIOPS_MAC_REPO_ROOT=${AIOPS_MAC_REPO_ROOT:-/opt/aiops-agentic-rl-main}
export AIOPS_MAC_AGENT_DIR=${AIOPS_MAC_AGENT_DIR:-/opt/aiops-agentic-rl-main/AIops-agent}
export AIOPS_MAC_PYTHON=${AIOPS_MAC_PYTHON:-/opt/aiops-agentic-rl-main/AIops-agent/.venv/bin/python}
export AIOPS_ENV_MANIFEST=${AIOPS_ENV_MANIFEST:-grpo/verl_data/v3_env_manifest.json}
export AIOPS_TRAINING_MODE=${AIOPS_TRAINING_MODE:-1}
export AIOPS_ROLLOUT_N=${ROLLOUT_N:-8}
export AIOPS_MAX_TOOL_CALLS=${AIOPS_MAX_TOOL_CALLS:-10}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-6}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-3}
ROLLOUT_N=${ROLLOUT_N:-8}
ACTOR_LR=${ACTOR_LR:-6e-6}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-cosine}
NORM_ADV_BY_STD=${NORM_ADV_BY_STD:-False}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-6144}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
MAX_TOOL_RESPONSE_LENGTH=${MAX_TOOL_RESPONSE_LENGTH:-1024}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.30}

MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-11}
MAX_USER_TURNS=${MAX_USER_TURNS:-12}

REWARD_FN_PATH=${REWARD_FN_PATH:-grpo_v2/verl_reward_adapter_v2.py}
REWARD_FN_NAME=${REWARD_FN_NAME:-compute_score_g3}
PROJECT_NAME=${PROJECT_NAME:-aiops-diagnosis-grpo-v3}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-g3_prime_v23}
export AIOPS_RUN_NAME=${AIOPS_RUN_NAME:-${EXPERIMENT_NAME}}

SAVE_FREQ=${SAVE_FREQ:-15}
TEST_FREQ=${TEST_FREQ:-15}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-45}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-20}
VAL_N=${VAL_N:-8}
VAL_TEMP=${VAL_TEMP:-0.7}

# Ensure custom aiops_tool_agent loop is registered in the driver + Ray worker startup via sitecustomize/import
python3 -m grpo.launch_v3_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD} \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.use_shm=True \
    ++actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
    actor_rollout_ref.actor.optim.lr_scheduler_type=${LR_SCHEDULER_TYPE} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    ++actor_rollout_ref.actor.checkpoint.save_lora_only=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.agent.default_agent_loop=aiops_tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_ASSISTANT_TURNS} \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=${MAX_USER_TURNS} \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=${MAX_TOOL_RESPONSE_LENGTH} \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=verl_adapter/tool_config_v3.yaml \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=disable \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMP} \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    reward.custom_reward_function.path="${REWARD_FN_PATH}" \
    reward.custom_reward_function.name="${REWARD_FN_NAME}" \
    reward.num_workers=1 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    'trainer.logger=["console"]' \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    trainer.max_actor_ckpt_to_keep=4 \
    "$@"
