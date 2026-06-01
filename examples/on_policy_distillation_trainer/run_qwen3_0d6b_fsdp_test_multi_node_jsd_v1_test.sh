#!/usr/bin/env bash
# On-policy distillation | text | vLLM rollout | FSDP training | NVIDIA GPUs

set -xeuo pipefail

export NODE_RANK=${NODE_RANK:-0}

export CUDA_DEVICE_MAX_CONNECTIONS=1

MY_HOME=/gpu-nas/experiment_workspace/wangjingye/verl
MLP_TASK_ID=$1

export VLLM_USE_V1=1
export HYDRA_FULL_ERROR=1
export RUNTIME_ENV="/gpu-nas/experiment_workspace/wangjingye/verl/verl/trainer/runtime_env_for_opd.yaml"

# ---- user-adjustable ----
STUDENT_MODEL=${STUDENT_MODEL:-/gpu-nas/share_models/qwen_models/Qwen3-0.6B}
TEACHER_MODEL=${TEACHER_MODEL:-/gpu-nas/experiment_workspace/wangjingye/automated_inspection_train_model/rlhf_wjy_qwen3dense32b_dist_automated_inspection_250708_for_nas_device8_mbs1_gbs16_tp8pp4_re12_fp8/ckpt/hf_model}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-2}
TEACHER_WORLD_SIZE=${TEACHER_WORLD_SIZE:-2}

distillation_loss_mode=${DISTILLATION_LOSS_MODE:-jsd_topk}
jsd_beta_t=${JSD_BETA_T:-0.5}
use_policy_gradient=${USE_POLICY_GRADIENT:-False}
distillation_topk=${DISTILLATION_TOPK:-64}

train_batch_size=${TRAIN_BATCH_SIZE:-8}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-$((1024 * 6))}
max_response_length=${MAX_RESPONSE_LENGTH:-$((1024 * 8))}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((1024 * 14))}

actor_lr=${ACTOR_LR:-1e-6}

actor_tp=${ACTOR_TP:-1}
actor_pp=${ACTOR_PP:-2}

rollout_tp=${ROLLOUT_TP:-2}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL:-0.8}
teacher_tp=${TEACHER_TP:-2}
teacher_gpu_mem_util=${TEACHER_GPU_MEM_UTIL:-0.8}

total_epochs=${TOTAL_EPOCHS:-3}
save_freq=${SAVE_FREQ:-80}
test_freq=${TEST_FREQ:-20}

project_name=${PROJECT_NAME:-verl_distill_ai}
experiment_name=${EXPERIMENT_NAME:-qwen3_0d6b_from_qwen3_32b_vllm_FSDP_260522_GKD_JSD_topk64_test}
# ---- end user-adjustable ----

# gsm8k_train=$HOME/data/gsm8k/train.parquet
# gsm8k_test=$HOME/data/gsm8k/test.parquet
# math_train=$HOME/data/math/train.parquet
# math_test=$HOME/data/math/test.parquet

# train_files="['$gsm8k_train', '$math_train']"
# val_files="['$gsm8k_test', '$math_test']"


# DATA_DIR="${MY_HOME}/data/automated_inspection_250724_for_dapo_all"
# train_files="['$DATA_DIR/train_data/helpfulness_train.parquet', '$DATA_DIR/train_data/logicality_train.parquet', '$DATA_DIR/train_data/upstream_train.parquet']"
# val_files="['$DATA_DIR/test_data/helpfulness_test.parquet', '$DATA_DIR/test_data/logicality_test.parquet', '$DATA_DIR/test_data/upstream_test.parquet']"

DATA_DIR="${MY_HOME}/data/automated_inspection_250724_for_dapo"
train_files="['$DATA_DIR/train.parquet']"
val_files="['$DATA_DIR/test.parquet']"

max_num_tokens=$(( max_prompt_length + max_response_length + 1 ))
########################### parameter arrays ###########################

# Algorithm
# temperature=1.0
top_p=0.9
# top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_temperature=0.01
val_top_p=0.8
val_top_k=5


DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$train_files"
    data.val_files="$val_files"
    data.train_batch_size="${train_batch_size}"
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.prompt_key=messages
    custom_reward_function.path=${MY_HOME}/custom_reward/automated_inspection_rule_reward_v5_for_jsd.py
    custom_reward_function.name=ai_compute_score
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_MODEL"
    actor_rollout_ref.model.use_remove_padding=True
)

ACTOR=(
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem_util}
    actor_rollout_ref.rollout.n=1
    actor_rollout_ref.rollout.max_model_len=${max_num_tokens}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ppo_max_token_len_per_gpu}
    actor_rollout_ref.rollout.top_p=${top_p}
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature}
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p}
    actor_rollout_ref.rollout.val_kwargs.top_k=${val_top_k}
)


# RAY ENV
export TENSORBOARD_DIR=${MY_HOME}/tensorboard_log/${MLP_TASK_ID}
RUNTIME_JSON=$(cat <<EOF
{
  "working_dir": "./",
  "excludes": ["/.git/"],
  "env_vars": {
    "TENSORBOARD_DIR": "$TENSORBOARD_DIR",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
    "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
    "VLLM_USE_V1": "1",
    "HYDRA_FULL_ERROR": "1"
  }
}
EOF
)

# LOG
LOG_DIR=${MY_HOME}/log/${project_name}/${experiment_name}
mkdir -p $LOG_DIR

# CKPTS_DIR
CKPTS_DIR=${MY_HOME}/ckpts/${project_name}/${experiment_name}


TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console","tensorboard"]'
    trainer.project_name=${project_name}
    trainer.experiment_name=${experiment_name}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.val_before_train=True
    trainer.save_freq=${save_freq}
    trainer.test_freq=${test_freq}
    trainer.total_epochs=${total_epochs}
    trainer.default_local_dir=${CKPTS_DIR}
)

EXTRA=(
    distillation.enabled=True
    distillation.n_gpus_per_node=${TEACHER_WORLD_SIZE}
    distillation.nnodes=${NNODES}
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${teacher_tp}
    distillation.teacher_models.teacher_model.inference.name=vllm
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=${teacher_gpu_mem_util}
    distillation.teacher_models.teacher_model.inference.max_model_len=${max_num_tokens}
    distillation.distillation_loss.loss_mode=${distillation_loss_mode}
    distillation.distillation_loss.topk=${distillation_topk}
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient=${use_policy_gradient}
    distillation.distillation_loss.loss_max_clamp=10.0
    distillation.distillation_loss.log_prob_min_clamp=-10.0
    +distillation.distillation_loss.jsd_beta_t=${jsd_beta_t}
)

########################### launch ###########################
ray job submit --runtime-env-json="$RUNTIME_JSON" \
    -- python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" >&1 | tee -a $LOG_DIR/${NODE_RANK}_stdout.log
