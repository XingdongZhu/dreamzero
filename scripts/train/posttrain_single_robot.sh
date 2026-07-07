#!/bin/bash
# Post-train one robot on a single LeRobot v2.1 task dataset.
#
# Flow:
#   1. DATASET_PATH (lerobot v2.1) -> convert_lerobot_to_gear.py
#   2. write runtime inventory YAML for this one dataset path
#   3. launch training from your co-train checkpoint via pretrained_model_path
#
# Usage:
#   DATASET_PATH=/workspace2/datasets/lerobotv21/fr3/xxx \
#   bash scripts/train/posttrain_single_robot.sh
#
# ROBOT is optional: when unset, robot tag is read from DATASET_PATH/meta/info.json
# (field robot_type) and matched to MODALITY/ + training embodiment tag.
#
# All env vars below are forwarded to scripts/train/posttrain_inventory_training_a800.sh
# when set. Unset vars use the post-train defaults in this script or the launcher defaults.
#
# --- Required ---
#   DATASET_PATH              LeRobot v2.1 task folder
#
# --- Optional (post-train defaults) ---
#   BASE_MODEL_PATH           Default: .../20260522_BAIHUv20_14robots_wan22_full/checkpoint-14000
#                             (aliases: PRETRAINED_MODEL_PATH, PRETRAINED_MODEL_PATH_WAN22)
#
# --- Data prep (step 1) ---
#   ROBOT                     Embodiment tag override (default: auto from meta/info.json robot_type)
#   SKIP_GEAR_CONVERT=1       Skip convert_lerobot_to_gear.py (meta/ must exist)
#   FORCE_GEAR_CONVERT=1      Force overwrite GEAR meta/
#   INVENTORY_PATH            Custom runtime inventory YAML path (default: auto under inventory/)
#   MODALITY_ROOT             MODALITY config root (default: groot/.../MODALITY)
#
# --- GPUs / distributed ---
#   CUDA_VISIBLE_DEVICES      e.g. 0 or 6,7 (optional; job platforms often set this for you)
#   NUM_GPUS                  Default: auto-detect via torch.cuda.device_count() / nvidia-smi
#   NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT
#
# --- Training (post-train defaults differ from co-train launcher) ---
#   BACKBONE=wan22             wan21 | wan22
#   TRAIN_ARCHITECTURE=full    full | lora
#   MAX_STEPS=3000
#   SAVE_STEPS=500
#   SAVE_STRATEGY=steps
#   LEARNING_RATE=1e-5         (default, no need to pass)
#   PER_DEVICE_BATCH_SIZE=48   (default, no need to pass)
#   GLOBAL_BATCH_SIZE          Default: NUM_GPUS * PER_DEVICE_BATCH_SIZE (no need to pass)
#   DEEPSPEED_CFG=zero2_offload (default, no need to pass)
#   SEED=42
#   DEFER_LORA_INJECTION=false
#   SAVE_LORA_ONLY             Auto from TRAIN_ARCHITECTURE if unset
#
# --- Dataloader ---
#   DATALOADER_NUM_WORKERS=1
#   USE_STEP_SHARDED_DATALOADER=false
#   SAMPLES_PER_SHARD=32
#   VIDEO_READER_CACHE_SIZE=0
#   LOG_DATA_LOADING_INFO=false
#
# --- Paths / logging ---
#   USE_WANDB=0                Default: disabled (no W&B logging)
#   USE_WANDB=1                Enable W&B; set your own:
#     WANDB_PROJECT            Project name
#     WANDB_ENTITY             Entity / team (optional)
#     WANDB_API_BASE           API URL, e.g. https://api.wandb.ai
#     WANDB_BASE_URL           Server URL, e.g. https://wandb.ai
#     WANDB_API_KEY            API key
#     WANDB_MODE               online | offline (default: online)
#   OUTPUT_DIR                 Default: .../posttrain/{ROBOT}_{task}_from_{ckpt}
#   WANDB_RUN_NAME
#   RUN_DATE
#   WAN21_CKPT_DIR, WAN22_CKPT_DIR, IMAGE_ENCODER_DIR, TOKENIZER_DIR
#   VERBOSE_INVENTORY_CHECK=true
#
#   SKIP_ENV_SETUP=1           Skip conda activate + pip install -e (local dev)
#   CONDA_ENV=base               Conda env to activate (default: base)
#
# Example (no W&B):
#   DATASET_PATH=.../Genie1/xxx \
#   BASE_MODEL_PATH=/models/zxd/checkpoints/.../checkpoint-14000 \
#   SKIP_GEAR_CONVERT=1 \
#   bash scripts/train/posttrain_single_robot.sh
#
# Example (with W&B):
#   USE_WANDB=1 \
#   WANDB_PROJECT=my-posttrain \
#   WANDB_API_BASE=https://api.wandb.ai \
#   WANDB_BASE_URL=https://wandb.ai \
#   WANDB_API_KEY=your-key \
#   DATASET_PATH=.../Genie1/xxx \
#   bash scripts/train/posttrain_single_robot.sh

set -euo pipefail

setup_runtime_env() {
  if [ "${SKIP_ENV_SETUP:-0}" = "1" ]; then
    echo "SKIP_ENV_SETUP=1: skipping conda/pip environment setup"
    return
  fi

  if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
    # shellcheck source=/dev/null
    source /opt/conda/etc/profile.d/conda.sh
    conda activate "${CONDA_ENV:-base}"
  else
    echo "WARN: /opt/conda/etc/profile.d/conda.sh not found; using current shell environment"
  fi

  local dreamzero_root
  dreamzero_root="$(cd "$(dirname "$0")/../.." && pwd)"
  echo "==== Runtime env: pip install -e ${dreamzero_root} ===="
  pip install -e "$dreamzero_root" -i https://repo.huaweicloud.com/repository/pypi/simple/
}

setup_runtime_env

detect_num_gpus() {
    local count=""

    if command -v python3 >/dev/null 2>&1; then
        count="$(python3 - <<'PY'
try:
    import torch

    print(torch.cuda.device_count())
except Exception:
    print("")
PY
)"
        if [[ "$count" =~ ^[0-9]+$ ]] && [ "$count" -gt 0 ]; then
            echo "$count"
            return
        fi
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        count="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)"
        count="${count//[[:space:]]/}"
        if [[ "$count" =~ ^[0-9]+$ ]] && [ "$count" -gt 0 ]; then
            echo "$count"
            return
        fi
    fi

    return 0
}

DEFAULT_BASE_MODEL_PATH="/models/zxd/checkpoints/20260522_BAIHUv20_14robots_wan22_full/checkpoint-14000"

DATASET_PATH=${DATASET_PATH:?"Set DATASET_PATH to one LeRobot v2.1 task folder"}

BASE_MODEL_PATH=${BASE_MODEL_PATH:-${PRETRAINED_MODEL_PATH:-${PRETRAINED_MODEL_PATH_WAN22:-$DEFAULT_BASE_MODEL_PATH}}}
# Backward compat for launcher (posttrain_inventory_training_a800.sh reads these).
PRETRAINED_MODEL_PATH_WAN22=${PRETRAINED_MODEL_PATH_WAN22:-$BASE_MODEL_PATH}
PRETRAINED_MODEL_PATH=${PRETRAINED_MODEL_PATH:-$BASE_MODEL_PATH}
if [ ! -d "$BASE_MODEL_PATH" ]; then
  echo "ERROR: checkpoint not found: $BASE_MODEL_PATH"
  echo "       Set BASE_MODEL_PATH to override the default."
  exit 1
fi
if [ ! -d "$DATASET_PATH" ]; then
  echo "ERROR: dataset not found: $DATASET_PATH"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

echo "==== Step 1/2: GEAR convert + runtime inventory ===="
PREPARE_ARGS=(--dataset-path "$DATASET_PATH")
if [ -n "${ROBOT:-}" ]; then
  PREPARE_ARGS+=(--robot-tag "$ROBOT")
fi
if [ -n "${INVENTORY_PATH:-}" ]; then
  PREPARE_ARGS+=(--inventory-path "$INVENTORY_PATH")
fi
if [ -n "${MODALITY_ROOT:-}" ]; then
  PREPARE_ARGS+=(--modality-root "$MODALITY_ROOT")
fi
if [ "${SKIP_GEAR_CONVERT:-0}" = "1" ]; then
  PREPARE_ARGS+=(--skip-convert)
fi
if [ "${FORCE_GEAR_CONVERT:-0}" = "1" ]; then
  PREPARE_ARGS+=(--force-convert)
fi
PREPARE_OUT=$(python scripts/data/prepare_posttrain_dataset.py "${PREPARE_ARGS[@]}")
echo "$PREPARE_OUT"
eval "$(echo "$PREPARE_OUT" | grep -E '^(INVENTORY|INVENTORY_FILE|DATASET_PATH|ROBOT_TAG)=')"
ROBOT=${ROBOT:-${ROBOT_TAG:-}}
if [ -z "$ROBOT" ]; then
  echo "ERROR: could not determine ROBOT tag (set ROBOT= or ensure meta/info.json has robot_type)"
  exit 1
fi

RUN_DATE=${RUN_DATE:-$(TZ=Asia/Shanghai date +%Y%m%d)}
CKPT_BASENAME=$(basename "$BASE_MODEL_PATH")
TASK_BASENAME=$(basename "$DATASET_PATH")
WANDB_RUN_NAME=${WANDB_RUN_NAME:-"${RUN_DATE}_posttrain_${ROBOT}_${TASK_BASENAME}_from_${CKPT_BASENAME}"}
OUTPUT_DIR=${OUTPUT_DIR:-"/models/zxd/checkpoints/DreamZero-BAIHU/posttrain/${ROBOT}_${TASK_BASENAME}_from_${CKPT_BASENAME}"}

# Post-train defaults (override via env before calling this script).
MAX_STEPS=${MAX_STEPS:-10000}
SAVE_STEPS=${SAVE_STEPS:-1000}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-48}
DEEPSPEED_CFG=${DEEPSPEED_CFG:-zero2_offload}
TRAIN_ARCHITECTURE=${TRAIN_ARCHITECTURE:-full}
BACKBONE=${BACKBONE:-wan22}
# GLOBAL_BATCH_SIZE: leave unset unless user overrides; launcher sets NUM_GPUS * PER_DEVICE_BATCH_SIZE.

if [ -z "${NUM_GPUS:-}" ]; then
  DETECTED_GPUS="$(detect_num_gpus || true)"
  if [[ "$DETECTED_GPUS" =~ ^[0-9]+$ ]] && [ "$DETECTED_GPUS" -gt 0 ]; then
    NUM_GPUS="$DETECTED_GPUS"
    echo "Auto-detected NUM_GPUS=$NUM_GPUS"
  else
    NUM_GPUS=1
    echo "WARN: could not detect GPUs; defaulting NUM_GPUS=1"
  fi
else
  echo "Using NUM_GPUS=$NUM_GPUS (from environment)"
fi

USE_WANDB=${USE_WANDB:-0}
if [ "$USE_WANDB" = "1" ]; then
  REPORT_TO="${REPORT_TO:-wandb}"
else
  REPORT_TO="${REPORT_TO:-none}"
fi

echo
echo "==== Step 2/2: launch post-training ===="
echo "Robot tag:            $ROBOT"
echo "Dataset path:         $DATASET_PATH"
echo "Runtime inventory:    $INVENTORY_FILE"
echo "Base checkpoint:      $BASE_MODEL_PATH"
echo "  -> Hydra override:  pretrained_model_path=$BASE_MODEL_PATH"
echo "Output dir:           $OUTPUT_DIR"
echo "backbone=$BACKBONE  architecture=$TRAIN_ARCHITECTURE  max_steps=$MAX_STEPS  save_steps=$SAVE_STEPS"
echo "lr=$LEARNING_RATE  per_device_bs=$PER_DEVICE_BATCH_SIZE  global_bs=${GLOBAL_BATCH_SIZE:-auto (NUM_GPUS * PER_DEVICE_BATCH_SIZE)}"
echo "deepspeed=$DEEPSPEED_CFG  num_gpus=$NUM_GPUS  dataloader_workers=${DATALOADER_NUM_WORKERS:-1}"
echo "use_wandb=$USE_WANDB  report_to=$REPORT_TO"
if [ "$USE_WANDB" = "1" ]; then
  echo "wandb_project=${WANDB_PROJECT:-<unset>}  wandb_base_url=${WANDB_BASE_URL:-<unset>}"
fi
echo

# Forward all launcher env vars. Unset optional vars inherit launcher defaults.
env \
  INVENTORY="$INVENTORY" \
  PRETRAINED_MODEL_PATH="$BASE_MODEL_PATH" \
  PRETRAINED_MODEL_PATH_WAN22="$BASE_MODEL_PATH" \
  BACKBONE="$BACKBONE" \
  TRAIN_ARCHITECTURE="$TRAIN_ARCHITECTURE" \
  MAX_STEPS="$MAX_STEPS" \
  SAVE_STEPS="$SAVE_STEPS" \
  SAVE_STRATEGY="${SAVE_STRATEGY:-steps}" \
  LEARNING_RATE="$LEARNING_RATE" \
  WANDB_RUN_NAME="$WANDB_RUN_NAME" \
  OUTPUT_DIR="$OUTPUT_DIR" \
  RUN_DATE="${RUN_DATE}" \
  NUM_GPUS="$NUM_GPUS" \
  NNODES="${NNODES:-}" \
  NODE_RANK="${NODE_RANK:-}" \
  MASTER_ADDR="${MASTER_ADDR:-}" \
  MASTER_PORT="${MASTER_PORT:-}" \
  PER_DEVICE_BATCH_SIZE="$PER_DEVICE_BATCH_SIZE" \
  GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-}" \
  DEEPSPEED_CFG="$DEEPSPEED_CFG" \
  SEED="${SEED:-}" \
  USE_WANDB="$USE_WANDB" \
  REPORT_TO="$REPORT_TO" \
  DEFER_LORA_INJECTION="${DEFER_LORA_INJECTION:-}" \
  SAVE_LORA_ONLY="${SAVE_LORA_ONLY:-}" \
  DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-}" \
  USE_STEP_SHARDED_DATALOADER="${USE_STEP_SHARDED_DATALOADER:-}" \
  SAMPLES_PER_SHARD="${SAMPLES_PER_SHARD:-}" \
  VIDEO_READER_CACHE_SIZE="${VIDEO_READER_CACHE_SIZE:-}" \
  LOG_DATA_LOADING_INFO="${LOG_DATA_LOADING_INFO:-}" \
  VERBOSE_INVENTORY_CHECK="${VERBOSE_INVENTORY_CHECK:-}" \
  WAN21_CKPT_DIR="${WAN21_CKPT_DIR:-}" \
  WAN22_CKPT_DIR="${WAN22_CKPT_DIR:-}" \
  IMAGE_ENCODER_DIR="${IMAGE_ENCODER_DIR:-}" \
  TOKENIZER_DIR="${TOKENIZER_DIR:-}" \
  WANDB_PROJECT="${WANDB_PROJECT:-}" \
  WANDB_ENTITY="${WANDB_ENTITY:-}" \
  WANDB_MODE="${WANDB_MODE:-}" \
  WANDB_API_BASE="${WANDB_API_BASE:-}" \
  WANDB_BASE_URL="${WANDB_BASE_URL:-}" \
  WANDB_API_KEY="${WANDB_API_KEY:-}" \
  WANDB_DISABLE_ARTIFACT="${WANDB_DISABLE_ARTIFACT:-}" \
  bash scripts/train/posttrain_inventory_training_a800.sh
