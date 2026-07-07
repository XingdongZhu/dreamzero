#!/bin/bash
# DreamZero co-training launcher driven by a data inventory YAML.
#
# Robot models + dataset folder paths live entirely in:
#     groot/vla/configs/data/dreamzero/inventory/<INVENTORY>.yaml
#
# This script keeps training-time overrides (checkpoints, GPUs, batch size, ...)
# but no longer embeds any dataset-root paths.
#
# Typical usage:
#   # default: Wan2.2-TI2V-5B backbone + all_robots inventory + full fine-tune
#   bash scripts/train/cotrain_inventory_training.sh
#
#   # use the legacy Wan2.1-I2V-14B backbone instead
#   BACKBONE=wan21 bash scripts/train/cotrain_inventory_training.sh
#
#   # pick a different inventory file
#   INVENTORY=my_other_inventory bash scripts/train/cotrain_inventory_training.sh
#
#   # switch to LoRA training
#   TRAIN_ARCHITECTURE=lora bash scripts/train/cotrain_inventory_training.sh
#
#   # override everything at once
#   BACKBONE=wan22 INVENTORY=all_robots \
#   OUTPUT_DIR=./checkpoints/dreamzero_my_run \
#   NUM_GPUS=8 PER_DEVICE_BATCH_SIZE=64 DATALOADER_NUM_WORKERS=8 \
#   bash scripts/train/cotrain_inventory_training.sh

set -e
export HYDRA_FULL_ERROR=1
export PYTHONPATH="$(pwd):${PYTHONPATH}"

# Weights & Biases: disabled by default for post-train (USE_WANDB=1 to enable).
USE_WANDB=${USE_WANDB:-0}
if [ "$USE_WANDB" = "1" ]; then
    REPORT_TO=${REPORT_TO:-wandb}
    export WANDB_MODE=${WANDB_MODE:-online}
    if [ -n "${WANDB_API_BASE:-}" ]; then export WANDB_API_BASE="$WANDB_API_BASE"; fi
    if [ -n "${WANDB_BASE_URL:-}" ]; then export WANDB_BASE_URL="$WANDB_BASE_URL"; fi
    if [ -n "${WANDB_ENTITY:-}" ]; then export WANDB_ENTITY="$WANDB_ENTITY"; fi
    if [ -n "${WANDB_PROJECT:-}" ]; then export WANDB_PROJECT="$WANDB_PROJECT"; fi
    if [ -n "${WANDB_API_KEY:-}" ]; then export WANDB_API_KEY="$WANDB_API_KEY"; fi
    export WANDB_DISABLE_ARTIFACT=${WANDB_DISABLE_ARTIFACT:-true}
    echo "W&B enabled: REPORT_TO=$REPORT_TO  WANDB_PROJECT=${WANDB_PROJECT:-<unset>}  WANDB_BASE_URL=${WANDB_BASE_URL:-<unset>}"
else
    REPORT_TO=${REPORT_TO:-none}
    export WANDB_MODE=disabled
    echo "W&B disabled (USE_WANDB=${USE_WANDB}): REPORT_TO=$REPORT_TO"
fi


# ============ USER CONFIGURATION ============
# Which inventory file to use (configs/data/dreamzero/inventory/<INVENTORY>.yaml)
INVENTORY=${INVENTORY:-all_robots_test}

# Number of GPUs (auto-detect if not set)
if [ -z "${NUM_GPUS:-}" ]; then
  NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
NUM_GPUS=${NUM_GPUS:-8}

# Distributed launch settings. Defaults keep the original single-node behavior.
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

# Backbone selection: "wan21" (Wan2.1-I2V-14B) or "wan22" (Wan2.2-TI2V-5B)
BACKBONE=${BACKBONE:-wan22}

# Model weights
WAN21_CKPT_DIR=${WAN21_CKPT_DIR:-"/models/zxd/checkpoints/Wan2.1-I2V-14B-480P"}
WAN22_CKPT_DIR=${WAN22_CKPT_DIR:-"/models/zxd/checkpoints/Wan2.2-TI2V-5B"}
# CLIP image encoder always comes from Wan2.1 (Wan2.2-TI2V-5B does not ship CLIP)
IMAGE_ENCODER_DIR=${IMAGE_ENCODER_DIR:-"$WAN21_CKPT_DIR"}
TOKENIZER_DIR=${TOKENIZER_DIR:-"/models/zxd/checkpoints/Wan2.1-I2V-14B-480P/google/umt5-xxl"}
PRETRAINED_MODEL_PATH=${PRETRAINED_MODEL_PATH:-"/models/zxd/checkpoints/DreamZero-DROID"}

# Resolve backbone-specific paths and overrides.
# DreamZero-DROID pretrained weights are Wan2.1-shape; passing them for Wan2.2
# causes state_dict shape mismatches, so we only use it for the wan21 path.
case "$BACKBONE" in
  wan21)
    WAN_CKPT_DIR="$WAN21_CKPT_DIR"
    ACTION_HEAD_CFG=wan_flow_matching_action_tf
    VAE_FILENAME=Wan2.1_VAE.pth
    IMG_RES_H=176
    EXTRA_OVERRIDES=( frame_seqlen=880 pretrained_model_path=$PRETRAINED_MODEL_PATH )
    ;;
  wan22)
    WAN_CKPT_DIR="$WAN22_CKPT_DIR"
    ACTION_HEAD_CFG=wan_flow_matching_action_tf_wan22
    VAE_FILENAME=Wan2.2_VAE.pth
    IMG_RES_H=160      # 160x320 -> latent 10x20 (even, no crop in dynamics loss)
    EXTRA_OVERRIDES=()  # frame_seqlen=50 baked into wan22 action_head config; no DreamZero-DROID (shape mismatch)
    # Load co-train / post-train init weights (Wan2.2-compatible checkpoint only).
    if [ -n "${PRETRAINED_MODEL_PATH_WAN22:-}" ]; then
      echo "Init checkpoint (pretrained_model_path): $PRETRAINED_MODEL_PATH_WAN22"
      EXTRA_OVERRIDES+=( pretrained_model_path=$PRETRAINED_MODEL_PATH_WAN22 )
    fi
    ;;
  *)
    echo "ERROR: Unknown BACKBONE=$BACKBONE (use 'wan21' or 'wan22')"; exit 1 ;;
esac

# Training hyperparameters
SEED=${SEED:-42}
MAX_STEPS=${MAX_STEPS:-1000000}
SAVE_STEPS=${SAVE_STEPS:-4}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-16}
# Global batch: default = NUM_GPUS * PER_DEVICE_BATCH_SIZE. Override for larger effective batch, e.g. GLOBAL_BATCH_SIZE=128
# (uses gradient accumulation; memory stays same. With 4 GPUs, 128 → grad_accum=32.)
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * PER_DEVICE_BATCH_SIZE))}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
TRAIN_ARCHITECTURE=${TRAIN_ARCHITECTURE:-full}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-1}
LOG_DATA_LOADING_INFO=${LOG_DATA_LOADING_INFO:-false}
USE_STEP_SHARDED_DATALOADER=${USE_STEP_SHARDED_DATALOADER:-false}
SAMPLES_PER_SHARD=${SAMPLES_PER_SHARD:-32}
VIDEO_READER_CACHE_SIZE=${VIDEO_READER_CACHE_SIZE:-0}
if [ "$USE_STEP_SHARDED_DATALOADER" = "true" ]; then
    DATALOADER_TAG="step_sharded_sps${SAMPLES_PER_SHARD}"
else
    DATALOADER_TAG="trajectory_sharded"
fi
RUN_DATE=${RUN_DATE:-$(TZ=Asia/Shanghai date +%Y%m%d)} # _%H%M%S
WANDB_RUN_NAME=${WANDB_RUN_NAME:-"${RUN_DATE}_BAIHUv20_${INVENTORY}_dreamzero_${BACKBONE}_${TRAIN_ARCHITECTURE}_bs${PER_DEVICE_BATCH_SIZE}_nw${DATALOADER_NUM_WORKERS}_${DATALOADER_TAG}"}
OUTPUT_DIR=${OUTPUT_DIR:-"/models/zxd/checkpoints/DreamZero-BAIHU/${WANDB_RUN_NAME}"}

# Auto-decide whether to save only LoRA weights based on training architecture.
# - LoRA training => save only LoRA adapters (small, mergeable)
# - Full fine-tune => save the full model state dict
if [ "$TRAIN_ARCHITECTURE" = "lora" ]; then
    SAVE_LORA_ONLY=${SAVE_LORA_ONLY:-true}
else
    SAVE_LORA_ONLY=${SAVE_LORA_ONLY:-false}
fi
# =============================================

INVENTORY_FILE="groot/vla/configs/data/dreamzero/inventory/${INVENTORY}.yaml"
if [ ! -f "$INVENTORY_FILE" ]; then
    echo "ERROR: inventory file not found at $INVENTORY_FILE"
    echo "Available inventories:"
    ls -1 groot/vla/configs/data/dreamzero/inventory/ 2>/dev/null | sed 's/\.yaml$//' | sed 's/^/  - /'
    exit 1
fi

# Validate every dataset path referenced by the inventory (must have meta/embodiment.json).
python - "$INVENTORY_FILE" <<'PY'
import os, sys, yaml
path = sys.argv[1]
with open(path) as f:
    data = yaml.safe_load(f) or {}
datasets = data.get("datasets") or {}
if not datasets:
    print(f"ERROR: {path} has no datasets under the `datasets:` key"); sys.exit(1)
bad = []
for tag, cfg in datasets.items():
    if not cfg:
        continue
    for p in cfg.get("paths", []) or []:
        emb = os.path.join(p, "meta", "embodiment.json")
        if not os.path.isfile(emb):
            bad.append((tag, p))
if bad:
    print(f"ERROR: {len(bad)} dataset folder(s) are missing meta/embodiment.json")
    print("       (run scripts/data/convert_lerobot_to_gear.py first)")
    if os.environ.get("VERBOSE_INVENTORY_CHECK", "false").lower() in ("1", "true", "yes"):
        for tag, p in bad:
            print(f"  [{tag}] {p}")
    else:
        print("       Set VERBOSE_INVENTORY_CHECK=true to print the full missing-path list.")
        for tag, p in bad[:10]:
            print(f"  [{tag}] {p}")
        if len(bad) > 10:
            print(f"  ... omitted {len(bad) - 10} more missing path(s)")
    sys.exit(1)
print(f"Inventory OK: {sum(len(v.get('paths') or []) for v in datasets.values() if v)} dataset folder(s) across {len(datasets)} robot(s).")
PY

if [ ! -d "$WAN_CKPT_DIR" ] || [ -z "$(ls -A "$WAN_CKPT_DIR" 2>/dev/null)" ]; then
    if [ "$BACKBONE" = "wan22" ]; then
        echo "Wan2.2-TI2V-5B not found at $WAN_CKPT_DIR. Downloading..."
        huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir "$WAN_CKPT_DIR"
    else
        echo "Wan2.1-I2V-14B-480P not found at $WAN_CKPT_DIR. Downloading..."
        huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir "$WAN_CKPT_DIR"
    fi
fi
# Wan2.2 5B does not ship CLIP; ensure it's available from the Wan2.1 dir.
if [ "$BACKBONE" = "wan22" ] && \
   [ ! -f "$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" ]; then
    echo "CLIP image encoder not found at $IMAGE_ENCODER_DIR. Downloading Wan2.1 (CLIP only)..."
    huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir "$IMAGE_ENCODER_DIR"
fi
if [ ! -d "$TOKENIZER_DIR" ] || [ -z "$(ls -A "$TOKENIZER_DIR" 2>/dev/null)" ]; then
    echo "umt5-xxl not found at $TOKENIZER_DIR. Downloading..."
    huggingface-cli download google/umt5-xxl --local-dir "$TOKENIZER_DIR"
fi

# Full fine-tune: train_architecture=full, save_lora_only=false, ZeRO-2 (+ optional CPU offload)
DEEPSPEED_CFG=${DEEPSPEED_CFG:-zero2}
DATALOADER_OVERRIDES=()
if [ "$USE_STEP_SHARDED_DATALOADER" = "true" ]; then
    DATALOADER_OVERRIDES+=(
        'single_dataset_cls=groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotSubLangSingleActionChunkDatasetDROID'
        'mixture_dataset_cls=groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotMixtureDataset.from_mixture_spec'
        "++train_dataset.dataset_kwargs.samples_per_shard=$SAMPLES_PER_SHARD"
        "++train_dataset.dataset_kwargs.sample_seed=$SEED"
        "++train_dataset.dataset_kwargs.video_reader_cache_size=$VIDEO_READER_CACHE_SIZE"
    )
fi
TRANSFORM_OVERRIDES=()
if [ "$BACKBONE" = "wan22" ]; then
    TRANSFORM_OVERRIDES+=(
        "model_specific_transform.composite_output_height=$IMG_RES_H"
        "model_specific_transform.composite_output_width=320"
    )
fi

# defer_lora_injection delays LoRA until after loading a full DreamZero checkpoint.
# Without pretrained_model_path, LoRA is never injected and TRAIN_ARCHITECTURE=lora
# silently trains the full diffusion model (OOM on single GPU).
DEFER_LORA_INJECTION=${DEFER_LORA_INJECTION:-}
if [ -z "$DEFER_LORA_INJECTION" ]; then
    if [ "$BACKBONE" = "wan22" ] && [ -n "${PRETRAINED_MODEL_PATH_WAN22:-}" ]; then
        DEFER_LORA_INJECTION=true
    elif [ "$BACKBONE" = "wan21" ] && [ -n "${PRETRAINED_MODEL_PATH:-}" ]; then
        DEFER_LORA_INJECTION=true
    else
        DEFER_LORA_INJECTION=false
    fi
fi

TORCHRUN_ARGS=(--nproc_per_node "$NUM_GPUS")
if [ "$NNODES" -gt 1 ]; then
    TORCHRUN_ARGS+=(
        --nnodes "$NNODES"
        --node_rank "$NODE_RANK"
        --master_addr "$MASTER_ADDR"
        --master_port "$MASTER_PORT"
    )
else
    TORCHRUN_ARGS+=(--standalone)
fi

echo "Training batch: PER_DEVICE_BATCH_SIZE=$PER_DEVICE_BATCH_SIZE  GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE  NUM_GPUS=$NUM_GPUS"

torchrun "${TORCHRUN_ARGS[@]}" \
    groot/vla/experiment/experiment.py \
    report_to=$REPORT_TO \
    data=dreamzero/cotrain_inventory \
    data/dreamzero/inventory@_global_=$INVENTORY \
    wandb_project=$WANDB_PROJECT \
    train_architecture=$TRAIN_ARCHITECTURE \
    num_frames=33 \
    action_horizon=24 \
    num_views=3 \
    model=dreamzero/vla \
    model/dreamzero/action_head=$ACTION_HEAD_CFG \
    model/dreamzero/transform=dreamzero_cotrain \
    num_frame_per_block=2 \
    num_action_per_block=24 \
    num_state_per_block=1 \
    seed=$SEED \
    training_args.seed=$SEED \
    train_dataset.mixture_kwargs.seed=$SEED \
    training_args.learning_rate=$LEARNING_RATE \
    training_args.deepspeed="groot/vla/configs/deepspeed/${DEEPSPEED_CFG}.json" \
    save_steps=$SAVE_STEPS \
    training_args.warmup_ratio=0.05 \
    training_args.run_name=$WANDB_RUN_NAME \
    output_dir=$OUTPUT_DIR \
    per_device_train_batch_size=$PER_DEVICE_BATCH_SIZE \
    global_batch_size=$GLOBAL_BATCH_SIZE \
    max_steps=$MAX_STEPS \
    weight_decay=1e-5 \
    save_total_limit=10 \
    upload_checkpoints=false \
    bf16=true \
    tf32=true \
    eval_bf16=true \
    dataloader_pin_memory=false \
    dataloader_num_workers=$DATALOADER_NUM_WORKERS \
    ++trainer.log_data_loading_info=$LOG_DATA_LOADING_INFO \
    image_resolution_width=320 \
    image_resolution_height=$IMG_RES_H \
    save_lora_only=$SAVE_LORA_ONLY \
    max_chunk_size=4 \
    save_strategy=$SAVE_STRATEGY \
    dit_version=$WAN_CKPT_DIR \
    text_encoder_pretrained_path=$WAN_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth \
    image_encoder_pretrained_path=$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
    vae_pretrained_path=$WAN_CKPT_DIR/$VAE_FILENAME \
    tokenizer_path=$TOKENIZER_DIR \
    ++action_head_cfg.config.skip_component_loading=true \
    ++action_head_cfg.config.defer_lora_injection=$DEFER_LORA_INJECTION \
    "${DATALOADER_OVERRIDES[@]}" \
    "${TRANSFORM_OVERRIDES[@]}" \
    "${EXTRA_OVERRIDES[@]}"
