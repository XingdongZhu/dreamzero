#!/bin/bash
# DreamZero LEJU KUAFU training script (LoRA).
#
# Expects the parent lejukuafu folder to contain one LeRobot v2 sub-dataset per UUID,
# each already converted with scripts/data/convert_lerobot_to_gear.py.
#
# Usage:
#   LEJUKUAFU_DATA_ROOT=/abs/path/to/lejukuafu \
#   OUTPUT_DIR=./checkpoints/dreamzero_lejukuafu_lora \
#   NUM_GPUS=8 \
#   bash scripts/train/lejukuafu_training.sh

export HYDRA_FULL_ERROR=1

# ============ USER CONFIGURATION ============
LEJUKUAFU_DATA_ROOT=${LEJUKUAFU_DATA_ROOT:-"/home/houdini/DreamZero/dreamzero/dataset/0401data_test/lejukuafu"}
OUTPUT_DIR=${OUTPUT_DIR:-"./checkpoints/dreamzero_lejukuafu_lora"}

if [ -z "${NUM_GPUS:-}" ]; then
  NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
NUM_GPUS=${NUM_GPUS:-1}

WAN_CKPT_DIR=${WAN_CKPT_DIR:-"./checkpoints/Wan2.1-I2V-14B-480P"}
TOKENIZER_DIR=${TOKENIZER_DIR:-"./checkpoints/umt5-xxl"}
PRETRAINED_MODEL_PATH=${PRETRAINED_MODEL_PATH:-"./checkpoints/DreamZero-AgiBot"}
MAX_STEPS=${MAX_STEPS:-100000}
SAVE_STEPS=${SAVE_STEPS:-10000}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
REPORT_TO=${REPORT_TO:-wandb}
# =============================================

if [ ! -d "$WAN_CKPT_DIR" ] || [ -z "$(ls -A "$WAN_CKPT_DIR" 2>/dev/null)" ]; then
    echo "Wan2.1-I2V-14B-480P not found at $WAN_CKPT_DIR. Downloading..."
    huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir "$WAN_CKPT_DIR"
fi
if [ ! -d "$TOKENIZER_DIR" ] || [ -z "$(ls -A "$TOKENIZER_DIR" 2>/dev/null)" ]; then
    echo "umt5-xxl not found at $TOKENIZER_DIR. Downloading..."
    huggingface-cli download google/umt5-xxl --local-dir "$TOKENIZER_DIR"
fi

if [ ! -d "$LEJUKUAFU_DATA_ROOT" ]; then
    echo "ERROR: lejukuafu dataset root not found at $LEJUKUAFU_DATA_ROOT"
    exit 1
fi

for sub in "$LEJUKUAFU_DATA_ROOT"/*/; do
    if [ ! -f "$sub/meta/embodiment.json" ]; then
        echo "ERROR: $sub is missing meta/embodiment.json -- run convert_lerobot_to_gear.py on it first"
        exit 1
    fi
done

torchrun --nproc_per_node $NUM_GPUS --standalone \
    groot/vla/experiment/experiment.py \
    report_to=$REPORT_TO \
    data=dreamzero/lejukuafu_relative \
    wandb_project=dreamzero_lejukuafu \
    train_architecture=lora \
    num_frames=33 \
    action_horizon=24 \
    num_views=3 \
    model=dreamzero/vla \
    model/dreamzero/action_head=wan_flow_matching_action_tf \
    model/dreamzero/transform=dreamzero_cotrain \
    num_frame_per_block=2 \
    num_action_per_block=24 \
    num_state_per_block=1 \
    seed=42 \
    training_args.learning_rate=1e-5 \
    training_args.deepspeed="groot/vla/configs/deepspeed/zero2.json" \
    save_steps=$SAVE_STEPS \
    training_args.warmup_ratio=0.05 \
    output_dir=$OUTPUT_DIR \
    per_device_train_batch_size=$PER_DEVICE_BATCH_SIZE \
    max_steps=$MAX_STEPS \
    weight_decay=1e-5 \
    save_total_limit=10 \
    upload_checkpoints=false \
    bf16=true \
    tf32=true \
    eval_bf16=true \
    dataloader_pin_memory=false \
    dataloader_num_workers=1 \
    image_resolution_width=320 \
    image_resolution_height=176 \
    save_lora_only=true \
    max_chunk_size=4 \
    frame_seqlen=880 \
    save_strategy=$SAVE_STRATEGY \
    lejukuafu_data_root=$LEJUKUAFU_DATA_ROOT \
    dit_version=$WAN_CKPT_DIR \
    text_encoder_pretrained_path=$WAN_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth \
    image_encoder_pretrained_path=$WAN_CKPT_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
    vae_pretrained_path=$WAN_CKPT_DIR/Wan2.1_VAE.pth \
    tokenizer_path=$TOKENIZER_DIR \
    pretrained_model_path=$PRETRAINED_MODEL_PATH \
    ++action_head_cfg.config.skip_component_loading=true \
    ++action_head_cfg.config.defer_lora_injection=true
