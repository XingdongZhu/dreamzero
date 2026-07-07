#!/bin/bash
# Batch post-train 14 robots from a TSV manifest (one task dataset per robot).
#
# Manifest format (dataset_path only, or robot_tag<TAB>dataset_path):
#   /workspace2/datasets/lerobotv21/fr3/ebb4838ab758491a9e9d16df41eedcff
#   gr2	/workspace2/datasets/lerobotv21/GR2/07d6b60006a34f218927ecc7361f03f9
#
# When the first column is omitted, robot tag is auto-read from meta/info.json robot_type.
# Usage:
#   BASE_MODEL_PATH=/path/to/checkpoint-14000 \
#   POSTTRAIN_MANIFEST=/path/to/posttrain_tasks.tsv \
#   bash scripts/train/posttrain_all_14_robots.sh
#
# Dry-run:
#   DRY_RUN=1 BASE_MODEL_PATH=... POSTTRAIN_MANIFEST=... bash scripts/train/posttrain_all_14_robots.sh

set -euo pipefail

BASE_MODEL_PATH=${BASE_MODEL_PATH:-${PRETRAINED_MODEL_PATH:-${PRETRAINED_MODEL_PATH_WAN22:-}}}
POSTTRAIN_MANIFEST=${POSTTRAIN_MANIFEST:?"Set POSTTRAIN_MANIFEST to a TSV: robot_tag<TAB>dataset_path"}

if [ -z "$BASE_MODEL_PATH" ]; then
  echo "ERROR: set BASE_MODEL_PATH (aliases: PRETRAINED_MODEL_PATH, PRETRAINED_MODEL_PATH_WAN22)"
  exit 1
fi
if [ ! -f "$POSTTRAIN_MANIFEST" ]; then
  echo "ERROR: manifest not found: $POSTTRAIN_MANIFEST"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

CKPT_BASENAME=$(basename "$BASE_MODEL_PATH")
LOG_DIR=${LOG_DIR:-"/models/zxd/checkpoints/DreamZero-BAIHU/posttrain/logs_${CKPT_BASENAME}"}
mkdir -p "$LOG_DIR"

while IFS=$'\t' read -r ROBOT DATASET_PATH || [ -n "${ROBOT:-}" ]; do
  [[ -z "${ROBOT:-}" || "$ROBOT" =~ ^# ]] && continue
  # Path-only line (no tab): treat whole line as DATASET_PATH.
  if [ -z "$DATASET_PATH" ] && [ -d "$ROBOT" ]; then
    DATASET_PATH=$ROBOT
    ROBOT=
  fi
  DATASET_PATH=${DATASET_PATH:-}
  if [ -z "$DATASET_PATH" ]; then
    echo "WARN: skip malformed line (missing dataset path): ${ROBOT:-?}"
    continue
  fi

  TASK_BASENAME=$(basename "$DATASET_PATH")
  OUT="/models/zxd/checkpoints/DreamZero-BAIHU/posttrain/${ROBOT:-auto}_${TASK_BASENAME}_from_${CKPT_BASENAME}"
  LOG="$LOG_DIR/${ROBOT:-auto}_${TASK_BASENAME}.log"

  echo ""
  echo ">>> [${ROBOT:-auto}] dataset=$DATASET_PATH"

  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN: ${ROBOT:+ROBOT=$ROBOT }DATASET_PATH=$DATASET_PATH BASE_MODEL_PATH=$BASE_MODEL_PATH OUTPUT_DIR=$OUT bash scripts/train/posttrain_single_robot.sh"
    continue
  fi

  if [ -n "${ROBOT:-}" ]; then
    ROBOT="$ROBOT" \
    DATASET_PATH="$DATASET_PATH" \
    BASE_MODEL_PATH="$BASE_MODEL_PATH" \
    MAX_STEPS="${MAX_STEPS:-3000}" \
    LEARNING_RATE="${LEARNING_RATE:-5e-6}" \
    OUTPUT_DIR="$OUT" \
    bash scripts/train/posttrain_single_robot.sh 2>&1 | tee "$LOG"
  else
    DATASET_PATH="$DATASET_PATH" \
    BASE_MODEL_PATH="$BASE_MODEL_PATH" \
    MAX_STEPS="${MAX_STEPS:-3000}" \
    LEARNING_RATE="${LEARNING_RATE:-5e-6}" \
    OUTPUT_DIR="$OUT" \
    bash scripts/train/posttrain_single_robot.sh 2>&1 | tee "$LOG"
  fi
done < "$POSTTRAIN_MANIFEST"

echo ""
echo "Done. Logs: $LOG_DIR"
