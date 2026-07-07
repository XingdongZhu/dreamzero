#!/usr/bin/env bash
# ============================================================================
# onboard_curated.sh
# ----------------------------------------------------------------------------
# Mirror + convert ONLY the curated dataset subdirs listed in datasets.yaml,
# instead of the previous "mirror the whole robot folder" behaviour.
#
# datasets.yaml lives at the repo root and looks like:
#
#   datasets:
#     - dataset_paths:
#         - /qinglong_datasets/qinglong/lerobotv21/BAIHU_v2.0/<RobotSrc>/<uuid>
#         - ...
#       embodiment_tag: <tag>
#       mix_ratio: <float>
#
# This script:
#   1. parses datasets.yaml,
#   2. fixes the typo `lejukuaifu` -> `lejukuafu`,
#   3. mirrors only the listed `<RobotSrc>/<uuid>` subdirs into $DST via `cp -as`,
#   4. makes meta/ writable,
#   5. runs convert_lerobot_to_gear.py for any subdir without modality.json,
#   6. copies tasks.jsonl / episodes.jsonl from SRC,
#   7. patches modality.json's annotation.task.original_key,
#   8. rewrites groot/vla/configs/data/dreamzero/inventory/all_robots.yaml so
#      `weight = mix_ratio` and `paths` point at the DST mirror.
#
# Usage (on the server):
#     cd /workspace/DreamZero2.0/dreamzero
#     bash scripts/data/onboard_curated.sh
#
# Override defaults via env vars:
#     SRC=/qinglong_datasets/qinglong/lerobotv21/BAIHU_v2.0
#     DST=/workspace/DreamZero2.0/dreamzero/dataset/BAIHU2.0_link
#     DATASETS_YAML=/workspace/DreamZero2.0/dreamzero/datasets.yaml
#     REPO=/workspace/DreamZero2.0/dreamzero
#     FORCE_REGEN=0   # 1 = re-run GEAR even if modality.json already exists
# ============================================================================
set -euo pipefail

SRC=${SRC:-/qinglong_datasets/qinglong/lerobotv21/BAIHU_v2.0}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
DST=${DST:-/models/zxd/dataset/BAIHU2.0_link_test}
DATASETS_YAML=${DATASETS_YAML:-/dreamzero_openloop_pipeline/dreamzero/dataset_test.yaml}
INVENTORY="$REPO/groot/vla/configs/data/dreamzero/inventory/all_robots_test.yaml"
FORCE_REGEN=${FORCE_REGEN:-0}
N_PARALLEL=${N_PARALLEL:-16}    # parallel workers for mirror + GEAR conversion

echo "SRC           = $SRC"
echo "DST           = $DST"
echo "REPO          = $REPO"
echo "DATASETS_YAML = $DATASETS_YAML"
echo "INVENTORY     = $INVENTORY"
echo "FORCE_REGEN   = $FORCE_REGEN"
echo

[ -f "$DATASETS_YAML" ] || { echo "ERROR: datasets.yaml not found: $DATASETS_YAML"; exit 1; }
mkdir -p "$DST"

# ---------------------------------------------------------------- #
# 1) Parse datasets.yaml -> /tmp/curated.tsv  with rows
#       tag <TAB> src_dirname <TAB> dim <TAB> uuid <TAB> mix_ratio
# ---------------------------------------------------------------- #
PLAN=/tmp/curated.tsv
python - "$DATASETS_YAML" "$PLAN" "$SRC" <<'PY'
import sys, os, yaml, collections

DATASETS_YAML, PLAN, SRC_PREFIX = sys.argv[1], sys.argv[2], sys.argv[3]

# embodiment tag -> (source dirname under SRC_PREFIX, state/action dim)
ROBOTS = {
    "arx_loong":    ("arx_loong",    14),
    "astribots1":   ("AstribotS1",   25),
    "cobotmagic":   ("cobotmagic",   20),
    "dualur5e":     ("DualUR5e",     14),
    "dwheel":       ("Dwheel",       20),
    "fr3":          ("fr3",          30),
    "genie1":       ("Genie1",       16),
    "gr2":          ("GR2",          41),
    "lejukuafu":    ("lejukuafu",    30),
    "qinlongros1":  ("QinLongROS1",  16),
    "qinlongros2":  ("QinLongROS2",  33),
    "tianji":       ("TIANJI",       16),
    "xinghaitu_r1": ("xinghaitu_r1", 14),
    "zhiyuana2":    ("ZhiYuanA2",    28),
}
TAG_FIX = {"lejukuaifu": "lejukuafu"}  # typo in datasets.yaml

doc = yaml.safe_load(open(DATASETS_YAML))
groups = doc.get("datasets") or []

# tag -> (mix_ratio, [uuid, ...])
plan = collections.OrderedDict()
issues = []
for g in groups:
    raw_tag = g.get("embodiment_tag")
    tag = TAG_FIX.get(raw_tag, raw_tag)
    if tag not in ROBOTS:
        issues.append(f"unknown tag: {raw_tag}")
        continue
    src_dir, _ = ROBOTS[tag]
    mix = float(g.get("mix_ratio", 1.0))

    uuids = []
    for p in (g.get("dataset_paths") or []):
        if not p.startswith(SRC_PREFIX + "/"):
            issues.append(f"unexpected prefix: {p}")
            continue
        rest = p[len(SRC_PREFIX) + 1:].split("/")
        if len(rest) < 2:
            issues.append(f"unexpected shape: {p}")
            continue
        actual_src, uuid = rest[0], rest[1]
        if actual_src != src_dir:
            issues.append(f"src mismatch (tag={tag}): {actual_src} != {src_dir}")
            continue
        uuids.append(uuid)
    plan[tag] = (mix, uuids)

with open(PLAN, "w") as f:
    for tag, (_, uuids) in plan.items():
        src_dir, dim = ROBOTS[tag]
        for u in uuids:
            f.write(f"{tag}\t{src_dir}\t{dim}\t{u}\n")

# Print summary
print("issues:" , (issues[:10] if issues else "none"))
print()
print(f"{'tag':<14} {'src_dirname':<14} {'dim':<5} {'mix_ratio':<10} {'#paths':<7}")
print("-" * 55)
total = 0
for tag in ROBOTS:
    if tag in plan:
        mix, uuids = plan[tag]
        src_dir, dim = ROBOTS[tag]
        print(f"{tag:<14} {src_dir:<14} {dim:<5} {mix:<10} {len(uuids):<7}")
        total += len(uuids)
    else:
        src_dir, dim = ROBOTS[tag]
        print(f"{tag:<14} {src_dir:<14} {dim:<5} {'MISSING':<10} {0:<7}")
print("-" * 55)
print(f"{'TOTAL':<14} {'':<14} {'':<5} {'':<10} {total:<7}")
PY
echo
echo "Plan written to $PLAN"
echo

# ---------------------------------------------------------------- #
# 1.5) Per-robot modality table -> /tmp/curated_modality/<tag>.{state,action}.json
#      and /tmp/curated_modality/<tag>.relative.txt
#
# The GEAR converter accepts:
#     --state-keys  '<JSON of {subkey: [start, end]}>'
#     --action-keys '<JSON of {subkey: [start, end]}>'
#     --relative-action-keys subkey1 subkey2 ...
#
# Edit the dict below if a robot's slicing changes. The generated `dim` (max end)
# MUST equal the parquet's actual observation.state / action width, otherwise
# `lerobot.py` will throw `IndexError: index N is out of bounds`.
# ---------------------------------------------------------------- #
MODALITY_DIR=/tmp/curated_modality
echo "==== writing per-robot modality JSONs to $MODALITY_DIR ===="
rm -rf "$MODALITY_DIR" && mkdir -p "$MODALITY_DIR"
python - "$MODALITY_DIR" <<'PY'
import json, os, sys
OUT = sys.argv[1]

# tag -> {"state": {key: [start,end], ...}, "action": {...}, "relative": [keys, ...]}
# The "relative" list selects which subkeys get relative-stats computed and used
# for delta-action normalisation. Rule of thumb:
#   include: anything whose value is a position / pose / joint angle
#            (arm/leg/hand/waist/neck/head/eef qpos / xyz).
#   exclude: gripper open/close ratios, quaternions (no linear delta), and any
#            value that is already a velocity / setpoint (chassis, robot_vel,
#            robot_angular). Subtracting current_vel from desired_vel is wrong.
MOD = {
    "genie1": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "gr2": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_hand_qpos": [14, 20], "right_hand_qpos": [20, 26],
                   "head_qpos": [26, 28],
                   "left_leg_qpos": [28, 34], "right_leg_qpos": [34, 40],
                   "waist_qpos": [40, 41]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_hand_qpos": [14, 20], "right_hand_qpos": [20, 26],
                   "head_qpos": [26, 28],
                   "left_leg_qpos": [28, 34], "right_leg_qpos": [34, 40],
                   "waist_qpos": [40, 41]},
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "left_hand_qpos", "right_hand_qpos",
                     "head_qpos",
                     "left_leg_qpos", "right_leg_qpos",
                     "waist_qpos"],
    },
    "lejukuafu": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18],
                   "left_leg_qpos": [18, 24], "right_leg_qpos": [24, 30]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18],
                   "left_leg_qpos": [18, 24], "right_leg_qpos": [24, 30]},
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "neck_qpos",
                     "left_leg_qpos", "right_leg_qpos"],
    },
    "qinlongros1": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "xinghaitu_r1": {
        "state":  {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14]},
        "action": {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "zhiyuana2": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_hand_qpos": [14, 20], "right_hand_qpos": [20, 26],
                   "head_qpos": [26, 28]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_hand_qpos": [14, 20], "right_hand_qpos": [20, 26],
                   "head_qpos": [26, 28]},
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "left_hand_qpos", "right_hand_qpos",
                     "head_qpos"],
    },
    "qinlongros2": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18], "waist_qpos": [18, 21],
                   "left_leg": [21, 27], "right_leg": [27, 33]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18], "waist_qpos": [18, 21],
                   "left_leg": [21, 27], "right_leg": [27, 33]},
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "neck_qpos", "waist_qpos",
                     "left_leg", "right_leg"],
    },
    "arx_loong": {
        "state":  {"left_arm_qpos": [0, 6], "left_gripper": [6, 7],
                   "right_arm_qpos": [7, 13], "right_gripper": [13, 14]},
        "action": {"left_arm_qpos": [0, 6], "left_gripper": [6, 7],
                   "right_arm_qpos": [7, 13], "right_gripper": [13, 14]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "astribots1": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18], "waist_qpos": [18, 22],
                   "chassis": [22, 25]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "neck_qpos": [16, 18], "waist_qpos": [18, 22],
                   "chassis": [22, 25]},
        # chassis = mobile-base velocity; do NOT relativise.
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "neck_qpos", "waist_qpos"],
    },
    "cobotmagic": {
        "state":  {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14],
                   "robot_angular": [14, 17], "robot_vel": [17, 20]},
        "action": {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14],
                   "robot_angular": [14, 17], "robot_vel": [17, 20]},
        # robot_angular / robot_vel are velocities; do NOT relativise.
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "fr3": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "left_eef": [16, 19], "right_eef": [19, 22],
                   "left_quaternion": [22, 26], "right_quaternion": [26, 30]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "left_eef": [16, 19], "right_eef": [19, 22],
                   "left_quaternion": [22, 26], "right_quaternion": [26, 30]},
        # Quaternions don't admit linear delta; do NOT relativise.
        "relative": ["left_arm_qpos", "right_arm_qpos",
                     "left_eef", "right_eef"],
    },
    "tianji": {
        "state":  {"left_arm_qpos": [0, 7], "left_gripper": [7, 8],
                   "right_arm_qpos": [8, 15], "right_gripper": [15, 16]},
        "action": {"left_arm_qpos": [0, 7], "left_gripper": [7, 8],
                   "right_arm_qpos": [8, 15], "right_gripper": [15, 16]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "dualur5e": {
        "state":  {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14]},
        "action": {"left_arm_qpos": [0, 6], "right_arm_qpos": [6, 12],
                   "left_gripper": [12, 13], "right_gripper": [13, 14]},
        "relative": ["left_arm_qpos", "right_arm_qpos"],
    },
    "dwheel": {
        "state":  {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "waist_qpos": [16, 18], "robot_vel": [18, 20]},
        "action": {"left_arm_qpos": [0, 7], "right_arm_qpos": [7, 14],
                   "left_gripper": [14, 15], "right_gripper": [15, 16],
                   "waist_qpos": [16, 18], "robot_vel": [18, 20]},
        # robot_vel = velocity; do NOT relativise.
        "relative": ["left_arm_qpos", "right_arm_qpos", "waist_qpos"],
    },
}

for tag, m in MOD.items():
    # sanity: max(end) must == ROBOTS[tag] dim for both state and action.
    s_max = max(rng[1] for rng in m["state"].values())
    a_max = max(rng[1] for rng in m["action"].values())
    if s_max != a_max:
        print(f"WARN {tag}: state dim {s_max} != action dim {a_max}", file=sys.stderr)
    with open(os.path.join(OUT, f"{tag}.state.json"),  "w") as f:
        json.dump(m["state"],  f)
    with open(os.path.join(OUT, f"{tag}.action.json"), "w") as f:
        json.dump(m["action"], f)
    with open(os.path.join(OUT, f"{tag}.relative.txt"), "w") as f:
        f.write(" ".join(m["relative"]))

print(f"wrote {len(MOD)} robots to {OUT}")
PY
echo

# ---------------------------------------------------------------- #
# 2) For each row: mirror the subdir + make meta writable.
#    Each subdir is independent, so we run N_PARALLEL workers via xargs.
#    Args are passed as positional args to bash (not parsed via IFS) so
#    paths with no spaces (which is our case) stay safe.
# ---------------------------------------------------------------- #
echo "==== mirroring curated subdirs (cp -as, parallel=$N_PARALLEL) ===="

# pre-create the per-robot dst directories once (sequential, instant)
awk -F'\t' '{ print $2 }' "$PLAN" | sort -u | while read -r srcname; do
  mkdir -p "$DST/$srcname"
done

# build a TODO list (space-separated: <SRC_SUB> <DST_SUB>)
# our paths have no spaces, so this is safe.
TODO=/tmp/curated_mirror_todo.txt
> "$TODO"
total=0; already=0; missing=0
while IFS=$'\t' read -r tag srcname dim uuid; do
  total=$((total+1))
  SRC_SUB="$SRC/$srcname/$uuid"
  DST_SUB="$DST/$srcname/$uuid"
  if [ ! -d "$SRC_SUB" ]; then
    echo "[MISS] $SRC_SUB" >&2
    missing=$((missing+1))
    continue
  fi
  if [ -d "$DST_SUB" ] && [ -w "$DST_SUB/meta/info.json" ] 2>/dev/null; then
    already=$((already+1))
    continue
  fi
  printf '%s %s\n' "$SRC_SUB" "$DST_SUB" >> "$TODO"
done < "$PLAN"

remaining=$(wc -l < "$TODO" | awk '{print $1}')
echo "  total=$total  already_mirrored=$already  missing=$missing  todo=$remaining"
echo "  (data/videos stay as symlinks under \$SRC; only meta is real-copied)"

if [ "$remaining" -gt 0 ]; then
  : > /tmp/curated_mirror_progress.log
  cat "$TODO" | xargs -P "$N_PARALLEL" -n 2 bash -c '
    src_sub=$1
    dst_sub=$2
    if [ ! -d "$dst_sub" ]; then
      cp -as "$src_sub" "$dst_sub" 2>/dev/null || cp -as "$src_sub/." "$dst_sub/" 2>/dev/null || true
    fi
    if [ -d "$dst_sub/meta" ] && [ ! -w "$dst_sub/meta/info.json" ] 2>/dev/null; then
      cp -aL "$dst_sub/meta" "$dst_sub/meta.real" \
        && rm -rf "$dst_sub/meta" \
        && mv "$dst_sub/meta.real" "$dst_sub/meta"
    fi
    echo "$dst_sub" >> /tmp/curated_mirror_progress.log
    n=$(wc -l < /tmp/curated_mirror_progress.log)
    if (( n % 50 == 0 )); then echo "  mirrored $n / '"$remaining"'"; fi
  ' _
  done_count=$(wc -l < /tmp/curated_mirror_progress.log | awk '{print $1}')
  echo "  mirroring finished: $done_count / $remaining"
fi
echo

# ---------------------------------------------------------------- #
# 3) Run GEAR conversion only on subdirs without modality.json
#    Parallelised via xargs (each subdir is independent).
# ---------------------------------------------------------------- #
echo "==== running GEAR conversion (skips already-converted subdirs, parallel=$N_PARALLEL) ===="
cd "$REPO"

# Build the todo file (space-separated 5 cols: tag srcname dim uuid dst_sub).
CONVERT_TODO=/tmp/curated_convert_todo.txt
> "$CONVERT_TODO"
total=0; need=0; pre_skip=0
while IFS=$'\t' read -r tag srcname dim uuid; do
  total=$((total+1))
  DST_SUB="$DST/$srcname/$uuid"
  if [ ! -d "$DST_SUB/data" ]; then
    continue
  fi
  if [ "$FORCE_REGEN" != "1" ] && [ -f "$DST_SUB/meta/modality.json" ]; then
    pre_skip=$((pre_skip+1))
    continue
  fi
  printf '%s %s %s %s %s\n' "$tag" "$srcname" "$dim" "$uuid" "$DST_SUB" >> "$CONVERT_TODO"
  need=$((need+1))
done < "$PLAN"
echo "  total=$total  already_done=$pre_skip  to_convert=$need"

if [ "$need" -gt 0 ]; then
  : > /tmp/curated_convert_ok.log
  : > /tmp/curated_convert_fail.log

  export REPO SRC MODALITY_DIR

  # xargs passes 5 args to each bash -c invocation as $1..$5 (with _ as $0).
  # This avoids any IFS / quoting fragility from the previous version.
  cat "$CONVERT_TODO" | xargs -P "$N_PARALLEL" -n 5 bash -c '
    tag=$1; srcname=$2; dim=$3; uuid=$4; dst_sub=$5
    state_json_file="$MODALITY_DIR/${tag}.state.json"
    action_json_file="$MODALITY_DIR/${tag}.action.json"
    relative_keys_file="$MODALITY_DIR/${tag}.relative.txt"
    if [ ! -f "$state_json_file" ] || [ ! -f "$action_json_file" ]; then
      echo "[FAIL] $dst_sub  (no modality table for tag=$tag at $MODALITY_DIR)" >&2
      echo "$dst_sub" >> /tmp/curated_convert_fail.log
      exit 0
    fi
    state_keys=$(cat "$state_json_file")
    action_keys=$(cat "$action_json_file")
    # word-split the space-separated subkey list intentionally
    # shellcheck disable=SC2046
    relative_keys=$(cat "$relative_keys_file")
    log_file="/tmp/curated_gear_${srcname}_${uuid}.log"
    if python "$REPO/scripts/data/convert_lerobot_to_gear.py" \
          --dataset-path  "$dst_sub" \
          --embodiment-tag "$tag" \
          --state-keys    "$state_keys" \
          --action-keys   "$action_keys" \
          --relative-action-keys $relative_keys \
          --task-key      annotation.task \
          --force > "$log_file" 2>&1; then
      [ -f "$SRC/$srcname/$uuid/meta/tasks.jsonl" ] && \
        cp -f "$SRC/$srcname/$uuid/meta/tasks.jsonl"    "$dst_sub/meta/tasks.jsonl"
      [ -f "$SRC/$srcname/$uuid/meta/episodes.jsonl" ] && \
        cp -f "$SRC/$srcname/$uuid/meta/episodes.jsonl" "$dst_sub/meta/episodes.jsonl"
      echo "$dst_sub" >> /tmp/curated_convert_ok.log
      n=$(wc -l < /tmp/curated_convert_ok.log)
      if (( n % 25 == 0 )); then echo "  converted $n / '"$need"'"; fi
      rm -f "$log_file"
    else
      echo "$dst_sub" >> /tmp/curated_convert_fail.log
      echo "[FAIL] $dst_sub  (log: $log_file)" >&2
    fi
  ' _
  ok=$(wc -l < /tmp/curated_convert_ok.log | awk '{print $1}')
  fail=$(wc -l < /tmp/curated_convert_fail.log | awk '{print $1}')
  echo "  GEAR done: ok=$ok  failed=$fail  pre_skipped=$pre_skip"
fi
echo

# ---------------------------------------------------------------- #
# 4) Patch annotation.task.original_key in every modality.json
# ---------------------------------------------------------------- #
echo "==== patching annotation.task.original_key ===="
python - "$DST" "$PLAN" <<'PY'
import json, os, sys
import pyarrow.parquet as pq

DST, PLAN = sys.argv[1], sys.argv[2]
patched = 0
for line in open(PLAN):
    tag, srcname, dim, uuid = line.rstrip("\n").split("\t")
    mj = os.path.join(DST, srcname, uuid, "meta", "modality.json")
    if not os.path.isfile(mj):
        continue
    data_dir = os.path.join(DST, srcname, uuid, "data")
    pqs = []
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if fn.endswith(".parquet"):
                pqs.append(os.path.join(root, fn))
    pqs.sort()
    if not pqs:
        continue
    cols = pq.read_schema(pqs[0]).names
    target = "task_index" if "task_index" in cols else next(
        (c for c in cols if "task" in c.lower()), "task_index")
    m = json.load(open(mj))
    m.setdefault("annotation", {})["task"] = {"original_key": target}
    json.dump(m, open(mj, "w"), indent=2)
    patched += 1
print(f"patched {patched} modality.json files")
PY
echo

# ---------------------------------------------------------------- #
# 5) Rewrite all_robots.yaml from datasets.yaml + DST mirror
# ---------------------------------------------------------------- #
echo "==== writing $INVENTORY ===="
python - "$DATASETS_YAML" "$INVENTORY" "$DST" <<'PY'
import sys, os, yaml, collections

DATASETS_YAML, INV, DST = sys.argv[1], sys.argv[2], sys.argv[3]

# canonical embodiment tag order + source-side dirname
ROBOTS = collections.OrderedDict([
    ("astribots1",   "AstribotS1"),
    ("dualur5e",     "DualUR5e"),
    ("gr2",          "GR2"),
    ("genie1",       "Genie1"),
    ("qinlongros1",  "QinLongROS1"),
    ("qinlongros2",  "QinLongROS2"),
    ("tianji",       "TIANJI"),
    ("zhiyuana2",    "ZhiYuanA2"),
    ("arx_loong",    "arx_loong"),
    ("cobotmagic",   "cobotmagic"),
    ("fr3",          "fr3"),
    ("lejukuafu",    "lejukuafu"),
    ("xinghaitu_r1", "xinghaitu_r1"),
    ("dwheel",       "Dwheel"),
])
TAG_FIX = {"lejukuaifu": "lejukuafu"}

SRC_PREFIX = "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v2.0"
doc = yaml.safe_load(open(DATASETS_YAML))

inv = {}
for g in (doc.get("datasets") or []):
    raw_tag = g.get("embodiment_tag")
    tag = TAG_FIX.get(raw_tag, raw_tag)
    if tag not in ROBOTS:
        continue
    srcdir = ROBOTS[tag]
    mix = float(g.get("mix_ratio", 1.0))
    paths = []
    for p in (g.get("dataset_paths") or []):
        if not p.startswith(SRC_PREFIX + "/"):
            continue
        rest = p[len(SRC_PREFIX) + 1:].split("/")
        if len(rest) < 2 or rest[0] != srcdir:
            continue
        uuid = rest[1]
        dst_path = os.path.join(DST, srcdir, uuid)
        # only include the path if the GEAR conversion produced modality.json
        if os.path.isfile(os.path.join(dst_path, "meta", "modality.json")):
            paths.append(dst_path)
    inv[tag] = {"weight": mix, "paths": sorted(set(paths))}

out = [
    "# @package _global_",
    "# ============================================================================",
    "# Auto-generated by scripts/data/onboard_curated.sh from datasets.yaml.",
    "#  - weight   = mix_ratio (relative sampling weight from datasets.yaml)",
    "#  - paths    = curated subdirs, mirrored to the DST writable folder",
    "# Re-run onboard_curated.sh whenever datasets.yaml changes.",
    "# ============================================================================",
    "",
    "datasets:",
]
for tag in ROBOTS:
    e = inv.get(tag, {"weight": 1.0, "paths": []})
    out.append(f"  {tag}:")
    out.append(f"    weight: {e['weight']}")
    if e["paths"]:
        out.append("    paths:")
        for p in e["paths"]:
            out.append(f"      - {p}")
    else:
        out.append("    paths: []")
    out.append("")

with open(INV, "w") as f:
    f.write("\n".join(out).rstrip() + "\n")

n_paths = sum(len(v["paths"]) for v in inv.values())
print(f"wrote {INV} with {n_paths} dataset paths across {len(inv)} robots.")
PY
echo

# ---------------------------------------------------------------- #
# 6) Summary
# ---------------------------------------------------------------- #
echo "==== summary ===="
python - "$INVENTORY" <<'PY'
import yaml, sys
d = yaml.safe_load(open(sys.argv[1]))
print(f"{'tag':<14} {'weight':<10} {'#paths':<7}")
print("-" * 35)
total = 0
for tag, v in (d.get("datasets") or {}).items():
    n = len(v.get("paths") or [])
    total += n
    print(f"{tag:<14} {v.get('weight'):<10} {n:<7}")
print("-" * 35)
print(f"{'TOTAL':<14} {'':<10} {total:<7}")
PY
# echo
# echo "Done. Launch training with:"
# echo "    INVENTORY=all_robots BACKBONE=wan22 DATALOADER_NUM_WORKERS=1 \\"
# echo "      bash scripts/train/cotrain_inventory_training.sh"
