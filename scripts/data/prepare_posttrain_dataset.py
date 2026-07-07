#!/usr/bin/env python3
"""Prepare a single LeRobot v2.1 task folder for post-training.

1. Run convert_lerobot_to_gear.py using the robot's MODALITY layout.
2. Write a one-entry inventory YAML pointing at the dataset path.

Usage:
    python scripts/data/prepare_posttrain_dataset.py \
        --dataset-path /workspace2/datasets/lerobotv21/fr3/xxx

    # Optional override when meta/info.json robot_type is wrong:
    python scripts/data/prepare_posttrain_dataset.py \
        --dataset-path /path/to/dataset \
        --robot-tag fr3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from groot.vla.data.schema import EmbodimentTag

REPO_ROOT = Path(__file__).resolve().parents[2]
MODALITY_ROOT = REPO_ROOT / "groot/vla/configs/data/dreamzero/MODALITY"
INVENTORY_DIR = REPO_ROOT / "groot/vla/configs/data/dreamzero/inventory"
CONVERT_SCRIPT = REPO_ROOT / "scripts/data/convert_lerobot_to_gear.py"

# Same relative-key superset as cotrain_inventory.yaml; filtered per robot below.
RELATIVE_ACTION_CANDIDATES = [
    "left_arm_qpos",
    "right_arm_qpos",
    "left_hand_qpos",
    "right_hand_qpos",
    "head_qpos",
    "neck_qpos",
    "waist_qpos",
    "left_leg_qpos",
    "right_leg_qpos",
    "left_leg",
    "right_leg",
    "left_eef",
    "right_eef",
]

# MODALITY folder name -> inventory / training embodiment tag (when they differ).
_MODALITY_FOLDER_TO_EMBODIMENT_TAG: dict[str, str] = {
    "AstribotS1": "astribots1",
    "DualUR5e": "dualur5e",
    "Genie1": "genie1",
    "QinLongROS1": "qinlongros1",
    "QinLongROS2": "qinlongros2",
    "TIANJI": "tianji",
    "ZhiYuanA2": "zhiyuana2",
    "GR2": "gr2",
    "Dwheel": "dwheel",
}


def list_modality_folders(modality_root: Path) -> list[str]:
    if not modality_root.is_dir():
        return []
    return sorted(
        d.name
        for d in modality_root.iterdir()
        if d.is_dir() and (d / "modality.json").is_file()
    )


def read_robot_type_from_dataset(dataset_path: Path) -> str:
    """Read robot_type from dataset meta/info.json."""
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(
            f"Cannot auto-detect robot tag: missing {info_path}. "
            "Pass --robot-tag explicitly."
        )
    info = json.loads(info_path.read_text(encoding="utf-8"))
    robot_type = info.get("robot_type")
    if not robot_type:
        raise SystemExit(
            f"Cannot auto-detect robot tag: 'robot_type' missing in {info_path}. "
            "Pass --robot-tag explicitly."
        )
    return str(robot_type).strip()


def match_modality_folder(robot_type: str, modality_root: Path) -> str:
    """Map info.json robot_type (or CLI tag) to a MODALITY/ subfolder name."""
    available = list_modality_folders(modality_root)
    if robot_type in available:
        return robot_type

    by_lower = {name.lower(): name for name in available}
    matched = by_lower.get(robot_type.lower())
    if matched:
        return matched

    by_embodiment: dict[str, str] = {}
    for folder in available:
        by_embodiment[folder.lower()] = folder
        tag_value = _MODALITY_FOLDER_TO_EMBODIMENT_TAG.get(folder, folder)
        by_embodiment[tag_value.lower()] = folder

    matched = by_embodiment.get(robot_type.lower())
    if matched:
        return matched

    available_text = ", ".join(available) or "(none)"
    raise SystemExit(
        f"robot_type '{robot_type}' is not supported under {modality_root}. "
        f"Available MODALITY folders: {available_text}"
    )


def resolve_embodiment_tag(modality_folder: str) -> str:
    """Map MODALITY folder to the embodiment tag used in inventory / training."""
    tag_value = _MODALITY_FOLDER_TO_EMBODIMENT_TAG.get(modality_folder, modality_folder)
    for tag in EmbodimentTag:
        if tag.value == tag_value or tag.value == tag_value.lower():
            return tag.value
    raise SystemExit(
        f"MODALITY folder '{modality_folder}' has no registered EmbodimentTag "
        f"(resolved tag candidate: {tag_value!r})."
    )


def resolve_robot_tags(
    dataset_path: Path,
    cli_robot_tag: str | None,
    modality_root: Path,
) -> tuple[str, str]:
    """Return (modality_folder, embodiment_tag)."""
    if cli_robot_tag:
        robot_type = cli_robot_tag.strip()
        modality_folder = match_modality_folder(robot_type, modality_root)
        print(
            f"Robot tag (from --robot-tag): {robot_type!r} -> "
            f"MODALITY/{modality_folder}"
        )
    else:
        robot_type = read_robot_type_from_dataset(dataset_path)
        modality_folder = match_modality_folder(robot_type, modality_root)
        print(
            f"Robot tag (auto from meta/info.json): {robot_type!r} -> "
            f"MODALITY/{modality_folder}"
        )

    embodiment_tag = resolve_embodiment_tag(modality_folder)
    print(f"Embodiment tag for training/inventory: {embodiment_tag}")
    return modality_folder, embodiment_tag


def load_key_mappings(modality_path: Path) -> tuple[dict, dict, list[str]]:
    modality = json.loads(modality_path.read_text(encoding="utf-8"))
    state_keys = {
        name: [entry["start"], entry["end"]] for name, entry in modality["state"].items()
    }
    action_keys = {
        name: [entry["start"], entry["end"]] for name, entry in modality["action"].items()
    }
    relative_keys = [k for k in RELATIVE_ACTION_CANDIDATES if k in action_keys and k in state_keys]
    return state_keys, action_keys, relative_keys


def detect_task_column(dataset_path: Path) -> str:
    """Detect language/task column in parquet (LeRobot v2.1 often uses task_index)."""
    parquets = sorted(dataset_path.glob("data/**/*.parquet"))
    if not parquets:
        raise SystemExit(f"No parquet files under {dataset_path}/data")
    cols = pq.read_schema(parquets[0]).names
    if "task_index" in cols:
        return "task_index"
    if "annotation.task" in cols:
        return "annotation.task"
    for col in cols:
        if "task" in col.lower():
            return col
    raise SystemExit(
        f"Cannot detect task column in {parquets[0]}. Columns: {cols}"
    )


def patch_modality_task_key(dataset_path: Path, task_column: str) -> None:
    """Ensure meta/modality.json points annotation.task at the real parquet column."""
    modality_path = dataset_path / "meta" / "modality.json"
    if not modality_path.is_file():
        return
    modality = json.loads(modality_path.read_text(encoding="utf-8"))
    modality.setdefault("annotation", {})["task"] = {"original_key": task_column}
    modality_path.write_text(json.dumps(modality, indent=2) + "\n", encoding="utf-8")
    print(f"Patched {modality_path}: annotation.task -> original_key={task_column!r}")


def run_gear_convert(
    dataset_path: Path,
    embodiment_tag: str,
    state_keys: dict,
    action_keys: dict,
    relative_keys: list[str],
    task_column: str,
    force: bool,
) -> None:
    cmd = [
        sys.executable,
        str(CONVERT_SCRIPT),
        "--dataset-path",
        str(dataset_path),
        "--embodiment-tag",
        embodiment_tag,
        "--state-keys",
        json.dumps(state_keys),
        "--action-keys",
        json.dumps(action_keys),
        "--task-key",
        task_column,
    ]
    if relative_keys:
        cmd.extend(["--relative-action-keys", *relative_keys])
    if force:
        cmd.append("--force")

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def write_inventory(embodiment_tag: str, dataset_path: Path, inventory_path: Path) -> None:
    payload = {
        "datasets": {
            embodiment_tag: {
                "weight": 1.0,
                "paths": [str(dataset_path.resolve())],
            }
        }
    }
    header = (
        "# @package _global_\n"
        "# Auto-generated for post-training (single task dataset).\n\n"
    )
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(
        header + yaml.dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare one LeRobot task for post-training.")
    parser.add_argument("--dataset-path", required=True, help="LeRobot v2.1 task folder")
    parser.add_argument(
        "--robot-tag",
        default=None,
        help="Embodiment tag override (default: read robot_type from meta/info.json)",
    )
    parser.add_argument("--modality-root", type=Path, default=MODALITY_ROOT)
    parser.add_argument(
        "--inventory-path",
        type=Path,
        default=None,
        help="Where to write inventory YAML (default: inventory/posttrain_<tag>_<uuid>.yaml)",
    )
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--force-convert", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path).resolve()
    if not dataset_path.is_dir():
        raise SystemExit(f"Dataset path not found: {dataset_path}")
    if not (dataset_path / "meta" / "info.json").is_file():
        raise SystemExit(f"Missing meta/info.json under {dataset_path}")

    robot_tag = args.robot_tag.strip() if args.robot_tag else None
    modality_folder, embodiment_tag = resolve_robot_tags(
        dataset_path, robot_tag, args.modality_root
    )
    modality_path = args.modality_root / modality_folder / "modality.json"
    state_keys, action_keys, relative_keys = load_key_mappings(modality_path)
    task_column = detect_task_column(dataset_path)
    print(f"Detected task column: {task_column}")

    if not args.skip_convert:
        run_gear_convert(
            dataset_path,
            embodiment_tag,
            state_keys,
            action_keys,
            relative_keys,
            task_column,
            force=args.force_convert,
        )
    elif not (dataset_path / "meta" / "embodiment.json").is_file():
        raise SystemExit(
            f"--skip-convert set but {dataset_path}/meta/embodiment.json is missing"
        )

    patch_modality_task_key(dataset_path, task_column)

    inventory_path = args.inventory_path
    if inventory_path is None:
        inventory_path = INVENTORY_DIR / f"posttrain_{embodiment_tag}_{dataset_path.name}.yaml"
    write_inventory(embodiment_tag, dataset_path, inventory_path)

    inventory_name = inventory_path.stem
    print(f"ROBOT_TAG={embodiment_tag}")
    print(f"MODALITY_FOLDER={modality_folder}")
    print(f"INVENTORY={inventory_name}")
    print(f"INVENTORY_FILE={inventory_path}")
    print(f"DATASET_PATH={dataset_path}")
    print(f"MODALITY={modality_path}")
    print(f"TASK_COLUMN={task_column}")


if __name__ == "__main__":
    main()
