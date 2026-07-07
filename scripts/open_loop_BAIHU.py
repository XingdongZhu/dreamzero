#!/usr/bin/env python3
"""Offline open-loop evaluation for DreamZero on LeRobot v2.1 data.

Loads a model checkpoint directly (no server needed), reads LeRobot dataset
(parquet + MP4), runs inference, and compares predicted vs ground-truth actions.
Robot layout (video/state/action slices) is loaded from MODALITY/{robot_type}/modality.json.

Usage:
    python scripts/open_loop_xinghaitu_r1.py \
        --model_path /path/to/checkpoint \
        --dataset_path /workspace2/eval_results/lerobotv21/xinghaitu_r1/... \
        --device cuda:0 \
        --num_samples 200

    Usage on A800 with 8 GPUs:
    CUDA_VISIBLE_DEVICES=3 MASTER_PORT=29906 \
    python3 /dreamzero_openloop_pipeline/dreamzero/scripts/open_loop_BAIHU.py \
        --model_path /models/zxd/checkpoints/DreamZero-BAIHU/20260603_b200x2_BAIHUv20_all_robots_dreamzero_wan22_full_bs144_nw3_step_sharded_sps32/checkpoint-14000 \
        --dataset_path /workspace2/datasets/lerobotv21/ZhiYuanA2/12804b70c7fa4818aa652c1cb9e79689 \
        --use_dataset_prompt \
        --num_samples 1000 \
        --output_dir /workspace2/eval_results/ZhiYuanA2/12804b70c7fa4818aa652c1cb9e79689_1epoch

    # robot_type is auto-read from {dataset_path}/meta/info.json
    # override manually if needed: --robot_type xinghaitu_r1

Reports (see mse.txt): standard_full_mse, joint_mse (arms/legs, no gripper/hand),
normalized_* (error / (max-min) per dim, GR00T-style).
"""

import torch._dynamo

torch._dynamo.config.disable = True

import argparse
import glob
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tianshou.data import Batch

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

# ---------------------------------------------------------------------------
# Robot layout from MODALITY/{robot_type}/modality.json
# ---------------------------------------------------------------------------

MODALITY_ROOT = (
    Path(__file__).resolve().parents[1]
    / "groot/vla/configs/data/dreamzero/MODALITY"
)

# MODALITY folder name -> EmbodimentTag.value (only when folder name != tag value).
# All 14 robots under MODALITY/:
#   AstribotS1, DualUR5e, Dwheel, GR2, Genie1, QinLongROS1, QinLongROS2, TIANJI,
#   ZhiYuanA2, arx_loong, cobotmagic, fr3, lejukuafu, xinghaitu_r1
# Folders not listed below already match EmbodimentTag via exact name or .lower()
# (e.g. xinghaitu_r1, arx_loong, GR2->gr2, TIANJI->tianji, Dwheel->dwheel).
_FOLDER_TO_EMBODIMENT: dict[str, str] = {
    "AstribotS1": "astribots1",
    "DualUR5e": "dualur5e",
    "Genie1": "genie1",
    "ZhiYuanA2": "zhiyuana2",
}

# Action sub-keys excluded from joint_mse (gripper / hand / velocity / etc.)
_JOINT_EXCLUDE_SUBSTRINGS = (
    "gripper",
    "hand_qpos",
    "quaternion",
    "chassis",
    "robot_vel",
    "robot_angular",
)

DEFAULT_IMAGE_HEIGHT = 160
DEFAULT_IMAGE_WIDTH = 320


@dataclass
class RobotOpenLoopConfig:
    robot_type: str
    embodiment_tag: EmbodimentTag
    video_cameras: dict[str, str]
    state_slices: dict[str, tuple[int, int]]
    action_slices: dict[str, tuple[int, int]]
    action_key_order: list[str]
    joint_flat_dims: list[int]
    modality_path: str

    @property
    def joint_action_keys(self) -> list[str]:
        return [k for k in self.action_key_order if self._is_joint_key(k)]

    def _is_joint_key(self, action_key: str) -> bool:
        short_key = action_key.replace("action.", "")
        return not any(pat in short_key for pat in _JOINT_EXCLUDE_SUBSTRINGS)


def list_available_robot_types(modality_root: Path = MODALITY_ROOT) -> list[str]:
    if not modality_root.is_dir():
        return []
    return sorted(
        d.name
        for d in modality_root.iterdir()
        if d.is_dir() and (d / "modality.json").is_file()
    )


def read_robot_type_from_dataset(dataset_path: str) -> str:
    """Read robot_type from dataset meta/info.json."""
    info_path = os.path.join(dataset_path, "meta", "info.json")
    if not os.path.isfile(info_path):
        raise FileNotFoundError(
            f"Cannot auto-detect robot_type: missing {info_path}. "
            "Pass --robot_type explicitly."
        )
    with open(info_path, encoding="utf-8") as f:
        info = json.load(f)
    robot_type = info.get("robot_type")
    if not robot_type:
        raise ValueError(
            f"Cannot auto-detect robot_type: 'robot_type' missing in {info_path}. "
            "Pass --robot_type explicitly."
        )
    return str(robot_type).strip()


def match_modality_folder_name(
    robot_type: str,
    modality_root: Path = MODALITY_ROOT,
) -> str:
    """Map info.json robot_type to a MODALITY/ subfolder name."""
    available = list_available_robot_types(modality_root)
    if robot_type in available:
        return robot_type

    by_lower = {name.lower(): name for name in available}
    matched = by_lower.get(robot_type.lower())
    if matched:
        return matched

    # info.json may use embodiment tag value (e.g. astribots1) instead of folder name.
    by_embodiment: dict[str, str] = {}
    for folder in available:
        by_embodiment[folder.lower()] = folder
        tag_value = _FOLDER_TO_EMBODIMENT.get(folder, folder)
        by_embodiment[tag_value.lower()] = folder

    matched = by_embodiment.get(robot_type.lower())
    if matched:
        return matched

    available_text = ", ".join(available) or "(none)"
    raise ValueError(
        f"robot_type '{robot_type}' from dataset is not supported under {modality_root}. "
        f"Available: {available_text}"
    )


def resolve_robot_type(
    dataset_path: str,
    cli_robot_type: str | None,
    modality_root: Path = MODALITY_ROOT,
) -> str:
    """Resolve MODALITY folder name from CLI override or dataset meta/info.json."""
    if cli_robot_type:
        return match_modality_folder_name(cli_robot_type, modality_root)
    dataset_robot_type = read_robot_type_from_dataset(dataset_path)
    return match_modality_folder_name(dataset_robot_type, modality_root)


def resolve_embodiment_tag(robot_type: str) -> EmbodimentTag:
    tag_value = _FOLDER_TO_EMBODIMENT.get(robot_type, robot_type)
    for tag in EmbodimentTag:
        if tag.value == tag_value or tag.value == tag_value.lower():
            return tag
    raise ValueError(
        f"Unknown robot_type '{robot_type}'. "
        f"Expected a folder under {MODALITY_ROOT} with a matching EmbodimentTag."
    )


def load_robot_config(
    robot_type: str,
    modality_root: Path = MODALITY_ROOT,
) -> RobotOpenLoopConfig:
    modality_path = modality_root / robot_type / "modality.json"
    if not modality_path.is_file():
        available = ", ".join(list_available_robot_types(modality_root)) or "(none)"
        raise FileNotFoundError(
            f"modality.json not found for robot_type='{robot_type}': {modality_path}\n"
            f"Available robot types: {available}"
        )

    with open(modality_path, encoding="utf-8") as f:
        modality = json.load(f)

    video_cameras = {
        f"video.{short_key}": meta["original_key"]
        for short_key, meta in modality["video"].items()
    }

    state_slices: dict[str, tuple[int, int]] = {}
    for short_key, meta in modality["state"].items():
        state_slices[f"state.{short_key}"] = (meta["start"], meta["end"])

    action_slices: dict[str, tuple[int, int]] = {}
    action_key_order: list[str] = []
    for short_key, meta in modality["action"].items():
        full_key = f"action.{short_key}"
        action_slices[full_key] = (meta["start"], meta["end"])
        action_key_order.append(full_key)

    joint_flat_dims: list[int] = []
    offset = 0
    for key in action_key_order:
        start, end = action_slices[key]
        dim_count = end - start
        if not any(pat in key.replace("action.", "") for pat in _JOINT_EXCLUDE_SUBSTRINGS):
            joint_flat_dims.extend(range(offset, offset + dim_count))
        offset += dim_count

    embodiment_tag = resolve_embodiment_tag(robot_type)
    return RobotOpenLoopConfig(
        robot_type=robot_type,
        embodiment_tag=embodiment_tag,
        video_cameras=video_cameras,
        state_slices=state_slices,
        action_slices=action_slices,
        action_key_order=action_key_order,
        joint_flat_dims=joint_flat_dims,
        modality_path=str(modality_path),
    )


def _get_expected_video_resolution(policy) -> tuple[int, int]:
    """(height, width) expected by eval_transform VideoToTensor (metadata is W×H)."""
    from groot.vla.data.transform.base import ComposedModalityTransform

    eval_transform = getattr(policy, "eval_transform", None)
    if eval_transform is None or not isinstance(eval_transform, ComposedModalityTransform):
        return (DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH)
    for t in eval_transform.transforms:
        res = getattr(t, "original_resolutions", None)
        if res:
            w, h = next(iter(res.values()))
            return (int(h), int(w))
    return (DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH)


def _resize_frame(frame: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if frame.shape[0] == target_h and frame.shape[1] == target_w:
        return frame
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Dataset reader (LeRobot v2.1 chunked format)
# ---------------------------------------------------------------------------

class LeRobotOpenLoopDataset:
    """Reads LeRobot-style chunked parquet + MP4."""

    def __init__(self, dataset_path: str, config: RobotOpenLoopConfig):
        self.root = dataset_path
        self.config = config

        data_dir = os.path.join(dataset_path, "data")
        parquet_files = sorted(glob.glob(os.path.join(data_dir, "**", "episode_*.parquet"), recursive=True))
        if not parquet_files:
            raise FileNotFoundError(f"No episode_*.parquet found under {data_dir}")

        self.episodes = []
        self.cum_lengths = [0]
        for pf in parquet_files:
            table = pq.read_table(pf)
            self.episodes.append(table)
            self.cum_lengths.append(self.cum_lengths[-1] + table.num_rows)
        self.total_rows = self.cum_lengths[-1]

        videos_root = os.path.join(dataset_path, "videos")
        self.video_dirs = {}
        for server_key, folder_name in config.video_cameras.items():
            candidates = sorted(glob.glob(os.path.join(videos_root, "**", folder_name), recursive=True))
            if candidates:
                self.video_dirs[server_key] = candidates[0]

        self.tasks_by_index: dict[int, str] = {}
        tasks_path = os.path.join(dataset_path, "meta", "tasks.jsonl")
        if os.path.isfile(tasks_path):
            with open(tasks_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    self.tasks_by_index[int(row["task_index"])] = str(row["task"])

        print(
            f"LeRobotOpenLoopDataset({config.robot_type}): {len(self.episodes)} episodes, "
            f"{self.total_rows} rows, {len(self.video_dirs)} cameras, "
            f"{len(self.tasks_by_index)} task(s)"
        )
        self._frame_cache: dict[tuple[str, int], np.ndarray] = {}

    def __len__(self):
        return self.total_rows

    def _locate(self, idx):
        for ep in range(len(self.episodes)):
            if idx < self.cum_lengths[ep + 1]:
                return ep, idx - self.cum_lengths[ep]
        raise IndexError(f"Index {idx} out of range ({self.total_rows})")

    def get_state(self, idx) -> np.ndarray:
        ep, row = self._locate(idx)
        return np.array(self.episodes[ep].column("observation.state")[row].as_py(), dtype=np.float64)

    def get_action(self, idx) -> np.ndarray:
        ep, row = self._locate(idx)
        return np.array(self.episodes[ep].column("action")[row].as_py(), dtype=np.float64)

    def get_task(self, idx) -> str:
        ep, row = self._locate(idx)
        table = self.episodes[ep]
        if "task_index" in table.column_names:
            task_index = int(table.column("task_index")[row].as_py())
            if task_index in self.tasks_by_index:
                return self.tasks_by_index[task_index]
        if "annotation.task" in table.column_names:
            return str(table.column("annotation.task")[row].as_py())
        return ""

    def _get_episode_frames(self, server_key: str, ep: int) -> np.ndarray:
        """Decode all frames for one episode (cached). AV1 requires pyav/ffmpeg, not OpenCV."""
        key = (server_key, ep)
        if key in self._frame_cache:
            return self._frame_cache[key]
        mp4 = os.path.join(self.video_dirs[server_key], f"episode_{ep:06d}.mp4")
        container = av.open(mp4)
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        container.close()
        if not frames:
            raise RuntimeError(f"No frames decoded from {mp4}")
        stacked = np.stack(frames)
        self._frame_cache[key] = stacked
        return stacked

    def get_frame(self, idx, server_key) -> np.ndarray:
        """Read one video frame → (H, W, 3) uint8 RGB."""
        ep, row = self._locate(idx)
        frames = self._get_episode_frames(server_key, ep)
        if row >= len(frames):
            raise RuntimeError(
                f"Frame index {row} out of range ({len(frames)}) for episode {ep}, {server_key}"
            )
        return frames[row]


# ---------------------------------------------------------------------------
# Observation builder
# ---------------------------------------------------------------------------

def build_obs(
    dataset: LeRobotOpenLoopDataset,
    idx: int,
    prompt: str,
    target_h: int,
    target_w: int,
) -> dict:
    """Build an obs dict matching what GrootSimPolicy expects."""
    config = dataset.config
    obs = {}

    for server_key in dataset.video_dirs:
        frame = dataset.get_frame(idx, server_key)
        frame = _resize_frame(frame, target_h, target_w)
        obs[server_key] = frame[np.newaxis, ...].astype(np.uint8)  # (1, H, W, C)

    state = dataset.get_state(idx)
    for key, (start, end) in config.state_slices.items():
        obs[key] = state[start:end].reshape(1, -1).astype(np.float64)  # (1, D)

    obs["annotation.task"] = prompt

    return obs


def get_gt_action_dict(dataset: LeRobotOpenLoopDataset, idx: int) -> dict:
    """Split the flat GT action vector into per-key arrays."""
    config = dataset.config
    action_flat = dataset.get_action(idx)
    gt = {}
    for key in config.action_key_order:
        s, e = config.action_slices[key]
        gt[key] = action_flat[s:e]
    return gt


def get_action_horizon(policy) -> int:
    action_head = policy.trained_model.action_head
    horizon = getattr(action_head, "action_horizon", None)
    if horizon is None:
        horizon = getattr(action_head.config, "action_horizon", 24)
    return int(horizon)


def load_action_norm_params_from_metadata(
    model_path: str,
    config: RobotOpenLoopConfig,
) -> dict[str, dict[str, np.ndarray]]:
    """Load per-key min/max from checkpoint metadata (GR00T processor norm_params equivalent)."""
    meta_path = os.path.join(model_path, "experiment_cfg", "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        action_stats = json.load(f)[config.embodiment_tag.value]["statistics"]["action"]
    params: dict[str, dict[str, np.ndarray]] = {}
    for key in config.action_key_order:
        short_key = key.replace("action.", "")
        stats = action_stats[short_key]
        params[short_key] = {
            "min": np.asarray(stats["min"], dtype=np.float32),
            "max": np.asarray(stats["max"], dtype=np.float32),
        }
    return params


def build_action_scale_across_time(
    action_norm_params: dict[str, dict[str, np.ndarray]],
    action_keys: list[str],
    actual_steps: int,
    action_horizon: int,
    horizon_step: int = 0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Build (T, D) per-dim scales from min/max, mirroring GR00T open_loop_eval."""
    scale_chunks: list[np.ndarray] = []
    for key in action_keys:
        if key not in action_norm_params:
            raise KeyError(f"Action norm params for key '{key}' not found.")

        min_values = np.asarray(action_norm_params[key]["min"], dtype=np.float32)
        max_values = np.asarray(action_norm_params[key]["max"], dtype=np.float32)
        key_scale = np.maximum(max_values - min_values, eps)

        if key_scale.ndim == 0:
            key_scale = key_scale.reshape(1)

        if key_scale.ndim == 1:
            key_scale_across_time = np.broadcast_to(
                key_scale[None, :], (actual_steps, key_scale.shape[0])
            )
        elif key_scale.ndim == 2:
            scale_horizon = key_scale.shape[0]
            if action_horizon > scale_horizon:
                print(
                    f"WARNING: action_horizon {action_horizon} exceeds norm horizon "
                    f"{scale_horizon} for key '{key}'; using modulo indexing."
                )
            effective_horizon = min(action_horizon, scale_horizon)
            # Per-step open-loop always compares horizon step `horizon_step`.
            row_index = horizon_step % effective_horizon
            key_scale_across_time = np.broadcast_to(
                key_scale[row_index][None, :], (actual_steps, key_scale.shape[1])
            )
        else:
            raise ValueError(
                f"Action norm scale for key '{key}' must be 1D or 2D, got shape {key_scale.shape}."
            )

        scale_chunks.append(key_scale_across_time)

    return np.concatenate(scale_chunks, axis=-1)


def compute_error_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((pred - gt) ** 2))
    mae = float(np.mean(np.abs(pred - gt)))
    return mse, mae


def compute_normalized_error_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    action_scale: np.ndarray,
) -> tuple[float, float]:
    normalized_error = (pred - gt) / action_scale
    mse = float(np.mean(normalized_error ** 2))
    mae = float(np.mean(np.abs(normalized_error)))
    return mse, mae


def compute_per_key_standard_mse(
    stacked_preds: dict[str, np.ndarray],
    stacked_gts: dict[str, np.ndarray],
    keys: list[str],
) -> dict[str, float]:
    return {
        k: float(np.mean((stacked_preds[k] - stacked_gts[k]) ** 2))
        for k in keys
    }


def compute_per_dim_standard_mse(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.mean((pred - gt) ** 2, axis=0)


def compute_per_key_normalized_mse(
    stacked_preds: dict[str, np.ndarray],
    stacked_gts: dict[str, np.ndarray],
    keys: list[str],
    action_scale: np.ndarray,
) -> dict[str, float]:
    offset = 0
    per_key: dict[str, float] = {}
    for k in keys:
        dim = stacked_preds[k].shape[1]
        scale_k = action_scale[:, offset:offset + dim]
        mse, _ = compute_normalized_error_metrics(stacked_preds[k], stacked_gts[k], scale_k)
        per_key[k] = mse
        offset += dim
    return per_key


def compute_per_dim_normalized_mse(
    pred: np.ndarray,
    gt: np.ndarray,
    action_scale: np.ndarray,
) -> np.ndarray:
    normalized_error = (pred - gt) / action_scale
    return np.mean(normalized_error ** 2, axis=0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_plots(all_preds, all_gts, key_names, output_dir):
    """Plot pred vs gt for each action dimension across all keys."""
    pred_flat = np.concatenate([all_preds[k] for k in key_names], axis=-1)
    gt_flat = np.concatenate([all_gts[k] for k in key_names], axis=-1)
    dim = pred_flat.shape[1]
    mse_dim = np.mean((pred_flat - gt_flat) ** 2, axis=0)

    for d in range(dim):
        plt.figure(figsize=(10, 4))
        plt.plot(gt_flat[:, d], label="gt", alpha=0.8)
        plt.plot(pred_flat[:, d], label="pred", alpha=0.8)
        plt.title(f"Action dim {d}  (MSE={mse_dim[d]:.6f})")
        plt.xlabel("sample index")
        plt.ylabel("value")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"action_dim_{d}.png"), dpi=150)
        plt.close()

    ncols = 4
    nrows = (dim + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    overall_mse = float(np.mean(mse_dim))
    fig.suptitle(f"All action dims  (overall MSE={overall_mse:.6f})", fontsize=14)
    for d in range(dim):
        ax = axes[d // ncols][d % ncols]
        ax.plot(gt_flat[:, d], label="gt", alpha=0.7, lw=0.8)
        ax.plot(pred_flat[:, d], label="pred", alpha=0.7, lw=0.8)
        ax.set_title(f"dim {d} (MSE={mse_dim[d]:.4f})", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)
        if d == 0:
            ax.legend(fontsize=7)
    for d in range(dim, nrows * ncols):
        axes[d // ncols][d % ncols].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, "all_action_dims.png"), dpi=200)
    plt.close(fig)

    fig2, axes2 = plt.subplots(1, len(key_names), figsize=(5 * len(key_names), 4), squeeze=False)
    for i, k in enumerate(key_names):
        ax = axes2[0][i]
        p, g = all_preds[k], all_gts[k]
        for d in range(p.shape[1]):
            ax.plot(g[:, d], "--", alpha=0.5, lw=0.8)
            ax.plot(p[:, d], alpha=0.7, lw=0.8)
        key_mse = float(np.mean((p - g) ** 2))
        ax.set_title(f"{k}\nMSE={key_mse:.6f}", fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)
    fig2.suptitle("Per-key pred (solid) vs gt (dashed)", fontsize=12)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(os.path.join(output_dir, "per_key_summary.png"), dpi=200)
    plt.close(fig2)

    return mse_dim, overall_mse


def build_wan_overrides(args) -> list[str] | None:
    """Point Wan submodules to local files (avoid HuggingFace download)."""
    overrides: list[str] = []
    if args.wan_ckpt_dir:
        wan = args.wan_ckpt_dir
        overrides.extend(
            [
                f"action_head_cfg.config.text_encoder_cfg.text_encoder_pretrained_path={wan}/models_t5_umt5-xxl-enc-bf16.pth",
                f"action_head_cfg.config.vae_cfg.vae_pretrained_path={wan}/Wan2.2_VAE.pth",
                f"action_head_cfg.config.diffusion_model_cfg.diffusion_model_pretrained_path={wan}",
            ]
        )
    if args.image_encoder_path:
        overrides.append(
            f"action_head_cfg.config.image_encoder_cfg.image_encoder_pretrained_path={args.image_encoder_path}"
        )
    return overrides or None


def resolve_tokenizer_path(args) -> str | None:
    if args.tokenizer_path:
        return args.tokenizer_path
    if args.wan_ckpt_dir:
        candidate = os.path.join(args.wan_ckpt_dir, "google", "umt5-xxl")
        if os.path.isdir(candidate):
            return candidate
    default = "/models/zxd/checkpoints/Wan2.1-I2V-14B-480P/google/umt5-xxl"
    if os.path.isdir(default):
        return default
    return None


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(args):
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    modality_root = Path(args.modality_root) if args.modality_root else MODALITY_ROOT
    robot_type = resolve_robot_type(args.dataset_path, args.robot_type, modality_root)
    if args.robot_type:
        print(f"Robot type (from --robot_type): {args.robot_type} -> {robot_type}")
    else:
        dataset_robot_type = read_robot_type_from_dataset(args.dataset_path)
        print(
            f"Robot type (auto from meta/info.json): {dataset_robot_type} -> {robot_type}"
        )
    config = load_robot_config(robot_type, modality_root)
    print(f"Robot type: {config.robot_type} (embodiment={config.embodiment_tag.value})")
    print(f"Modality config: {config.modality_path}")
    print(f"Video keys: {list(config.video_cameras.keys())}")
    print(f"Action keys: {config.action_key_order}")
    print(f"Joint dims for MSE: {config.joint_flat_dims}")

    model_overrides = build_wan_overrides(args)
    tokenizer_path = resolve_tokenizer_path(args)
    if tokenizer_path:
        print(f"Tokenizer path: {tokenizer_path}")
    else:
        print("WARNING: no local tokenizer_path; may try HuggingFace (needs network)")
    print(f"Loading model from {args.model_path} ...")
    policy = GrootSimPolicy(
        embodiment_tag=config.embodiment_tag,
        model_path=args.model_path,
        device=args.device,
        model_config_overrides=model_overrides,
        tokenizer_path_override=tokenizer_path,
    )
    print("Model loaded.")

    target_h, target_w = _get_expected_video_resolution(policy)
    print(f"Resizing dataset video to {target_w}x{target_h} (model eval_transform resolution)")

    dataset = LeRobotOpenLoopDataset(args.dataset_path, config)
    os.makedirs(args.output_dir, exist_ok=True)

    num = min(args.num_samples, len(dataset))
    preds_per_key = {k: [] for k in config.action_key_order}
    gts_per_key = {k: [] for k in config.action_key_order}
    times = []

    print(f"\nEvaluating {num} samples (start={args.start_idx}) ...")
    print("-" * 60)

    for i in range(num):
        idx = args.start_idx + i

        prompt = args.prompt
        if args.use_dataset_prompt:
            task = dataset.get_task(idx)
            if task:
                prompt = task

        obs = build_obs(dataset, idx, prompt, target_h, target_w)

        t0 = time.perf_counter()
        with torch.inference_mode():
            result, _ = policy.lazy_joint_forward_causal(Batch(obs=obs))
        elapsed = time.perf_counter() - t0
        times.append(elapsed)

        gt = get_gt_action_dict(dataset, idx)

        for k in config.action_key_order:
            if k in result.act:
                pred_val = result.act[k]
                if isinstance(pred_val, torch.Tensor):
                    pred_val = pred_val.cpu().numpy()
                pred_val = np.atleast_1d(pred_val[0]).flatten()
                preds_per_key[k].append(pred_val)
                gts_per_key[k].append(gt[k])

        if i % args.log_every == 0:
            if i == 0:
                print(f"  Action keys in output: {list(result.act.keys())}")
                for k in config.action_key_order:
                    if k in result.act:
                        v = result.act[k]
                        shape = v.shape if hasattr(v, "shape") else "?"
                        print(f"    {k}: pred_shape={shape}, gt_shape={gt[k].shape}")
            prompt_preview = prompt[:60] + ("..." if len(prompt) > 60 else "")
            print(f"  [{i:>5d}/{num}] idx={idx} infer={elapsed:.3f}s prompt={prompt_preview!r}")

    valid_keys = [k for k in config.action_key_order if len(preds_per_key[k]) > 0]
    if not valid_keys:
        print("No predictions!")
        return

    stacked_preds = {k: np.stack(preds_per_key[k]) for k in valid_keys}
    stacked_gts = {k: np.stack(gts_per_key[k]) for k in valid_keys}

    pred_all = np.concatenate([stacked_preds[k] for k in valid_keys], axis=-1)
    gt_all = np.concatenate([stacked_gts[k] for k in valid_keys], axis=-1)

    standard_full_mse, standard_full_mae = compute_error_metrics(pred_all, gt_all)
    joint_mse, joint_mae = compute_error_metrics(
        pred_all[:, config.joint_flat_dims], gt_all[:, config.joint_flat_dims]
    )
    normalized_full_mse = None
    normalized_joint_mse = None
    action_scale = None
    if args.normalized_mse:
        short_keys = [k.replace("action.", "") for k in config.action_key_order]
        action_horizon = get_action_horizon(policy)
        action_norm_params = load_action_norm_params_from_metadata(args.model_path, config)
        action_scale = build_action_scale_across_time(
            action_norm_params=action_norm_params,
            action_keys=short_keys,
            actual_steps=pred_all.shape[0],
            action_horizon=action_horizon,
            horizon_step=0,
        )
        normalized_full_mse, _ = compute_normalized_error_metrics(pred_all, gt_all, action_scale)
        normalized_joint_mse, _ = compute_normalized_error_metrics(
            pred_all[:, config.joint_flat_dims],
            gt_all[:, config.joint_flat_dims],
            action_scale[:, config.joint_flat_dims],
        )

    per_key_standard_mse = compute_per_key_standard_mse(stacked_preds, stacked_gts, valid_keys)
    per_dim_standard_mse = compute_per_dim_standard_mse(pred_all, gt_all)
    per_key_normalized_mse: dict[str, float] | None = None
    per_dim_normalized_mse: np.ndarray | None = None
    if action_scale is not None:
        per_key_normalized_mse = compute_per_key_normalized_mse(
            stacked_preds, stacked_gts, valid_keys, action_scale
        )
        per_dim_normalized_mse = compute_per_dim_normalized_mse(pred_all, gt_all, action_scale)

    print(f"\n{'=' * 60}")
    print(f"ALL MSE (standard_full):      {standard_full_mse:.6f}")
    print(f"关节 MSE (joint, no gripper): {joint_mse:.6f}")
    if normalized_full_mse is not None:
        print(f"Normalized ALL MSE:           {normalized_full_mse:.6f}")
        print(f"Normalized joint MSE:         {normalized_joint_mse:.6f}")
    print(f"Avg inference time:           {np.mean(times):.4f}s")
    print("Per-key MSE (standard / normalized):")
    for k in valid_keys:
        line = f"  {k}: standard={per_key_standard_mse[k]:.6f}"
        if per_key_normalized_mse is not None:
            line += f", normalized={per_key_normalized_mse[k]:.6f}"
        print(line)
    print(f"{'=' * 60}")

    mse_dim, _ = save_plots(stacked_preds, stacked_gts, valid_keys, args.output_dir)

    with open(os.path.join(args.output_dir, "mse.txt"), "w", encoding="utf-8") as f:
        f.write(f"robot_type,{config.robot_type}\n")
        f.write(f"embodiment_tag,{config.embodiment_tag.value}\n")
        f.write(f"modality_path,{config.modality_path}\n")
        f.write(f"overall_mse,{standard_full_mse}\n")
        f.write(f"standard_full_mse,{standard_full_mse}\n")
        f.write(f"standard_full_mae,{standard_full_mae}\n")
        f.write(f"joint_mse,{joint_mse}\n")
        f.write(f"joint_mae,{joint_mae}\n")
        for k in valid_keys:
            f.write(f"standard_{k},{per_key_standard_mse[k]}\n")
        for d, v in enumerate(per_dim_standard_mse):
            f.write(f"standard_dim_{d},{v}\n")
        f.write(f"normalized_mse,{args.normalized_mse}\n")
        if normalized_full_mse is not None:
            f.write(f"normalized_full_mse,{normalized_full_mse}\n")
            f.write(f"normalized_joint_mse,{normalized_joint_mse}\n")
        if per_key_normalized_mse is not None:
            for k in valid_keys:
                f.write(f"normalized_{k},{per_key_normalized_mse[k]}\n")
        if per_dim_normalized_mse is not None:
            for d, v in enumerate(per_dim_normalized_mse):
                f.write(f"normalized_dim_{d},{v}\n")

    print(f"Results saved to {os.path.abspath(args.output_dir)}/")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--model_path",
        required=True,
        help="Checkpoint dir (config.json, model shards, experiment_cfg/)",
    )
    p.add_argument(
        "--robot_type",
        default=None,
        help="Robot folder under MODALITY/. Default: read robot_type from dataset meta/info.json",
    )
    p.add_argument(
        "--modality_root",
        default=None,
        help=f"Override MODALITY root (default: {MODALITY_ROOT})",
    )
    p.add_argument(
        "--dataset_path",
        required=True,
        help="Root of LeRobot dataset (data/, videos/, meta/)",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt", default="Perform the task.")
    p.add_argument(
        "--use_dataset_prompt",
        action="store_true",
        help="Read task text from meta/tasks.jsonl via task_index",
    )
    p.add_argument("--num_samples", type=int, default=300)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--output_dir", default="results_xinghaitu_r1")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument(
        "--normalized-mse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report normalized MSE using metadata min/max scales (GR00T-style)",
    )
    p.add_argument(
        "--wan_ckpt_dir",
        default="/models/zxd/checkpoints/Wan2.2-TI2V-5B",
        help="Local Wan2.2-TI2V-5B dir (T5 + VAE + DiT). Avoids HuggingFace download.",
    )
    p.add_argument(
        "--image_encoder_path",
        default="/models/zxd/checkpoints/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        help="Local CLIP image encoder .pth (Wan2.1-I2V image encoder)",
    )
    p.add_argument(
        "--tokenizer_path",
        default="/models/zxd/checkpoints/Wan2.2-TI2V-5B/google/umt5-xxl",
        help="Local umt5-xxl tokenizer dir (overrides experiment_cfg zhr paths)",
    )
    main_args = p.parse_args()
    evaluate(main_args)


if __name__ == "__main__":
    main()
