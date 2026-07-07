#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from collections import OrderedDict


def list_subdirs(dir_path):
    if not os.path.isdir(dir_path):
        print(f"[WARN] 目录不存在，跳过: {dir_path}")
        return []

    return sorted([
        name for name in os.listdir(dir_path)
        if os.path.isdir(os.path.join(dir_path, name))
    ])


def resolve_robot_dirs(robot_name: str, config: dict, data_roots: list[str]) -> list[str]:
    """
    返回该机型需要扫描的目录列表（每个目录下的一层子目录视为 uuid 数据集）。

    优先级:
      1. config['root_dirs']  — 显式多个路径
      2. config['root_dir']   — 显式单个路径
      3. config['data_roots'] 或全局 data_roots + folder/robot_name
    """
    if "root_dirs" in config:
        return list(config["root_dirs"])
    if "root_dir" in config:
        return [config["root_dir"]]

    folder = config.get("folder", robot_name)
    roots = config.get("data_roots", data_roots)
    return [os.path.join(root, folder) for root in roots]


def collect_dataset_paths(robot_name: str, config: dict, data_roots: list[str]) -> list[str]:
    """从多个根目录收集 uuid 路径，去重并保持顺序。"""
    paths: list[str] = []
    seen: set[str] = set()

    for root_dir in resolve_robot_dirs(robot_name, config, data_roots):
        for subdir in list_subdirs(root_dir):
            path = os.path.join(root_dir, subdir)
            if path in seen:
                continue
            seen.add(path)
            paths.append(path)

    return paths


def main():
    # 可配置多个数据根目录；同一机型在多个根下目录名需一致（或用 folder / root_dirs 覆盖）
    data_roots = [
        "/qinglong_datasets/qinglong/lerobotv21/BAIHU_v2.0",
        "/workspace2/eval_results/lerobotv21",
    ]
    output_yaml = "/dreamzero_openloop_pipeline/dreamzero/datasets_20260612.yaml"

    # OrderedDict key = 默认目录名（data_root/<key>）；mix_ratio 需要按需手动更新
    robot_configs = OrderedDict({
        "arx_loong": {
            "embodiment_tag": "arx_loong",
            "mix_ratio": 0.2,
        },
        "AstribotS1": {
            "embodiment_tag": "astribots1",
            "mix_ratio": 3.9,
        },
        "cobotmagic": {
            "embodiment_tag": "cobotmagic",
            "mix_ratio": 5.3,
        },
        "DualUR5e": {
            "embodiment_tag": "dualur5e",
            "mix_ratio": 2.6,
        },
        "Dwheel": {
            "embodiment_tag": "dwheel",
            "mix_ratio": 3.5,
        },
        "fr3": {
            "embodiment_tag": "fr3",
            "mix_ratio": 0.7,
        },
        "Genie1": {
            "embodiment_tag": "genie1",
            "mix_ratio": 44,
        },
        "GR2": {
            "embodiment_tag": "gr2",
            "mix_ratio": 9.9,
        },
        "lejukuafu": {
            "embodiment_tag": "lejukuafu",
            "mix_ratio": 4.1,
        },
        "QinLongROS1": {
            "embodiment_tag": "qinlongros1",
            "mix_ratio": 8.4,
        },
        "QinLongROS2": {
            "embodiment_tag": "qinlongros2",
            "mix_ratio": 1.1,
        },
        "TIANJI": {
            "embodiment_tag": "tianji",
            "mix_ratio": 0.3,
        },
        "xinghaitu_r1": {
            "embodiment_tag": "xinghaitu_r1",
            "mix_ratio": 9.3,
        },
        "ZhiYuanA2": {
            "embodiment_tag": "zhiyuana2",
            "mix_ratio": 6.7,
        },
    })

    lines = []
    lines.append("datasets:")

    for robot_name, config in robot_configs.items():
        paths = collect_dataset_paths(robot_name, config, data_roots)
        if not paths:
            continue

        lines.append("  - dataset_paths:")
        for path in paths:
            lines.append(f'      - "{path}"')

        lines.append(f'    embodiment_tag: "{config["embodiment_tag"]}"')
        lines.append(f'    mix_ratio: {config["mix_ratio"]}')
        lines.append("")

        print(f"[INFO] {config['embodiment_tag']}: {len(paths)} paths")

    with open(output_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    print(f"[INFO] YAML 已生成: {output_yaml}")


if __name__ == "__main__":
    main()
