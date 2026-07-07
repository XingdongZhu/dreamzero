# DreamZero 与 GR00T DataLoader 对比及 DreamZero 修改说明

本文档用于解释：

1. DreamZero 原始 DataLoader、GR00T 官方 DataLoader、以及当前修改后的 DreamZero Step-Sharded DataLoader 的加载方式差异。
2. 本次对 DreamZero 做了哪些代码修改、每个修改解决什么问题、修改前后行为有什么不同。

背景问题是：DreamZero 训练时曾出现 `DataLoader worker is killed by signal: Killed`，本质上是 CPU 内存峰值过高导致 worker 被系统杀掉。后续 NCCL/NVLink 报错通常是某个 rank 先失败后的连锁反应。

## 结论概览

| 方案 | Shard 单位 | 视频解码时机 | Shard 内缓存内容 | 内存风险 | 速度特点 |
|---|---|---|---|---|---|
| DreamZero 原始 loader | trajectory / episode 组 | 缓存 shard 时 | 多条 trajectory 的视频帧、parquet、frame map | 遇到超长 episode 时容易爆内存 | 同一 episode 连续解码，局部性较好 |
| GR00T 官方 loader | step/subsequence shard，但按 episode 加载 | 缓存 shard 时加载涉及的完整 episode | 完整 episode DataFrame + 已处理 datapoints | shard 涉及长 episode 时仍有 episode-level 内存峰值 | episode 内复用好，比随机逐样本 seek 更快 |
| DreamZero 第一版 step-sharded 修改 | `(episode_id, step_index)` 样本 shard | 缓存 shard 时逐样本解码 | `SAMPLES_PER_SHARD` 个完整 datapoints | 32 个大视频样本同时 materialize，仍会爆 | 随机 seek 多，且缓存 shard 很慢 |
| DreamZero 当前 lazy step-sharded 修改 | `(episode_id, step_index)` refs shard | yield 单个样本时解码 | 只缓存 sample refs 小数组 | 明显降低 shard 缓存内存峰值 | 更稳但更慢，随机视频 seek 变多 |

当前最终实现不是完全照搬 GR00T，而是针对 DreamZero 大视频 batch 做了更保守的内存优化：shard 只保存轻量 sample refs，真正视频解码和 transform 推迟到每个样本 yield 时执行。

## DreamZero 原始 DataLoader

DreamZero 原始实现主要在：

- `groot/vla/data/dataset/lerobot_sharded.py`
- `ShardedLeRobotSubLangSingleActionChunkDatasetDROID`
- `ShardedLeRobotMixtureDataset`

核心思路是先按 trajectory 组成 shard，然后在 worker 后台缓存整个 shard 的视频帧。

```mermaid
flowchart TD
    A[初始化每个 LeRobot dataset] --> B[generate_shards 按 trajectory 分 shard]
    B --> C[get_all_frames_to_load 预计算每条 trajectory 需要的帧]
    C --> D[MixtureDataset 生成 shard sampling schedule]
    D --> E[DataLoader worker 调用 cache_next_shard]
    E --> F[get_shard 读取 shard 内所有 trajectory parquet]
    F --> G[对 shard 内所有 trajectory 解码需要的视频帧]
    G --> H[缓存 cached_shard / cached_df / frame_indices_map]
    H --> I[遍历 shard 内 step]
    I --> J[get_step_data 从 cached_shard 取窗口帧]
    J --> K[transforms]
    K --> L[yield sample]
```

这个方案的优点是同一个 shard 内视频读取比较连续，数据局部性较好。缺点是 shard 的内存上界跟 episode 长度强相关。如果某个 episode 有一万多帧，worker 缓存 shard 时会一次性占用大量 CPU 内存。

在 8 卡、每卡 `DATALOADER_NUM_WORKERS=2` 的情况下，总共有 16 个 DataLoader worker。每个 worker 还可能有当前 shard 和后台下一个 shard 的预取，因此内存峰值会被放大。

## GR00T 官方 DataLoader

GR00T 官方相关文件：

- `/workspace2/gr00t/gr00t/data/dataset/sharded_single_step_dataset.py`
- `/workspace2/gr00t/gr00t/data/dataset/sharded_mixture_dataset.py`
- `/workspace2/gr00t/gr00t/data/dataset/lerobot_episode_loader.py`

需要注意：GR00T 是 step-level sharding，但不是单样本视频解码。它在 `get_shard()` 里先加载 shard 涉及的 episode，然后从 episode DataFrame 里抽取 step datapoints。

```mermaid
flowchart TD
    A[ShardedSingleStepDataset 初始化] --> B[shard_dataset]
    B --> C[把 episode 的 step_indices 拆成 sub-sequence]
    C --> D[按 shard_size 均衡分配到多个 shard]
    D --> E[ShardedMixtureDataset.__iter__]
    E --> F[cache_next_shard 后台调用 dataset.get_shard]
    F --> G[遍历 shard 内涉及的 episode]
    G --> H[episode_loader[ep_idx]]
    H --> I[读取完整 episode parquet]
    I --> J[_load_video_data np.arange(actual_length)]
    J --> K[解码完整 episode 的视频帧]
    K --> L[从 episode_data 中抽取 step]
    L --> M[processor 处理成 datapoint]
    M --> N[缓存 curr_shard: list datapoints]
    N --> O[yield datapoint]
```

GR00T 的关键特点：

- shard 调度是 step/subsequence 级别，比按整条 trajectory 更均衡。
- 但视频解码仍然是 episode-level：`LeRobotEpisodeLoader.__getitem__()` 会通过 `_load_video_data(episode_id, np.arange(actual_length))` 解码完整 episode。
- `ShardedMixtureDataset.__iter__()` 会后台缓存当前 shard 的完整 datapoints，然后再逐个 yield。

所以 GR00T 不等于“yield 单个样本时才视频解码”。它更像是“step-level 组织 + episode-level 读取 + shard-level datapoint 缓存”。

## 为什么不能直接照搬 GR00T

DreamZero 当前输入比 GR00T 更容易出现 CPU 内存峰值：

- batch size 大：`PER_DEVICE_BATCH_SIZE=144`
- 视频帧多：`33` frames
- 多相机：`3` views
- transform 后多视角会拼成 2x2 画布
- 日志里 action head 收到的张量为 `videos torch.Size([144, 3, 33, 320, 640])`

其中 `320x640` 是三相机经过 2x2 grid 拼接后的尺寸。脚本里的 `IMG_RES_H=160` 是单个 camera view 的 resize 高度，拼接后高度变成 `2 * 160 = 320`，宽度变成 `2 * 320 = 640`。后续 action head 会再根据 Wan2.2 config resize 到 `160x320` 进入 VAE/DiT。

如果像 GR00T 一样在 shard 阶段缓存完整 datapoints，DreamZero 的每个 datapoint 都可能包含较大的视频窗口。`SAMPLES_PER_SHARD=32` 且 16 个 worker 并发时，会导致很多完整视频样本同时驻留在 CPU 内存中。

## DreamZero 第一版修改的问题

第一版 step-sharded 修改新增了 step-level shard，但最初实现中 `get_shard()` 会把 shard 内所有 sample refs 都变成完整 datapoints。

```mermaid
flowchart TD
    A[step shard: 32 个 refs] --> B[get_shard]
    B --> C[for each ref]
    C --> D[get_datapoint]
    D --> E[读取 parquet]
    E --> F[按窗口解码视频]
    F --> G[transforms]
    G --> H[append 到 cached_datapoints]
    H --> I[缓存 32 个完整视频样本]
    I --> J[__iter__ 从 cached_datapoints yield]
```

这个版本解决了“整条超长 trajectory 一次性缓存”的问题，但又引入了新问题：

- `SAMPLES_PER_SHARD=32` 变成“一次缓存 32 个完整视频样本”。
- 每个 worker 都可能同时持有当前 shard 和下一个预取 shard。
- 8 卡 * 2 workers = 16 workers 时，内存峰值仍然很高。
- 日志中 `Cached step shard in 70~110 seconds` 表示 shard 阶段正在做真实视频解码，所以很慢。

这就是为什么改成 step shard 后，最初反而只能跑到约 65 step 就爆内存。

## DreamZero 当前修改后的 Lazy Step-Sharded DataLoader

当前最终实现把 step shard 改成只缓存轻量 sample refs。真正视频解码推迟到 yield 单个样本时。

```mermaid
flowchart TD
    A[初始化 StepShardedLeRobotSubLangSingleActionChunkDatasetDROID] --> B[generate_shards]
    B --> C[生成 np.ndarray refs: episode_id, step_index]
    C --> D[按 samples_per_shard 切分 refs]
    D --> E[StepShardedLeRobotMixtureDataset.__iter__]
    E --> F[cache_next_shard]
    F --> G[get_shard 只 copy refs]
    G --> H[cached_sample_refs]
    H --> I[shuffle refs]
    I --> J[取一个 ref]
    J --> K[get_datapoint episode_id, step_index]
    K --> L[读取/复用该 episode parquet]
    L --> M[计算 language-consistent frame window]
    M --> N[只解码该 sample 需要的 timestamps]
    N --> O[transforms]
    O --> P[yield datapoint]
```

现在日志应该类似：

```text
Staging step shard refs
Staged step shard refs in 0.00 seconds
Rank ..., Wait for step shard refs ... in 0.00 seconds
```

这说明 shard 阶段没有再 decode 视频，只是在准备 `(episode_id, step_index)` 引用。

## 本次代码修改清单

### 1. `lerobot_sharded.py`: 新增 Step-Sharded Single Dataset

新增类：

- `StepShardedLeRobotSubLangSingleActionChunkDatasetDROID`

主要功能：

- 继承原来的 `ShardedLeRobotSubLangSingleActionChunkDatasetDROID`，保留 DreamZero 原本的 state/action/language/video 采样逻辑。
- 重写 `generate_shards()`，把 shard 从 trajectory list 改为 `np.ndarray[(episode_id, step_index)]`。
- 使用 `samples_per_shard` 控制每个 shard refs 数量。
- 使用 `sample_seed` 控制 sample refs 的 shuffle。
- 重写 `get_all_frames_to_load()` 返回 `{}`，跳过旧 loader 初始化时的大型全局帧索引预计算。
- 重写 `get_trajectory_data()`，只按需读取当前 sample 对应 episode 的 parquet，并在 worker 内用 `_parquet_cache` 暂存。
- 重写 `get_video()`，根据当前 sample 的 language-consistent window，只解码该 sample 需要的 timestamps。
- `get_datapoint()` 给样本附加 `_data_loading_info`，保留日志诊断能力。

修改前：

```text
初始化时:
  get_all_frames_to_load 为所有 trajectory 预计算需要加载的帧

缓存 shard 时:
  加载 shard 内完整 trajectory 的视频帧
```

修改后：

```text
初始化时:
  只生成 step refs，不预计算全量 frames_to_load

yield 单样本时:
  读取对应 parquet
  计算当前 sample 需要的窗口
  只 decode 当前 sample 的视频 timestamps
```

### 2. `lerobot_sharded.py`: 新增 Step-Sharded Mixture Dataset

新增类：

- `StepShardedLeRobotMixtureDataset`

主要功能：

- 继承原来的 `ShardedLeRobotMixtureDataset`，复用多 dataset 权重采样、rank/worker shard schedule 等逻辑。
- 重写 `__iter__()`，不再像旧 mixture 那样从 trajectory shard 里重新展开 all_steps。
- 当前实现中，`finish_cache_shard()` 拿到的是 `cached_sample_refs`，不是完整 datapoints。
- `__iter__()` 对 refs 进行 shuffle，然后逐个调用 `dataset.get_datapoint()` 并 yield。

修改前：

```text
dataset.finish_cache_shard()
拿到 cached_shard 视频帧
遍历 shard 内 trajectory
从 cached_shard 中取 step
transform 后 yield
```

修改后：

```text
dataset.finish_cache_shard()
拿到 cached_sample_refs
shuffle refs
每次取一个 ref
单样本 decode + transform
yield
```

### 3. `train/cotrain_inventory_training.sh`: 增加 DataLoader 开关

修改文件：

- `scripts/train/cotrain_inventory_training.sh`

新增环境变量：

```bash
USE_STEP_SHARDED_DATALOADER=${USE_STEP_SHARDED_DATALOADER:-false}
SAMPLES_PER_SHARD=${SAMPLES_PER_SHARD:-32}
```

当启用：

```bash
USE_STEP_SHARDED_DATALOADER=true
```

脚本会追加 Hydra overrides：

```bash
single_dataset_cls=groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotSubLangSingleActionChunkDatasetDROID
mixture_dataset_cls=groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotMixtureDataset.from_mixture_spec
++train_dataset.dataset_kwargs.samples_per_shard=$SAMPLES_PER_SHARD
++train_dataset.dataset_kwargs.sample_seed=$SEED
```

这样可以在不删除旧 loader 的情况下 A/B 测试：

```bash
# 原始 trajectory-sharded loader
bash scripts/train/cotrain_inventory_training.sh

# 新 lazy step-sharded loader
USE_STEP_SHARDED_DATALOADER=true SAMPLES_PER_SHARD=32 bash scripts/train/cotrain_inventory_training.sh
```

### 4. `train/cotrain_inventory_training.sh`: Run Name 增加 DataLoader 标记

新增：

```bash
if [ "$USE_STEP_SHARDED_DATALOADER" = "true" ]; then
    DATALOADER_TAG="step_sharded_sps${SAMPLES_PER_SHARD}"
else
    DATALOADER_TAG="trajectory_sharded"
fi
```

`WANDB_RUN_NAME` 里会带上：

```text
step_sharded_sps32
```

或：

```text
trajectory_sharded
```

这样 checkpoint 目录和 wandb run 可以直接区分使用的是哪种 DataLoader。

### 5. `cotrain_inventory.yaml`: 增加 step-sharded class alias

修改文件：

- `groot/vla/configs/data/dreamzero/cotrain_inventory.yaml`

新增配置项：

```yaml
step_sharded_mixture_dataset_cls: groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotMixtureDataset.from_mixture_spec
step_sharded_single_dataset_cls: groot.vla.data.dataset.lerobot_sharded.StepShardedLeRobotSubLangSingleActionChunkDatasetDROID
step_sharded_samples_per_shard: 32
```

这些 alias 主要用于配置可读性。当前训练脚本实际通过 Hydra overrides 切换 `single_dataset_cls` 和 `mixture_dataset_cls`。

### 6. 数据加载信息日志

前面还做过诊断日志相关修改，涉及：

- `groot/vla/data/dataset/lerobot_sharded.py`
- `groot/vla/model/dreamzero/transform/dreamzero_cotrain.py`
- `groot/vla/experiment/base.py`
- `scripts/train/cotrain_inventory_training.sh`

功能是每个训练 iteration 可以打印去重后的：

```text
(dataset_path, task_id, episode_id)
```

用于定位某个慢 step 或 OOM step 对应的数据来源。

当前脚本默认：

```bash
LOG_DATA_LOADING_INFO=false
```

需要时可以打开：

```bash
LOG_DATA_LOADING_INFO=true bash scripts/train/cotrain_inventory_training.sh
```

## 修改前后行为对比

| 项目 | 修改前 DreamZero | 第一版 Step-Sharded | 当前 Lazy Step-Sharded |
|---|---|---|---|
| shard 内容 | trajectory ids | 完整 datapoints | sample refs |
| 初始化是否预计算全量 frames_to_load | 是 | 最初仍残留，后已跳过 | 否 |
| shard 阶段是否解码视频 | 是 | 是 | 否 |
| yield 单样本时是否解码视频 | 否，从 cached shard 取帧 | 否，从 cached datapoints 取 | 是 |
| 是否容易被单个超长 episode 影响 | 是 | 低一些 | 低 |
| 是否容易因同时缓存多个完整样本 OOM | 中等，取决于 episode shard | 高，`SAMPLES_PER_SHARD` 大时明显 | 低很多 |
| DataLoader 速度 | 较快 | shard cache 很慢 | shard staging 快，但单样本随机 seek 慢 |
| 当前适合目标 | 原始训练 | 不建议继续用 | 内存稳定性优先 |

## 当前日志如何判断是否跑的是新版

如果看到：

```text
Generated ... step shards (samples_per_shard=32, ...)
Staging step shard refs
Staged step shard refs in 0.00 seconds
Wait for step shard refs ... in 0.00 seconds
```

说明当前跑的是 lazy step-sharded loader。

如果看到：

```text
Cached step shard in 80.00 seconds
```

说明跑到的是第一版会预解码 datapoints 的实现，或者代码没有更新到最新。

如果看到：

```text
Caching shard
Cached shard in ...
```

说明跑的是原始 trajectory-sharded loader。

## 当前方案的优缺点

优点：

- 避免整条长 episode 视频帧在 shard 阶段一次性进入内存。
- 避免 `SAMPLES_PER_SHARD=32` 代表 32 个完整大视频样本同时缓存。
- `SAMPLES_PER_SHARD` 现在只控制 refs 调度粒度，内存成本很小。
- 可以用环境变量开关回退旧 loader，风险较低。

缺点：

- 单样本 lazy decode 会增加随机视频 seek。
- 训练速度可能比旧 loader 慢。
- 当前 batch 在进入 action head 前仍然是多视角拼接后的 `320x640`，CPU batch 内存仍然很大。

## 后续可继续优化的方向

1. 按 episode 局部分组 refs，减少随机视频 seek。
2. 做 micro-shard decode，例如一次 decode 2 到 4 个同 episode 或同视频附近的样本，而不是 32 个随机样本。
3. 在 DataLoader 输出前把 2x2 拼接画布提前 resize 到 Wan2.2 目标尺寸 `160x320`，降低 CPU batch 和 queue 内存。
4. 降低 `DATALOADER_NUM_WORKERS` 或 PyTorch prefetch 深度，减少多 worker 同时持有 batch 的内存峰值。
5. 将 `videos torch.Size(...)` 这种调试 print 改成按 rank 或 step 间隔打印，减少日志噪声。

## 推荐运行方式

稳定性优先：

```bash
USE_STEP_SHARDED_DATALOADER=true SAMPLES_PER_SHARD=32 DATALOADER_NUM_WORKERS=1 bash scripts/train/cotrain_inventory_training.sh
```

吞吐优先但仍使用 lazy step-sharded：

```bash
USE_STEP_SHARDED_DATALOADER=true SAMPLES_PER_SHARD=32 DATALOADER_NUM_WORKERS=2 bash scripts/train/cotrain_inventory_training.sh
```

如果再次遇到 DataLoader worker OOM，优先降低：

```bash
DATALOADER_NUM_WORKERS=1
```

再考虑降低：

```bash
SAMPLES_PER_SHARD=16
```

不过在当前 lazy 实现里，`SAMPLES_PER_SHARD` 的内存影响已经远小于第一版，主要影响的是 shard 调度粒度。
