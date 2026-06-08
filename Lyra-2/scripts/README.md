# Custom Trajectory 预处理脚本

本目录提供 Lyra 2.0 **Custom Trajectory** 推理前的数据预处理脚本，用于从单张图片生成 `trajectory.npz`、`captions.json`、`scene_caption.txt` 和 `first_frame.png`。

底层均由 `generate_custom_traj_data.py` 实现；两个 Shell 脚本针对不同使用场景做了参数封装。

## 环境要求

- 已创建并激活 conda 环境 `lyra2`（可通过 `CONDA_ENV` 覆盖）
- 在 **Lyra-2 项目根目录** 下运行（脚本会自动 `cd` 到根目录并设置 `PYTHONPATH`）
- 可选 GPU：启用 DA3 深度估计（`USE_DA3=1`）时需要 CUDA

## 输出文件说明

| 文件 | 说明 |
|------|------|
| `trajectory.npz` | 相机轨迹（`w2c`、`intrinsics`、图像尺寸） |
| `captions.json` | 按帧索引分块的文本提示（key 为 `0, 81, 161, ...`） |
| `scene_caption.txt` | 场景级描述 |
| `first_frame.png` | 首帧图像副本 |
| `README.txt` | 生成参数的 JSON 元数据 |

---

## prepare_custom_traj.sh

**用途**：通用相机轨迹预处理。需要提供场景描述文本（`.txt`），适合平移、缩放、自定义轨迹等场景。

### 基本用法

```bash
# 默认：assets/tanks/tank_0000.png → assets/tanks/custom_traj
./scripts/prepare_custom_traj.sh

# 指定输入图片与输出目录
INPUT_IMAGE=assets/indoor/coffee/coffee_shop_interior.jpg \
OUTPUT_DIR=assets/indoor/coffee \
./scripts/prepare_custom_traj.sh
```

### 场景描述（Caption）

脚本会查找与图片同名的 `.txt` 文件作为场景描述，例如 `coffee_shop_interior.jpg` 对应 `coffee_shop_interior.txt`。

也可手动指定：

```bash
CAPTION_TXT=assets/indoor/coffee/scene_caption.txt \
INPUT_IMAGE=assets/indoor/coffee/coffee_shop_interior.jpg \
OUTPUT_DIR=assets/indoor/coffee \
./scripts/prepare_custom_traj.sh
```

### 常用环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `INPUT_IMAGE` | `assets/tanks/tank_0000.png` | 输入首帧图片 |
| `OUTPUT_DIR` | `assets/tanks/custom_traj` | 输出目录 |
| `CAPTION_TXT` | `<图片同目录>/<stem>.txt` | 场景描述文本 |
| `NUM_FRAMES` | `481` | 推理帧数（建议 `1+80*k`：81, 161, 241, …） |
| `TRAJECTORY` | `horizontal` | 轨迹类型（见下方） |
| `DIRECTION` | `right` | 方向：`left` / `right` / `up` / `down` |
| `STRENGTH` | `0.5` | 轨迹幅度（推理时可配合 `--pose_scale` 微调） |
| `USE_DA3` | `0` | 设为 `1` 启用 DA3 深度估计（需 GPU） |
| `FOCAL_SCALE` | `1.1` | 未使用 DA3 时的焦距启发值 |
| `CENTER_DEPTH` | （空） | 手动指定场景深度尺度 |
| `TRAJ_FRAMES` | （空，自动） | 写入 npz 的帧数，默认 `max(num_frames, 500)` |

### 轨迹类型示例

```bash
# 水平平移
TRAJECTORY=horizontal DIRECTION=right STRENGTH=0.5 ./scripts/prepare_custom_traj.sh

# 水平缩放
TRAJECTORY=horizontal_zoom DIRECTION=right STRENGTH=0.5 ./scripts/prepare_custom_traj.sh

# 启用 DA3 深度估计
USE_DA3=1 ./scripts/prepare_custom_traj.sh
```

### 示例资产

`assets/indoor/coffee/` 目录包含咖啡店室内场景的完整预处理结果（360° 旋转轨迹 + DA3 深度）。

---

## prepare_custom_traj_360.sh

**用途**：从单张图片生成 **原地 360° 全景旋转** 轨迹（`rotate_spot_noise`），并可选通过 Vision API 自动生成场景描述与分块 caption。

### 基本用法

```bash
# 默认：assets/tanks/custom_traj_from_360/first_frame.png → assets/tanks/custom_traj_from_360
./scripts/prepare_custom_traj_360.sh

# 指定输入与输出
INPUT_IMAGE=assets/indoor/coffee/first_frame.png \
OUTPUT_DIR=assets/indoor/coffee_new_caption \
./scripts/prepare_custom_traj_360.sh
```

### 常用环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `INPUT_IMAGE` | `assets/tanks/custom_traj_from_360/first_frame.png` | 输入首帧图片 |
| `OUTPUT_DIR` | `assets/tanks/custom_traj_from_360` | 输出目录 |
| `NUM_FRAMES` | `481` | 推理帧数 |
| `TRAJECTORY` | `rotate_spot_noise` | 原地旋转（带噪声） |
| `DIRECTION` | `right` | 旋转方向 |
| `STRENGTH` | `360` | 总旋转角度（度） |
| `USE_DA3` | `1` | 默认启用 DA3 深度估计 |
| `AUTO_CAPTION` | `1` | 通过 Vision API 自动生成 `scene_caption.txt` |
| `CAPTION_PROVIDER` | `openai` | Vision 后端：`openai` / `gemini` / `auto` |
| `PER_CHUNK_CAPTION` | （空） | 设为 `1` 为每个 chunk 单独生成 caption（约 7 次 API 调用） |

### Vision API 配置（可选）

自动 caption 需要配置 API，**请勿提交含真实密钥的文件**：

```bash
cp scripts/caption_openai.env.example scripts/caption_openai.env
# 编辑 caption_openai.env，填入 OPENAI_API_KEY 等
```

脚本会自动 `source scripts/caption_openai.env`（若存在）。也可在 env 文件中设置 `CAPTION_PER_CHUNK=1` 启用分块 caption。

若不需要 API，请直接使用 `generate_custom_traj_data.py` 并传入 `--caption_txt`，或改用 `prepare_custom_traj.sh` 配合手动 caption 文件。

### 示例资产

`assets/indoor/coffee_new_caption/` 目录包含咖啡店场景的 360° 旋转预处理结果（含 per-chunk caption）。

---

## 后续：Custom Trajectory 推理

预处理完成后，在项目根目录运行：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHONPATH=. python -m lyra_2._src.inference.lyra2_custom_traj_inference \
  --input_image_path <OUTPUT_DIR>/first_frame.png \
  --trajectory_path <OUTPUT_DIR>/trajectory.npz \
  --captions_path <OUTPUT_DIR>/captions.json \
  --num_frames 481 \
  --experiment lyra2 \
  --checkpoint_dir checkpoints/model \
  --pose_scale 1.0 \
  --output_path outputs/custom_traj
```

- 若相机运动过弱或过强，调整 `--pose_scale`
- 可手动编辑 `captions.json` 以丰富各 chunk 的文本提示

## 相关脚本

| 脚本 | 说明 |
|------|------|
| `generate_custom_traj_data.py` | 核心 Python 实现，两个 Shell 脚本的底层入口 |
| `custom_traj_caption_utils.py` | Caption 生成与分块工具 |
| `regenerate_chunk_captions.py` | 基于已有图片和 scene caption 重新生成 `captions.json` |
| `video_to_custom_traj.sh` | 从视频提取首帧并走完整预处理流程 |
