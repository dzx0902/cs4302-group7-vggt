# 实验使用指南

以下命令在 Linux Bash 中运行。默认使用课程服务器上的项目目录，其他机器可调整 `RUN_ROOT`、`COURSE_REPO` 和 `VGGT_SRC`。

## 1. 选择平台与目录

| 平台 | 登录别名 | 实验目录 | 软件环境 |
| --- | --- | --- | --- |
| NVIDIA A100-SXM4 40 GB | `newa100` | `/mnt/afs/cs4302-group7-vggt-a100` | Python 3.10.12，PyTorch 2.7.1+cu126，CUDA runtime 12.6 |
| 昇腾 910B2C 64 GB | `huawei-stu2` | `/mnt/afs/cs4302-group7-vggt-npu` | Python 3.10.12，CANN 9.1.0，PyTorch 2.7.1+cpu，torch-npu 2.7.1.post8 |

在对应平台选一组设置。示例使用物理卡 3 和 0，复跑前用 `nvidia-smi` 或 `npu-smi info` 选择课程允许的空闲卡。

```bash
# A100
export RUN_ROOT=/mnt/afs/cs4302-group7-vggt-a100
export DEVICE=cuda:0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
```

```bash
# 昇腾
export RUN_ROOT=/mnt/afs/cs4302-group7-vggt-npu
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export DEVICE=npu:0 ASCEND_RT_VISIBLE_DEVICES=0
```

```bash
export COURSE_REPO="$HOME/cs4302-group7-vggt"
export VGGT_SRC="$HOME/vggt-code"
export VGGT_WEIGHTS="$RUN_ROOT/weights/model.safetensors"
export UV_CACHE_DIR="$RUN_ROOT/cache/uv" HF_HOME="$RUN_ROOT/cache/hf" TMPDIR="$RUN_ROOT/tmp"
export OMP_NUM_THREADS=2
mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR" "$RUN_ROOT/weights"
export OUT="$RUN_ROOT/runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
```

课程服务器已同步课程仓库到 `$COURSE_REPO`。其他机器可以用有权限的 GitHub 账号运行 `git clone https://github.com/dzx0902/cs4302-group7-vggt.git "$COURSE_REPO"`。

## 2. 准备源码、环境和权重

首次准备上游源码时执行下列命令。已有源码可用最后一行核对提交。实验脚本从课程仓库调用，运行目录设为上游根目录，以便读取 `examples/`。

```bash
git clone https://github.com/facebookresearch/vggt.git "$VGGT_SRC"
git -C "$VGGT_SRC" checkout --detach a288dd0f14786c93483e45524328726ab7b1b4ce
git -C "$VGGT_SRC" rev-parse HEAD
```

已有项目虚拟环境时直接运行 `source "$RUN_ROOT/.venv/bin/activate"`。首次安装可使用已安装的 `uv`，按平台选对应的安装行。

```bash
uv venv --python /usr/bin/python3 "$RUN_ROOT/.venv"
source "$RUN_ROOT/.venv/bin/activate"
# A100
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1+cu126 torchvision==0.22.1+cu126
# 昇腾（已加载 CANN）
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
uv pip install torch-npu==2.7.1.post8
# 两端
uv pip install -e "$VGGT_SRC"
uv pip check
```

权重为 `facebook/VGGT-1B` 的 `model.safetensors`，revision 为 `860abec7937da0a4c03c41d3c269c366e82abdf9`，大小为 5026367224 字节。将已下载的权重放在 `$VGGT_WEIGHTS`，或从[固定版本](https://huggingface.co/facebook/VGGT-1B/resolve/860abec7937da0a4c03c41d3c269c366e82abdf9/model.safetensors)下载后上传。执行下面的校验后再跑模型。

```bash
printf '%s  %s\n' f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e "$VGGT_WEIGHTS" | sha256sum -c -
cd "$VGGT_SRC"
```

2026-12-07 同步时，A100 旧共享目录已缺失，现已重建目录并恢复实验归档。A100 复跑前需重新准备虚拟环境和权重。两端现有上游源码均核对过提交。

## 3. 推理和结果对比

以下命令在两端各执行一次。推理使用相同的 FP32 设置，在 A100 关闭 TF32，在昇腾关闭 HF32。

```bash
python "$COURSE_REPO/scripts/run_vggt_examples.py" --device "$DEVICE" \
  --out-dir "$OUT/geometry-fp32" kitchen_smoke kitchen llff_fern llff_flower

ARCHIVE="$RUN_ROOT/archive/group7-vggt"
python -m zipfile -e "$ARCHIVE/video-inputs.zip" "$OUT/video-inputs"
python "$COURSE_REPO/scripts/run_vggt_supplement.py" --device "$DEVICE" \
  --weights "$VGGT_WEIGHTS" --video-root "$OUT/video-inputs" --output "$OUT/supplement-fp32"
```

补充实验包含 6 个官方图片场景、3 组双图和 8 段官方视频抽帧。可以用 `prepare_video_examples.py --output "$OUT/video-inputs.zip"` 重建抽帧包。合成场景采用独立目录解压，保留各自的 `manifest.json`。

```bash
python -m zipfile -e "$ARCHIVE/synthetic-motion-input.zip" "$OUT/synthetic-input"
python "$COURSE_REPO/scripts/run_vggt_supplement.py" --device "$DEVICE" \
  --weights "$VGGT_WEIGHTS" --video-root "$OUT/synthetic-input" --group video --output "$OUT/supplement-fp32"
```

把两端补充预测放到同一台机器可访问的目录，替换命令中的两处路径。比较脚本核对 17 个官方用例的帧顺序和输入哈希，使用 A100 预测作为参照，并在双方都预测可见的点上统计轨迹距离。合成运动用例单独保留预测。

```bash
python "$COURSE_REPO/scripts/compare_supplement.py" \
  --reference /path/to/a100/supplement-fp32 --candidate /path/to/npu/supplement-fp32 \
  --output "$OUT/supplement-summary.json"
```

## 4. 性能基线与优化

两端运行基线和模块诊断。前向计时排除加载权重和预处理，用设备同步记录实际执行时间。

```bash
python "$COURSE_REPO/scripts/benchmark_vggt.py" --device "$DEVICE" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/performance/baseline.json"
python "$COURSE_REPO/scripts/benchmark_vggt.py" --device "$DEVICE" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/performance/multiview.json" --kitchen-views 8 9 12 16 20 25 \
  --warmup 3 --repetitions 8 --profile-repetitions 2
python "$COURSE_REPO/scripts/profile_vggt_dpt.py" --device "$DEVICE" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/performance/dpt.json"
```

A100 的匹配基线使用与昇腾单项优化相同的七组输入。

```bash
python "$COURSE_REPO/scripts/benchmark_a100_matched.py" --device cuda:0 --weights "$VGGT_WEIGHTS" \
  --output "$OUT/a100-optimization-baseline.json" --warmup 3 --repetitions 8 --profile-repetitions 1
```

昇腾顺序运行以下三条命令。示例使用物理卡 0、1、2、3。

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  "$COURSE_REPO/scripts/benchmark_npu_optimizations.py" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/npu-optimizations-fp32.json"
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  "$COURSE_REPO/scripts/benchmark_npu_combinations.py" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/combination-2npu.json"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  "$COURSE_REPO/scripts/benchmark_npu_combinations.py" --weights "$VGGT_WEIGHTS" \
  --output "$OUT/combination-4npu.json"
```

双卡组合分别启用位置复用加双头、位置复用加帧块。四卡组合按帧块奇偶和预测头划分，分别测试双头加帧块、三项全开。3 和 8 视角只有一块，四卡配置中两卡执行 DPT。

将上述四个 JSON 放到同一目录，使用能导入 NumPy 和 Matplotlib 的 Python。两份汇总会校验输入一致性，再生成结果表和性能曲线。

```bash
python "$COURSE_REPO/scripts/summarize_optimizations.py" --directory "$OUT"
python "$COURSE_REPO/scripts/summarize_combinations.py" --directory "$OUT"
```

## 实验归档

两端均在 `$RUN_ROOT/archive/group7-vggt` 保存下列文件，文件名与内容一致。课程仓库的 `results/` 保存可直接查看的精简结果。

| 文件 | 用途 |
| --- | --- |
| `geometry-raw.zip` | A100 和昇腾的三场景几何及单图原始 NPZ |
| `video-inputs.zip` | 双端共用的官方视频抽帧 |
| `synthetic-motion-input.zip` | 五帧合成运动输入 |
| `kitchen-source-rgb.npy` | 实验留存的 RGB 数组 |
| `previous-reproduction-package.zip` | 此前整理的复现快照 |

```bash
(cd "$RUN_ROOT/archive/group7-vggt" && sha256sum -c "$COURSE_REPO/docs/archive.sha256")
```
