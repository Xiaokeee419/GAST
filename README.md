# GAST: Granularity-Aware Semantic Transfer Learning for Targeted MLLM Attacks

GAST 通过对齐源图像与目标图像的语义特征，生成可迁移的定向对抗扰动。方法包括语义范围构建（SSC）、层级语义对齐（HWSA）和全 patch 对应匹配（CFPA），使用五个视觉替代模型联合优化。[方法细节](docs/algorithm.md)

## 环境

Python 3.10、PyTorch 2.4.1、torchvision 0.19.1、Transformers 4.52.4，以及支持 CUDA 的 GPU。

```bash
conda create -n gast python=3.10
conda activate gast
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 数据与模型

源图像来自 NIPS2017，目标图像来自 MSCOCO。`metadata/` 包含 1000 组图像配对及目标语义标注。First100 是其中前 100 组，共 441 个语义分支。

准备好源图像和目标图像后，运行：

```bash
python prepare_data.py --config configs/first100.yaml --subset first100 \
  --metadata-dir metadata \
  --source-dir /path/to/source --target-dir /path/to/target \
  --output-dir data/first100
```

源图像为 224×224 PNG，目标图像保留原始尺寸。脚本按配对清单检查并复制文件。数据来源和自定义标注格式见 [docs/data.md](docs/data.md)。

在 `configs/first100.yaml` 的 `models[].path` 中填写以下模型的本地路径：

| 模型 | Hugging Face ID |
| --- | --- |
| B16 | `openai/clip-vit-base-patch16` |
| B32 | `openai/clip-vit-base-patch32` |
| G14 | `laion/CLIP-ViT-G-14-laion2B-s12B-b42K` |
| DINOv2 | `facebook/dinov2-base` |
| InternVL | `OpenGVLab/InternVL3-1B-hf` |

模型 revision 已在配置中指定。相对路径以配置文件所在目录为基准；使用本地 Hugging Face 缓存时，可保留 `path: null` 并设置 `HF_HUB_CACHE`。

## 快速开始

```bash
python validate_setup.py --config configs/first100.yaml --data-root data/first100

python generate_adversarial_samples.py \
  --config configs/first100.yaml --data-root data/first100 \
  --output-dir outputs/first100 --pair-start 0 --pair-end 99 --device cuda:0

python check_outputs.py --output-dir outputs/first100 --pair-start 0 --pair-end 99
```

## 1. 生成对抗样本

默认迭代 300 步，步长为 1/255，扰动上限为 16/255。攻击视图为 224×224，InternVL 在适配器内使用 448×448 输入。

`--pair-start` 和 `--pair-end` 指定样本范围，两个端点均包含。单样本运行设置为 `0` 和 `0`。多 GPU 运行时，可将不相交的样本范围分配给不同设备。

完整 1000 对实验使用 `configs/full1000.yaml`。准备数据时将 `--subset` 设为 `full1000`，输出至 `data/full1000`，并在该配置中填写模型路径，然后运行：

```bash
python generate_adversarial_samples.py \
  --config configs/full1000.yaml --data-root data/full1000 \
  --output-dir outputs/full1000 --pair-start 0 --pair-end 999 --device cuda:0
```

对抗图像保存为 `outputs/<run>/pairs/<id>/adversarial.png`。同目录下的 `status.json` 和 `steps.jsonl` 记录完成状态与迭代信息。再次运行时会跳过已检查完成的样本；失败或未完成的目录需先归档，或另选输出目录。

## 2. 评估

导出生成图像的清单：

```bash
python check_outputs.py --output-dir outputs/first100 \
  --pair-start 0 --pair-end 99 \
  --manifest outputs/first100/completed_manifest.json
```

评估器按清单关联对抗图像和目标图像。文件格式见 [docs/evaluation.md](docs/evaluation.md)；victim API 评估脚本尚未包含在此目录中。

## 致谢

本项目的部分实现基于 [M-Attack](https://github.com/VILA-Lab/M-Attack) 和 [PRAF-Attack](https://github.com/BiiiGerrr/PRAF-Attack)。

数据准备使用了 [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack) 提供的公开资源。感谢以上项目的作者。具体来源与许可见 [第三方说明](THIRD_PARTY_NOTICES.md)。
