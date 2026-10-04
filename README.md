# GAST: Granularity-Aware Semantic Transfer Learning for Targeted MLLM Attacks

GAST generates transferable targeted adversarial perturbations by aligning semantic features between source and target images. It combines Semantic Scope Construction (SSC), Hierarchy-Wide Semantic Alignment (HWSA), and Correspondence-Aware Full-Patch Alignment (CFPA), jointly optimizing over five visual surrogate models. See the [method details](docs/algorithm.md).

## Environment

Python 3.10, PyTorch 2.4.1, torchvision 0.19.1, Transformers 4.52.4, and a CUDA-capable GPU.

```bash
conda create -n gast python=3.10
conda activate gast
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data and Models

Source images are from NIPS2017, and target images are from MSCOCO. The `metadata/` directory contains 1,000 image pairs and target semantic annotations. First100 consists of the first 100 pairs and includes 441 semantic branches.

Once the source and target images are available, run:

```bash
python prepare_data.py --config configs/first100.yaml --subset first100 \
  --metadata-dir metadata \
  --source-dir /path/to/source --target-dir /path/to/target \
  --output-dir data/first100
```

Source images are 224×224 PNG files; target images retain their original dimensions. The preparation script validates and copies files according to the pair manifest. See [docs/data.md](docs/data.md) for data sources and the custom annotation format.

Set `models[].path` in `configs/first100.yaml` to the local paths of the following models:

| Model | Hugging Face ID |
| --- | --- |
| B16 | `openai/clip-vit-base-patch16` |
| B32 | `openai/clip-vit-base-patch32` |
| G14 | `laion/CLIP-ViT-G-14-laion2B-s12B-b42K` |
| DINOv2 | `facebook/dinov2-base` |
| InternVL | `OpenGVLab/InternVL3-1B-hf` |

Model revisions are pinned in the configuration. Relative paths are resolved against the configuration file's directory. When using a local Hugging Face cache, you may leave `path: null` and set `HF_HUB_CACHE`.

## Quick Start

```bash
python validate_setup.py --config configs/first100.yaml --data-root data/first100

python generate_adversarial_samples.py \
  --config configs/first100.yaml --data-root data/first100 \
  --output-dir outputs/first100 --pair-start 0 --pair-end 99 --device cuda:0

python check_outputs.py --output-dir outputs/first100 --pair-start 0 --pair-end 99
```

## 1. Generate Adversarial Samples

The default attack runs for 300 steps, with a step size of 1/255 and a perturbation bound of 16/255. Attack views are 224×224; the InternVL adapter internally uses 448×448 inputs.

`--pair-start` and `--pair-end` specify the sample range, with both endpoints included. Set both to `0` for a single-sample run. For multi-GPU execution, assign non-overlapping sample ranges to different devices.

Use `configs/full1000.yaml` for the complete 1,000-pair experiment. During data preparation, set `--subset` to `full1000` and use `data/full1000` as the output directory. Configure local model paths in that configuration, then run:

```bash
python generate_adversarial_samples.py \
  --config configs/full1000.yaml --data-root data/full1000 \
  --output-dir outputs/full1000 --pair-start 0 --pair-end 999 --device cuda:0
```

Adversarial images are saved to `outputs/<run>/pairs/<id>/adversarial.png`. The accompanying `status.json` and `steps.jsonl` record completion status and iteration details. Reruns skip samples whose completion has been verified. Archive failed or incomplete directories before rerunning, or choose a new output directory.

## 2. Evaluation

Export a manifest of generated images:

```bash
python check_outputs.py --output-dir outputs/first100 \
  --pair-start 0 --pair-end 99 \
  --manifest outputs/first100/completed_manifest.json
```

Evaluators use this manifest to associate adversarial images with target images. See [docs/evaluation.md](docs/evaluation.md) for the file format. Victim API evaluation scripts are not yet included in this directory.

## Acknowledgments

Parts of this implementation build on [M-Attack](https://github.com/VILA-Lab/M-Attack) and [PRAF-Attack](https://github.com/BiiiGerrr/PRAF-Attack).

Data preparation uses public resources provided by [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack). We thank the authors of these projects. See the [third-party notices](THIRD_PARTY_NOTICES.md) for sources and licensing details.
