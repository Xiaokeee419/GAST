# Third-Party Sources

## M-Attack / M-Attack-V2

This project references the open-source implementations in the M-Attack family. Semantic scope cropping and per-semantic momentum code were adapted from this project's semantic extension.

The original license supplied with the M-Attack-V2 source snapshot is preserved in the [MIT license file](third_party/M-Attack-V2-LICENSE.txt).

## PRAF-Attack

Our surrogate ensemble, intermediate layer range and global branch use the same settings as PRAF-Attack (BiiiGerrr/PRAF-Attack).

## Dependencies and Weights

Tensor and image operations use PyTorch / torchvision, model interfaces use Transformers, and exact matching uses SciPy. See [requirements.txt](requirements.txt) for pinned versions.

Model weights are subject to their respective licenses. InternVL3-1B-hf includes Qwen components; the licensing terms described in its model card also apply.

## Data

Source images are from NIPS2017, and target images are from MSCOCO. Image files were obtained through the public resource archive from [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack); see [docs/data.md](docs/data.md). This directory provides pair manifests and semantic annotations. Images and model weights must be prepared separately.
