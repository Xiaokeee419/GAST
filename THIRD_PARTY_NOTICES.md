# 第三方来源

## M-Attack / M-Attack-V2

本项目参考了 M-Attack 系列的开源实现。语义范围裁剪与逐语义动量代码整理自本项目的语义扩展。

M-Attack-V2 来源快照附带的许可原文见 [MIT 许可文件](third_party/M-Attack-V2-LICENSE.txt)。

## PRAF-Attack

五模型预处理、视觉层范围和全局分支沿用 `BiiiGerrr/PRAF-Attack` 的实现约定，来源版本为 `883f70a84de8a43efbc80cc999f560dab1e7f280`。该来源快照未附 LICENSE，相关代码的公开许可需确认。

## 依赖与权重

张量和图像操作使用 PyTorch / torchvision，模型接口使用 Transformers，精确匹配使用 SciPy。版本见 [requirements.txt](requirements.txt)。

模型权重使用各自的许可。InternVL3-1B-hf 包含 Qwen 组件，需同时遵守模型卡中的许可说明。

## 数据

源图像来自 NIPS2017，目标图像来自 MSCOCO。图像文件通过 [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack) 的公开资源包获取，见 [docs/data.md](docs/data.md)。本目录提供配对和语义标注，图像与模型权重需另行准备。
