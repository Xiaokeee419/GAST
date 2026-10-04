# 数据格式

`metadata/` 提供两组配对和目标语义标注：

| 范围 | 配对文件 | 标注文件 | 图像对 | 语义分支 |
| --- | --- | --- | ---: | ---: |
| First100 | `pairs_first100.json` | `semantic_scopes_first100.json` | 100 | 441 |
| Full1000 | `pairs_full1000.json` | `semantic_scopes_full1000.json` | 1000 | 3834 |

First100 是 Full1000 中样本 0–99 的子集。每个保留的语义实例对应一个分支。

## 图像

源图像来自 **NIPS2017**，目标图像来自 **MSCOCO**。

图像文件通过 [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack) 公开的 `MPCAttackdatasets.zip` 资源包获取。所用资源版本为 `7b195a5bcbaeaf1e8534d101199810a2782caad3`，资源 ID 为 `131R1aOnKS8RaDvq7pDbdGF-k--USBgi1`。

源图像是 224×224 PNG，目标图像保留原始 JPEG。配对文件记录了文件名和 SHA256；`prepare_data.py` 按这些信息检查并复制图像。如果摘要不匹配，请检查文件版本和编码。语义框的坐标以原始目标图像尺寸为准。

准备后的数据目录：

```text
data/first100/
├── source/
├── target/
├── pairs.json
├── semantic_scopes.json
└── metadata.json
```

## 配对

```json
{"index": 2, "pair_index": 112, "source": "2.png", "target": "2.jpg"}
```

`index` 是当前清单中的连续编号，用于命令行范围和输出目录。`pair_index` 是采样随机流使用的原配对编号，两者可能不同。图像始终按 `source`、`target` 文件名读取。

自定义数据至少需要 `index`、`source`、`target`；省略 `pair_index` 时使用 `index`。源图像和目标图像应一一对应。

## 语义标注

标注以目标文件名为键。下面是一条格式示例：

```json
{
  "0.jpg": {
    "image_size": [640, 480],
    "semantic_valid": true,
    "num_kept_boxes": 1,
    "picked": [{
      "semantic_unit_id": "object_0",
      "candidate_instance": 0,
      "kept_for_union": true,
      "box": [80, 60, 400, 360],
      "label": "object",
      "semantic_type": "entity",
      "crop_policy": "tight_jitter"
    }]
  }
}
```

`image_size` 为 `[width, height]`，`box` 为像素坐标 `[x1, y1, x2, y2]`。同一 `semantic_unit_id` 下的 `candidate_instance` 从零连续编号。不同身份的实例即使共享相同坐标，也分别构成分支。

`crop_policy` 支持 `tight_jitter`、`preserve_group`、`preserve_participants` 和 `global_mild`，定义见 [algorithm.md](algorithm.md)。运行时读取预计算标注；新目标图像需要提供相同格式的标注。
