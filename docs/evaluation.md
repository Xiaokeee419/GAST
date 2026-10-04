# 评估输入

先检查生成结果并导出清单：

```bash
python check_outputs.py --output-dir outputs/first100 \
  --pair-start 0 --pair-end 99 \
  --manifest outputs/first100/completed_manifest.json
```

每条记录包含样本编号、源图像、目标图像和对抗图像路径：

```json
[
  {"pair_id": 0, "source": "0.png", "target": "0.jpg", "image": "pairs/0000/adversarial.png"}
]
```

`image` 相对于输出根目录。按 `pair_id` 和目标文件名关联目标 caption、关键词或标签；原配对编号保存在 `input_pairs.json` 的 `pair_index` 中。

评估过程通常分为两步：用 victim 模型生成图像描述，再按指定的关键词匹配或 judge 协议计算指标。此目录提供对抗样本及其清单，尚未提供可独立运行的 victim API 评估脚本。
