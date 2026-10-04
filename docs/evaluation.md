# Evaluation Inputs

First validate the generated outputs and export a manifest:

```bash
python check_outputs.py --output-dir outputs/first100 \
  --pair-start 0 --pair-end 99 \
  --manifest outputs/first100/completed_manifest.json
```

Each record contains the sample index and paths to the source, target, and adversarial images:

```json
[
  {"pair_id": 0, "source": "0.png", "target": "0.jpg", "image": "pairs/0000/adversarial.png"}
]
```

`image` is relative to the output root. Associate target captions, keywords, or labels using `pair_id` and the target filename. The original pair index is stored as `pair_index` in `input_pairs.json`.

Evaluation typically has two stages: generate image descriptions with the victim model, then compute metrics using a specified keyword-matching or judge protocol. This directory provides adversarial samples and their manifests; standalone victim API evaluation scripts are not yet included.
