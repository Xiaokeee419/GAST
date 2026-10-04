# Data Format

The `metadata/` directory provides two sets of pair manifests and target semantic annotations:

| Subset | Pair manifest | Annotation file | Image pairs | Semantic branches |
| --- | --- | --- | ---: | ---: |
| First100 | `pairs_first100.json` | `semantic_scopes_first100.json` | 100 | 441 |
| Full1000 | `pairs_full1000.json` | `semantic_scopes_full1000.json` | 1000 | 3834 |

First100 contains samples 0–99 of Full1000. Each retained semantic instance corresponds to one branch.

## Images

Source images are from **NIPS2017**, and target images are from **MSCOCO**.

Image files were obtained from the public `MPCAttackdatasets.zip` resource archive provided by [MPCAttack](https://github.com/LiYuanBoJNU/MPCAttack). The resource revision used is `7b195a5bcbaeaf1e8534d101199810a2782caad3`, with resource ID `131R1aOnKS8RaDvq7pDbdGF-k--USBgi1`.

Source images are 224×224 PNG files; target images retain their original JPEG encoding. Pair manifests record filenames and SHA256 checksums. `prepare_data.py` validates and copies images using this information. If a checksum does not match, check the file version and encoding. Semantic-box coordinates refer to the original target-image dimensions.

The prepared data directory has the following structure:

```text
data/first100/
├── source/
├── target/
├── pairs.json
├── semantic_scopes.json
└── metadata.json
```

## Pairs

```json
{"index": 2, "pair_index": 112, "source": "2.png", "target": "2.jpg"}
```

`index` is the contiguous index in the current manifest, used for command-line ranges and output directories. `pair_index` is the original pair index used for sampling random streams; the two may differ. Images are always read by their `source` and `target` filenames.

Custom data must provide at least `index`, `source`, and `target`. If `pair_index` is omitted, `index` is used. Source and target images must correspond one-to-one.

## Semantic Annotations

Annotations are keyed by target filename. An example record is:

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

`image_size` is `[width, height]`, and `box` uses pixel coordinates `[x1, y1, x2, y2]`. For each `semantic_unit_id`, `candidate_instance` indices are contiguous and start at zero. Instances with different identities remain separate branches even when they share the same coordinates.

`crop_policy` supports `tight_jitter`, `preserve_group`, `preserve_participants`, and `global_mild`, as defined in [algorithm.md](algorithm.md). The runtime reads precomputed annotations; new target images require annotations in the same format.
