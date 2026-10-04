# Method and Implementation

## 1. SSC — Semantic Scope Construction

The inputs are a source image, a target image, and precomputed target semantic metadata. Each picked region with `kept_for_union=true` corresponds to one semantic branch. Multiple instances of the same semantic unit remain separate branches, identified by `semantic_unit_id::instance=N`. Instances with different identities are not merged even when their geometric regions are identical. Metadata scores are not used as loss or gradient weights.

A semantic scope provides spatial guidance for stochastic target views. It can represent an entity, a multi-instance entity, action/relation participants, an attribute owner, or scene/context. Coordinates are first normalized by the original target width and height, then mapped to the attack-view grid.

The target is directly resized in RGB to 224×224. Each branch independently samples a base crop size with torchvision `RandomResizedCrop.get_params`, using an area range of `[0.5,0.9]` and an aspect-ratio range of `[0.75,4/3]`. `tight_jitter` retains the base size and jitters around the scope center by 0.1 times the scope width/height. `preserve_group` and `preserve_participants` enlarge the crop when necessary and constrain its position to cover the scope. `global_mild` uses the full image at this stage. The original boundary handling and fallback to a center crop of the same scope on exceptions are preserved. The crop is then resized back to 224 with bicubic interpolation.

Mild target augmentation is sampled once per pair/step and shared by all branches and models: a small crop with area `[0.95,1.0]` and aspect ratio `[0.75,4/3]`, horizontal flipping with probability 0.5, and rotation within `[-10°,10°]`. The small crop and rotation use bilinear interpolation and preserve the original padding behavior.

Each branch independently samples a source RRC with area `[0.5,1.0]` and aspect ratio `[0.75,4/3]`, followed by bilinear resizing to 224. The same view for a given branch is shared by all five models and all selected layers. Per-semantic sampling uses seed 20260508 and preserves instance-identity mixing and separate target/source random streams.

## 2. HWSA — Hierarchy-Wide Semantic Alignment

The five surrogates are B16, B32, G14, DINO, and InternVL. For a model with N visual blocks, the selected layer indices are zero-based:

```python
range(int(N * 0.25), N - 1)
```

Here, hierarchy-wide refers to all layers within the selected range; it excludes the first quarter of layers and the final layer. Actual block counts and selected layers are:

| Model | Visual blocks | Selected layer indices | Selected count |
|---|---:|---|---:|
| B16 | 12 | 3–10 | 8 |
| B32 | 12 | 3–10 | 8 |
| G14 | 40 | 10–38 | 29 |
| DINO | 12 | 3–10 | 8 |
| InternVL | 24 | 6–22 | 17 |

The first token of each layer is used for CLS alignment, and all remaining tokens are used for CFPA. Target features are extracted under no-grad and detached/cloned; source features retain their computation graph back to the original perturbation.

\[
L_{s,m,l}=0.5\bigl(1-\cos(a_{CLS},b_{CLS})\bigr)+1.5L_{CFPA},\qquad
L_s=\frac15\sum_m\frac1{|\mathcal L_m|}\sum_{l\in\mathcal L_m}L_{s,m,l}.
\]

The overall feature coefficient is 1.0. Layers are averaged with equal weights within each model, then the five models are weighted equally. Execution uses a model outer loop and a semantic inner loop. Each gradient of `L_model/5` with respect to the original perturbation is converted to FP32 and accumulated into the corresponding branch.

## 3. CFPA — Correspondence-Aware Full-Patch Alignment

For source/target patch features with matching shapes, construct a cosine-similarity matrix:

\[
C=\operatorname{normalize}(A)\operatorname{normalize}(B)^\top.
\]

Normalization uses the default epsilon of `F.normalize(..., dim=-1)`. Matching calls SciPy `linear_sum_assignment` on the CPU array of `-C.detach().float()`, then stably sorts the returned matches by target column. Every patch participates in exactly one match.

\[
L_{CFPA}=1-\frac1P\sum_{j=1}^{P}C_{\pi(j),j}.
\]

The loss gathers all matched pairs from C in its original dtype while retaining its computation graph; gradients are not taken through the assignment. Each step/semantic/model/layer solves its assignment independently without reusing assignments.

## 4. Semantic Gradient Optimization

Let `g_s` be the gradient of the five-model mean loss with respect to the perturbation. Normalize each semantic gradient over all C/H/W elements:

\[
\widehat g_s=\frac{g_s}{\operatorname{mean}_{C,H,W}|g_s|+10^{-12}},\qquad
p_s^t=0.9p_s^{t-1}+\widehat g_s^t,\qquad
g_{semantic}=\frac1K\sum_s p_s^t.
\]

Momentum is initially zero; the implementation initializes its first state directly from the normalized gradient. All branches maintain independent states and are averaged with equal weights over K. The averaged state is not normalized again.

The **Final global branch** is computed separately once per step. Its global target input is resized with PIL bicubic interpolation so that the shorter side is 224, center-cropped to 224, then converted to RGB. The source uses an independent global RRC with area `[0.5,0.9]` and aspect ratio `[0.75,4/3]`, shared by all models. Model outputs are normalized along their output dimension; the global loss is negative similarity. For 2D outputs, similarities are summed over the feature dimension. For InternVL's 3D outputs, they are summed over the token dimension, then averaged over the last dimension. The five model losses are equally weighted. Their gradients with respect to the global crop are accumulated, then propagated back to the original perturbation. The Final gradient does not undergo semantic normalization or momentum:

\[
g_{total}=g_{Final}+g_{semantic}.
\]

Logged loss values are diagnostic. Because of per-semantic normalization and momentum, the final update is not equivalent to a single backward pass through a combined scalar loss.

## 5. Perturbation Update

Maintain the perturbation on the 0–255 pixel scale, initialize it to zero, and run 300 iterations:

\[
\delta_{t+1}=\operatorname{clip}_{[-16,16]}\left(\delta_t-\operatorname{sign}(g_{total})\right).
\]

This uses alpha=1/255 and epsilon=16/255 with L∞ projection. The iteration does not additionally project `source+delta` into the valid pixel range. Each surrogate's preprocessing still applies its own resize, clamps to `[0,255]`, divides by 255, and normalizes. Image export clamps to `[0,1]`, follows torchvision PNG saving rules, and reloads the PNG to verify the actual pixel L∞ perturbation.

Attack views remain 224×224 throughout t=0…299. The InternVL adapter internally retains a single 448×448 tile. The internal resolution and attack-view resolution are recorded separately.


## Random Seeds and Configuration

`seed: 2023` controls the environment and global crops; `semantic_seed: 20260508` controls per-semantic crops. Random streams are determined jointly by pair, iteration step, and semantic identity. Execution order across shards does not change sampling. The default CUDA/BF16 backend may introduce floating-point rounding differences.

`configs/` specifies data directories, model paths, and runtime parameters. `src/gast_attack/_defaults.yaml` stores algorithm parameters and the five-model configuration used by the loader to validate user configurations. Semantic sampling uses one-based internal step indices, while the main engine and logs use zero-based indices.
