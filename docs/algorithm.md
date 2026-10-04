# 方法与实现

## 1. SSC — Semantic Scope Construction

输入为 source 图像、target 图像以及预计算的 target semantic metadata。一个 `kept_for_union=true` 的 picked region 对应一个 semantic branch；同一 semantic unit 的多个实例保留为不同分支，身份为 `semantic_unit_id::instance=N`。不同身份即使几何范围相同也不合并。metadata 中的分数不作为 loss 或梯度权重。

Semantic scope 是 stochastic target view 的空间引导。它可以表示 entity、多实例实体、action/relation participants、attribute owner、scene/context。坐标先按原 target 宽高归一化，再映射到攻击视图网格。

Target 使用直接 RGB resize 到 224×224 的图像。每个分支独立通过 torchvision `RandomResizedCrop.get_params` 采样基础裁剪尺寸，面积 `[0.5,0.9]`，宽高比 `[0.75,4/3]`。`tight_jitter` 保留基础尺寸并围绕 scope 中心抖动，幅度为 scope 宽/高的 0.1；`preserve_group` 和 `preserve_participants` 在必要时扩大裁剪范围并约束位置以覆盖 scope；`global_mild` 在该步骤取完整图像。保留原有边界处理以及异常时对同一个 scope 的中心裁剪回退。随后 bicubic resize 回 224。

Target mild augmentation 每个 pair/step 采样一次，并由全部分支和模型共享：面积 `[0.95,1.0]` 的小裁剪、宽高比 `[0.75,4/3]`、概率 0.5 的水平翻转、`[-10°,10°]` 旋转。小裁剪与旋转使用 bilinear，保持原有填充行为。

每个分支独立采样 source RRC，面积 `[0.5,1.0]`，宽高比 `[0.75,4/3]`，bilinear resize 到 224。同一分支的同一 view 供五个模型和全部纳入层使用。逐语义采样种子为 20260508，沿用实例身份混合及 target/source 不同随机流。

## 2. HWSA — Hierarchy-Wide Semantic Alignment

五个 surrogate 为 B16、B32、G14、DINO、InternVL。设模型实际视觉 block 数为 N，纳入层集合按零基索引计算为：

```python
range(int(N * 0.25), N - 1)
```

这里的 hierarchy-wide 指所选范围内的全部层，不表示包括最早四分之一层和最后一层。实际 block 数与纳入层如下：

| 模型 | 视觉 blocks | 纳入层索引 | 纳入数 |
|---|---:|---|---:|
| B16 | 12 | 3–10 | 8 |
| B32 | 12 | 3–10 | 8 |
| G14 | 40 | 10–38 | 29 |
| DINO | 12 | 3–10 | 8 |
| InternVL | 24 | 6–22 | 17 |

每层第一个 token 用于 CLS alignment，余下所有 token 用于 CFPA。Target 特征在 no-grad 下提取并 detach/clone；source 特征保留到原始扰动的计算图。

\[
L_{s,m,l}=0.5\bigl(1-\cos(a_{CLS},b_{CLS})\bigr)+1.5L_{CFPA},\qquad
L_s=\frac15\sum_m\frac1{|\mathcal L_m|}\sum_{l\in\mathcal L_m}L_{s,m,l}.
\]

feature 总系数为 1.0。每个模型内等权平均层，五个模型再等权；实际执行按模型外循环、语义内循环，将每次 `L_model/5` 对原扰动的梯度转换为 FP32 后累加到相应分支。

## 3. CFPA — Correspondence-Aware Full-Patch Alignment

对形状相同的 source/target patch 特征构造余弦矩阵：

\[
C=\operatorname{normalize}(A)\operatorname{normalize}(B)^\top.
\]

这里使用 `F.normalize(..., dim=-1)` 的默认 epsilon。匹配在 `-C.detach().float()` 的 CPU 数组上调用 SciPy `linear_sum_assignment`；将返回结果按 target 列稳定排序。每个 patch 恰好参与一个匹配。

\[
L_{CFPA}=1-\frac1P\sum_{j=1}^{P}C_{\pi(j),j}.
\]

计算 loss 时从原 dtype、保留计算图的 C 上 gather 全部匹配 pair，不对 assignment 求导。每个 step/semantic/model/layer 独立求解，不复用 assignment。

## 4. Semantic Gradient Optimization

设 `g_s` 是五模型平均 loss 对扰动的梯度。按每个语义的全部 C/H/W 元素进行归一化：

\[
\widehat g_s=\frac{g_s}{\operatorname{mean}_{C,H,W}|g_s|+10^{-12}},\qquad
p_s^t=0.9p_s^{t-1}+\widehat g_s^t,\qquad
g_{semantic}=\frac1K\sum_s p_s^t.
\]

初始 momentum 为零；实现的第一次状态直接取归一化梯度。所有分支独立存储状态，按 K 等权平均，不对平均后的状态再次归一化。

**Final global branch** 每步单独计算一次。Target 使用 PIL bicubic 短边 resize 到 224、center crop 224 后转 RGB 的全局输入。Source 使用独立 global RRC（面积 `[0.5,0.9]`，宽高比 `[0.75,4/3]`），所有模型共享这个 view。模型输出按模型输出维度归一化；全局 loss 为负相似度。二维输出先逐特征求和；InternVL 的三维输出按 token 维求和、再按最后一维取均值。五模型 loss 等权，其对 global crop 的梯度累加后再传回原始扰动。Final 梯度不进入语义归一化或 momentum：

\[
g_{total}=g_{Final}+g_{semantic}.
\]

日志中的 loss 值用于检查；由于逐语义归一化和 momentum，最终更新不等于简单对一个合计标量 loss 做一次 backward。

## 5. Perturbation Update

在 0–255 像素标度维护扰动，零初始化，迭代 300 步：

\[
\delta_{t+1}=\operatorname{clip}_{[-16,16]}\left(\delta_t-\operatorname{sign}(g_{total})\right).
\]

即 alpha=1/255、epsilon=16/255，执行 L∞ 投影。迭代层不额外把 `source+delta` 投影到合法像素区间；各 surrogate 预处理仍先做各自的 resize，再 clamp 到 `[0,255]`、除以 255 并 normalize。保存图像时 clamp 到 `[0,1]`，使用 torchvision PNG 保存规则，并重新读取 PNG 验证实际像素 L∞。

攻击视图在 t=0…299 全程为 224×224。InternVL 适配器内部保留单个 448×448 tile；其内部尺寸与攻击视图尺寸分别记录。


## 随机种子与配置

`seed: 2023` 控制环境和全局裁剪，`semantic_seed: 20260508` 控制逐语义裁剪。随机流由配对、迭代步和语义身份共同确定；不同分片的执行顺序不会改变采样。默认 CUDA/BF16 后端可能产生浮点舍入差异。

`configs/` 指定数据目录、模型路径和运行参数。`src/gast_attack/_defaults.yaml` 保存算法参数和五模型配置，加载器据此检查用户配置。语义采样内部步号从 1 开始，主引擎与日志步号从 0 开始。
