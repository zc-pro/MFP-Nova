# DualPathMFP（`armE` 定稿版）从代码到整体架构技术说明

> 本文档对应当前正式定稿的多功能治疗肽多标签识别模型 **`DualPathMFP`（纯净 `armE` 配置 + `StructEJ` 结构化集合解码器）**，基于代码实现（最新提交 `5109527`）严格梳理其数据契约、张量流、核心模块、损失函数、梯度隔离机制、训练选模与解码推理，并给出后续是否升级架构的客观判据。

---

## 1. 整体定位与参数规模

- **核心设计哲学**：针对治疗肽兼有“**局部短基序/手性端基药效团**（如降压、阿片、归巢肽）”与“**全局两亲/电荷/3D 构象排布**（如抗菌、抗癌溶膜、穿膜肽）”的双重作用机理，将原本在同一主干中互相抢占梯度的表征拆分为**三条物理 `.detach()` 梯度隔离的并行支路**（`Path A` + `Path B` + `Path C`），再辅以**立体化学门控（`StereoCapGate`）**与**谱系互斥约束下的结构化期望 Jaccard 组合解码（`StructEJ`）**。
- **冻结 PLM 依赖（推理零 T5 依赖）**：仅使用两个冻结预训练编码器的离线特征缓存——`facebook/esm2_t33_650M_UR50D`（$D_{\text{esm}}=1280$）与短肽继续预训练编码器 `jiahuizhang/esm-150m-peptide-fine-tune`（$D_{\text{pep}}=640$），`max_length=80`。
- **实测可训练参数量（不含冻结 PLM，基于 `data/therapeutic_2025_v2` 实例化核验）**：

| 模块归属 | `fine39`（39 类，词表 663） | `major15`（15 类） | 核心职责 |
|---|---:|---:|---|
| **Path A**（`TheraSet`, compact） | 9,340,108 | 9,315,060 | 局部多尺度卷积 + 残基级双 ESM 交叉取证 |
| **Path B**（`GlobalBottleneckPath`, `b_decoder_depth=0`） | 13,056,295 | 13,044,239 | 全局异构理化/几何/序列瓶颈 + 24-slot 潜变量 |
| **Path C**（`PureAA34Path`, compact + chirality） | 2,845,543 | 2,833,231 | 零 PLM 零 3D 纯 AA34 序列 + 手性/真实端基锚点 |
| **StereoCapGate**（`stereo_gate_a` 8D+256D ctx + `stereo_gate_b` 6D） | 15,694 | 13,342 | D-AA 手性与实验真实端基/环化残差门控 |
| **总可训练参数** | **25,257,640** | **25,205,872** | V100 FP32 `batch=64` 显存峰值 ~`6.7 GiB` |

> 注：作为可选项保留但未纳入当前纯 `armE` 默认定稿的三项扩展（`--dual-queries --topo-bias --intrinsic-biophysics`）合计仅增加 **36,046** 参数（Path B 增至 `13,092,341`，总计 `25,293,686`）。

---

## 2. 定稿启动配置与 CLI 参数契约

对应 `configs/dualpath_mfp.yaml` + `armE` 定稿 CLI 参数：

- **模型配置**：`--model dualpath_mfp --config configs/dualpath_mfp.yaml`
  - `--b-decoder-depth 0`（关闭 Path B `SetDecoderBlock`，保留纯 24-slot 潜变量与 9-token 理化直接交叉读取）
  - `--clean-span-mask`（使用可学习 `[MASK]` token 替换被遮蔽残基，消除旧版 `1/0.85` 乘性缩放导致的 Train/Eval 范数漂移）
  - `--use-aa34-path`（开启 Path C，融合权重 `fusion_weights = (0.4, 0.4, 0.2)`）
  - `--stereo-gate`（开启路径 A/B 独立的零初始化 `StereoCapGate`）
  - `--compact-branches`（裁剪 Path A 闲置多原型槽位与 Path C 冗余化学嵌入，显存降 ~36%）
  - `--real-stereo-caps --stereo-caps-scope ac --keep-chem-placeholders`（分离真实实验修饰与 HELM `[ac]/[am]` 占位符，将真实 8D 修饰与 256D 序列上下文门控仅作用于 `Path A + Path C`，保持 `Path B` 原生 6D 门控；同时在 `global_chem` 中保留 `[ac]/[am]` token）
- **训练协议**：`--epochs 65 --lr-decay-epochs 65 --patience 20 --metric-suite jaccard --precision fp32 --batch-size 64`
  - 优化器 `AdamW(lr=2e-4, weight_decay=0.01)`；5 轮线性 warmup + 65 轮余弦衰减至 `0.05 × lr = 1e-5`；
  - `ema_decay=0.999`、`ema_start_epoch=6`；`rdrop=0.1`（`rdrop_start_epoch=6, rdrop_ramp_epochs=5`，`full_branch_rdrop=True`）；梯度范数分分支裁剪 `gradient_clip=5.0`。

---

## 3. 代码级输入张量与共享预处理（`DualPathMFP._prepare_shared`）

源码位置：[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L924-L958)、[multimodal.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/multimodal.py#L292-L430)

1. **序列与手性/化学输入**：
   - `aa [B, L]`（`0=pad`, `1..20` 按 `ACDEFGHIKLMNPQRSTVWY` 编码）、`mask [B, L]`（有效残基布尔掩码）。
   - `d [B, L]`：手性标记，严格屏蔽非手性甘氨酸 `G (aa == 6)`（`d_mask & (canonical_tokens != 6)`）。
   - `chemical [B, T]`、`residue_chem [B, L]`：HELM token 与记录级修饰词表 ID；因开启 `--keep-chem-placeholders`（`drop_chem_placeholders=False`），`[ac]/[am]` 保留在 `chemical` 中。
   - `terminal_caps [B, 2]`（`[ac]/[am]` 或显式乙酰化/酰胺化）与 `real_mod_flags [B, 4]`（仅统计实验记录的 `[real_n_ac, real_c_am, has_cyclic, has_other_ptm]`，忽略 HELM 占位符）。
2. **双冻结 PLM 归一化与拼接**：
   - `esm [B, L, 1280]` 与 `esm_peptide [B, L, 640]` 分别经无参数 `F.layer_norm` 后按有效 `mask` 清零拼接为 `_shared_dual_esm [B, L, 1920]`。
3. **局部端基与长度几何位置特征**：
   - `_shared_terminal_features [B, L, 7]`（由 `dual_terminal_features(..., use_real_caps=True)` 生成）：每残基 `[rel_n, rel_c, near_n, near_c, log_len, real_n_cap_at_0, real_c_cap_at_end]`。
4. **物理理化与 3D 结构模态（缺失可安全退化）**：
   - `phys [B, 515]`、`phys_mask [B, 515]`（Train-only 中位数填充 + 标准化，缺失位置零）。
   - `coords [B, L, 3]`（共享一次计算 `_shared_distances [B, L, L]`）、`geometry [B, L, 16]`（3 个二面角 sin/cos、有效 mask、验证置信度、`log1p(ASA)`、`RSA`、known/mask 标记、手性三重积）、`dssp [B, L]`（0–8，未知 9）、`edge_type [B, L, L]`、`struct_global [B, 25]` 及对应 `mask`。
   - 训练期由 `training_views(batch, modality_dropout=0.1, mask_ratio=0.0)` 对 `struct_mask` 与 `phys_mask` 施加独立 `10%` 模态丢弃（序列与标签始终保留）。

---

## 4. 三路解耦网络前向细节

### 4.1 Path A：`TheraSet` 局部高精度证据路径（9.34M）

源码位置：[theraset.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/theraset.py#L76-L421)、[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L853-L859)

1. **前端 AA34+化学多尺度 CNN（`MotifCNN`）**：
   - 20 one-hot + 14 固定生化属性 (`34` 维) $\xrightarrow{\text{Linear}(34, 64)}$ 加上 `d_emb`、`chem(residue_chem)`、`masked_mean(chem(chemical))` 以及零初始化 `terminal_proj(7->64)`。
   - 经过两级并行 1D 卷积（`kernels=(3,5,7,9)`，每尺度 `128` 通道，逐位置 `LayerNorm` + `GELU` + `Dropout(0.2)`），输出四尺度特征图 `maps`（`4 × [B, L, 128]`）与全局最大池化 `pooled [B, 512]`。
   - **直接辅助头 `direct`**：`pooled [B, 512] -> 1024 -> 512 -> C`，提供短路径局部监督与直接基准决策。
2. **五源证据编码（`encode_evidence`）**：
   - 四尺度 CNN 残基特征投影至 `dim=256`，与 `SequenceEncoder(depth=0)` + 1 层 `TransformerBlock` 的双 ESM 上下文残基表示相加并 `LayerNorm` 得 `residues [B, L, 256]`；
   - `PropertyEncoder`（25 组 `PROPERTY_GROUPS`, depth=1）生成理化记忆 `properties [B, 25, 256]`；
   - `geometry` + `dssp` + `struct_global` 构成带质量权重 `reliability = 0.3 + 0.7 * conf`（未知为 `1.0`，缺结构为 `0.0`）的结构记忆；
   - `FactorizedPairs` 计算 $O(L^2)$ 序列表征对（`left * right + separation`）与 22 维几何对（16 RBF 距离 + 3 边类型 + 3 可用/置信度通道）至 `pair_dim=32`。
3. **单原型两层证据解码与门控残差修正**：
   - 在 `compact=True, prototype_readout=False, label_context=False` 下，每个标签仅保留 **1 个有效查询**（由 `label_queries [C, 256]` + `prototype_bank` + `global_state` 构成）。
   - 经过 **2 层 `EvidenceDecoder`**：每层分别读取多尺度 `Motif`（4 尺度软加权）、`Context`（双 ESM）、`Properties`、`Structure`（归一化后乘 `structure_strength`）与 `LabelPairRead`（不展开 `[B, C, L, L, d]` 的边缘加权 pair 读出），5 路各自无仿射 `LayerNorm` 后经 `source_score` softmax 动态路由融合 + `FFN(2×)`。
   - 计算证据分支分数 `delta` 与直接头经 `correction_gate`（偏置初始化 `-2.0`）残差叠加：`logits_a_raw = direct + gate * delta`，同时保留 `direct` 与 `evidence_logits = prior + delta` 用于独立辅助监督。

### 4.2 Path B：`GlobalBottleneckPath` 全局异构瓶颈路径（13.06M）

源码位置：[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L310-L687)

1. **无偏置 Span `[MASK]` 融合入口**：
   - 双 ESM `_path_b_plm [B, L, 1920]` $\to 256$ 维，与 `aa_emb + d_emb + chem_emb + term_proj(7->256)` 门控融合。
   - 在训练期以 `exact_rate=True`（反推触发率保证精确 `15%` 遮蔽率）采样连续 `1–3` 残基 span（每条肽至少保留 1 个有效残基），用可学习 `mask_token [1, 1, 256]` 直接替换。
2. **高纯度 9-Token 不变理化编码（`InvariantPropertyEncoder`, depth=2）**：
   - 固定第 0 个 token 为**纯序列内禀理化 token**（`aa_props` 34D 均值/标准差 + 净电荷 + `log(L+1)`，共 70 维投影），确保全缺失外部理化时仍稳定工作；
   - 其余 8 个 token 对应 `CORE_PHYS_GROUPS`（6 组：HELM 修饰摘要、全局 AAC、L-AAC、D-AAC、整肽理化、RDKit 描述符）与 `DPC_SLICES`（2 组 200D 二肽组成），各自拼接观测 mask 后经 2 层 `TransformerBlock` 交互。
3. **非对称 $O(L^2)$ 相对位置/几何偏置序列交互（`PairBiasedSequenceBlock`, depth=2）**：
   - 将残基加性注入质量加权几何特征，生成序列相对间隔对 `seq_pairs` 与几何 RBF 对 `geom_pairs`。
   - 每层先用 depthwise 1D 卷积（`kernels=3, 7, 15`）提取多尺度局部变化，再更新残基外积 pair 状态，并将 `pair_bias(seq_pairs) + geom_bias(geom_pairs.tanh()) * pair_quality` 作为注意力偏置执行自注意力与 4× FFN（完全去掉 $O(L^3)$ 三角乘法）。
4. **24-Slot 潜变量瓶颈融合（`MotifPyramid` + `LatentFusionBlock`, depth=4）**：
   - `MotifPyramid` 生成原残基 + 步长 `1/3/7` 的宽度 `3/7/15` 重叠窗口（深度卷积 + mask 归一化均值）+ `seq_global` token，并附带各尺度 token 数逆比例先验权重。
   - `24` 个可学习 `latents [24, 256]` 经过 4 层 `LatentFusionBlock`：每层分别以交叉注意力读取 `motifs`（含尺度先验）、`prop_tokens` 和 `geom_mem`（归一化后乘 `structure_strength`），拼接投影后进行潜变量自注意力与 FFN，压缩出 `latent [B, 24, 256]` 与 `latent_vec [B, 256]`。
5. **极简瓶颈直读头（`b_decoder_depth=0`）**：
   - `label_queries [C, 256]` 直接通过两路轻量交叉注意并行读取 `latent` 与 `prop_tokens`：`pooled = out_norm(queries + read_latent + read_prop)`，再与 `label_weights [C, 256]` 内积加先验偏置 `label_bias` 输出 `logits_b_raw [B, C]`（不回读高维残基细节，维持瓶颈对低同源跨簇泛化的强正则）。

### 4.3 Path C：`PureAA34Path` 纯序列/手性锚点路径（2.85M）

源码位置：[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L690-L708)、[theraset.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/theraset.py#L76-L145)

- **完全独立于冻结 ESM 与 3D/515D 理化**：输入仅含 `aa`（34D 固定生化编码）、`d` 手性标记（`chirality_only=True`，关闭 `chem` 嵌入）及真实端基/位置特征 `terminal_features`（`use_real_caps=True`）。
- 经过独立的两级 `3/5/7/9` `MotifCNN`（128 通道）最大池化为 `512` 维，再经 `MLP(512 -> 1024 -> 512 -> C)` 输出 `logits_c [B, C]`，专职保底短肽局部高保真模式与纯序列信号。

### 4.4 顶层 `StereoCapGate` 与梯度隔离融合

源码位置：[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L710-L775, L980-L1017)

- **Path A（真实 8D + 256D 上下文条件门控，14,503 参数）**：输入 `feat_a = [has_d, d_frac, n_has_d, c_has_d, real_n_ac, real_c_am, has_cyclic, has_other]`，通过 `mod_gate(feat_a) * ctx_proj(global_state)` 调制后乘 `any_mod`（无修饰样本严格为 `0`），零初始化末层加至 `logits_a`。
- **Path B（原生 6D 纯特征门控，1,191 参数）**：因 `--stereo-caps-scope ac`，Path B 输入 `feat_b = [has_d, d_frac, n_has_d, c_has_d, n_ac, c_am]`（不含 256D 上下文捷径），直接通过 `6 -> 32 -> C` 零初始化 MLP 调制 `logits_b`。
- **三路物理 `.detach()` 融合**：
  $$\text{fused\_logits} = 0.4\,\text{sg}(\text{logits}_A) + 0.4\,\text{sg}(\text{logits}_B) + 0.2\,\text{sg}(\text{logits}_C)$$
  其中 $\text{sg}(\cdot)$ 为 `.detach()`，确保融合输出及任何评测/外部目标对某一路的损失绝不会反传干扰另外两路。

---

## 5. 多目标联合损失、梯度隔离与优化策略

源码位置：[dualpath_mfp.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/models/dualpath_mfp.py#L1019-L1155)、[research_layers.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/research_layers.py#L433-L547)、[research.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/research.py#L1284-L1300)

1. **分路非对称 PU 分类损失（`observed_label_loss`）**：
   - 正例按 Train 逆平方根支持度权重 $w^+_c = \operatorname{clip}(\sqrt{N_{\max}/N_c}, 1, 4)$（均值归一化）加权；
   - 未标注 `0` 位采用 `ASL`（$\gamma^-=2$、概率裁剪偏移 `0.03`）乘以弱负权：Path A 与 Path C 设为 `0.30`，Path B 校准为 `0.45`（防止 Path B 零点漂移与假阳性膨胀）；在 `fine39` 中若某样本仅标 `F__unknown=1`，同家族未测具体亚类额外乘 `0.25` 衰减。
   - **Path A 辅助监督**：`0.2 * direct + 0.1 * evidence`（前 5 轮线性 warmup）。
2. **对称 Top-$K$ 裕度 PU 排序损失（`symmetric_pu_ranking_loss` on Path B, 权重 `0.04`）**：
   - 以 `0` logit（`p=0.50`）为对称中心（`pos_margin=0.5`, `neg_margin=-0.5`, $\gamma=2.0$）：正项拉升最弱已记录正例（按 $1/|P|$ 均值归一化），负项仅惩罚经过 Train 条件共现保护（$\text{logit}_j - 1.5 \max_{i\in P} P_{\text{train}}(j\mid i)$）后仍在 Top-3（`K=3`）的最难未标注负例，其余未标注位梯度精确为 `0`（保护尾部 `Macro-AP`）。
3. **满额分路 Bernoulli R-Drop（`full_branch_rdrop=True`, 权重 `0.10`, 第 6–10 轮线性 ramp）**：
   - 共享同一次 `view_a` 模态丢弃输入执行两次独立网络 Dropout 前向，对 `Path A`、`Path B`、`Path C` 各自 logits 分别计算双向 Bernoulli KL 并直接求和（每路均获完整 `0.10` 一致性约束，不因分支数被平均稀释）。
4. **独立参数组梯度裁剪与异步分支 EMA**：
   - `DualPathMFP.branch_parameter_groups()` 返回 `[group_a, group_b, group_c]`，每步更新各自独立以 `max_norm=5.0` 裁剪，彻底防止某一支路梯度尖峰挤压其余支路有效步长。
   - 第 6 轮起维持 `EMA(decay=0.999)`；主选模采用 `jaccard` 协议（`sample_jaccard@0.50` 主键）；同时在训练末期自动检查 `Path A / B / C` 各自最佳轮快照拼接（异步分支 EMA），仅当在 Val 上严格超越同步 `best_state` 时采纳，并同步保存 `best_macro_ap.pt` 供分析参考。

---

## 6. 推理端：`StructEJ` 结构化期望 Jaccard 组合解码

源码位置：[decisions.py](file:///d:/Data/Antigravity/MFP/src/mfp_nova/decisions.py#L35-L132)、[fit_b0_decision.py](file:///d:/Data/Antigravity/MFP/scripts/fit_b0_decision.py#L19-L103)

针对多标签评测指标 `Sample Jaccard` 与常规 0.5 独立阈值的失配，以及 `fine39` 中“父类 `__unknown` 与子类互斥”的生物学约束，推理期采用零额外神经网络前向的纯数学精确解码器：

1. **3 参数先验感知 BCE 温度/偏置校准（仅 3 个全局自由标量）**：
   $$z^{\text{cal}}_{i,c} = \alpha\, z_{i,c} + \beta_0 - \beta_1 \log(w^+_c)$$
   在 Train 统计固定的 `positive_weights` 上于 Val 以 L-BFGS 拟合 $(\alpha, \beta_0, \beta_1)$，校正长尾类高正权造成的概率零点右移与预测稀疏度，零尾类过拟合。
2. **Train 固定平滑对数优势比耦合矩阵 $J^{\text{train}}$**：
   仅用 **Train** 真实标签统计任意两标签 $(i,j)$ 的平滑对数优势比 $\operatorname{LOR}_{ij}$ 并按 $\frac{\min(n_i, n_j)}{\min(n_i, n_j) + 25}$ 收缩、裁剪至 $[-4, 4]$，对互斥对置零。在 `fine39` 上由 `granularity_mutex_matrix` 自动锁定 **33 对**绝对零共现互斥对（8 个分支家族 `{F__unknown, 亚类}` + `antimicrobial__unknown` 与 4 大抗微生物分支）；`major15` 上 `mutex=None`。
3. **Top-$M$（$M=8$）子集精确期望 Jaccard 搜索**：
   - 对每条肽取校准后概率最高的 $M=8$ 个候选标签构建 $2^8=256$ 个联合状态 $s\in\{0,1\}^8$，定义非独立联合能量：
     $$E(s\mid x) = \sum_{j=1}^8 s_j z^{\text{cal}}_{c_j} + \lambda_{\text{card}}\sum_{j=1}^8 s_j + \lambda_{\text{pair}}\sum_{m<n} s_m s_n J^{\text{train}}_{c_m, c_n}$$
   - 将违反互斥矩阵的非法状态置为 $-\infty$ 后重归一化为合法联合后验分布 $P(Y=s \mid x, Y\text{ legal})$（保留空集 $s=\emptyset$ 参与概率归一化），再通过矩阵乘法直接选出期望样本 Jaccard 最高的合法非空候选集 $S^* = \arg\max_{S \neq \emptyset,\ \text{legal}} \sum_{s} P(Y=s\mid x)\,\frac{|s\cap S|}{|s\cup S|}$。
   - 全局标量 $(\lambda_{\text{pair}}, \lambda_{\text{card}})$ 在 Val 5 折同源簇交叉验证折内网格拟合，确保无过拟合与 `IllMutex = 0`。

---

## 7. `v2` 定稿里程碑成绩与后续冲刺 `fine39 Test → 70%` 研判

`v2_final_3seed_cos65_20261204_110739`（纯净 `armE` 25.2M 单模 + `StructEJ`，`seed=42,43,44`）已完成严格 90% 同源簇零泄漏独立 Test 评价：
- **`fine39 (v2)` Test（8,180 条）**：3-Seed 单模均值 **`64.75% ± 0.78%`**（峰值 **`65.59%`**，`Sample-F1 67.60%`、`Micro-F1 67.72%`、`Macro-AP 61.88%`、`Micro-AUROC 96.57%`），单模反超历史 69.5M `TriEvidence-MFP`（`64.09%`）与 96.4M 7-模型融合（`65.04%`）；
- **`major15 (v2)` Test（8,187 条）**：3-Seed 单模均值 **`68.89% ± 0.16%`**（峰值 **`69.08%`**，`Sample-F1 71.70%`、`Micro-F1 70.23%`、`Micro-AP 76.54%`）。

若下一步继续向 `fine39 (v2) Test → 70%` 发起冲击（适配 8× V100 16GB 与有限磁盘约束），已排除低性价比/不适配路线（短肽 Foldseek-3Di/SaProt、单球双曲头、Soft-Jaccard、Val 类级偏置、250GB 全量 UniRef90），聚焦三条无漏洞主线：
1. **零重训解码与跨任务榨干**：先算 3-Seed 集成 Val/Test 水位，再验证计数收缩 `PMI-Atom-EJ` + `major15` 轴级门控 + `.detach()` 低秩 `SetNLL`（含剔除 Val 巨簇 `cluster_id=1272` 双轨体检）；
2. **跨代际/跨规模/跨架构纯序列基础模型矩阵**：8× V100 16GB 下并行引入 **`ESMC-600M`（28 亿宏基因组）+ `ESM2-3B` + `ProtT5-XL` + `ProstT5(纯AA)`**（选层探针 + 零样本惊奇度/乱序孪生体差分探针）；
3. **超低磁盘天然前体上下文奇兵**：先用 **`90 MB` `Swiss-Prot` 纯序列 FASTA**（严格剥离注释、$L \ge 8$、`L_pre ≥ L_pep + 15`）快速验真前体上下文切片增益，有效再视需要用 **`0–11 GB` 零索引流式 `UniRef50`** 扩覆盖。
