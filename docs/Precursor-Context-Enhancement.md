# 天然前体纯序列上下文增强（Precursor-Context Enhancement）方法说明

> 本文档说明 `antigravity/exp` 分支中**“无注释纯序列底库构建 + 天然前体上下文增强（支柱 4）”**的数据处理流程、科研合规性边界与 `Swiss-Prot` 实证结果。

---

## 1. 核心动机与生物学依据

`therapeutic_2025_v2` 等治疗肽数据集中的成熟肽均长仅 ~18 aa（15.8% `L <= 8`），而 `ESM2-650M` / `ESMC-600M` 等蛋白语言模型均在均长 300+ aa 的全长蛋白上预训练。将孤立短肽直接输入全长 PLM 会丢失蛋白酶切位点（如双碱性 `KR/RR`）、N 端信号肽与前肽域等进化上下文，尤其在 `<0.50` 低同源孤儿区与长尾类上退化明显。

---

## 2. 通用纯序列轻体包构建（`uniref50.fasta.gz` $\to$ `uniref50_pure_seq.txt.zst`）

对应脚本：[scripts/build_uniref50_pure_pack.py](../scripts/build_uniref50_pure_pack.py)

1. **去注释剥离原则（零标签/零元数据泄漏）**：
   - 流式读取公开 FASTA（`Swiss-Prot` 或 `UniRef50`），**丢弃所有以 `>` 开头的标题行**（不保留蛋白名称、物种、Cluster ID、GO 词条或任何功能描述）；
   - 将多行折行合并为“每行一条纯大写氨基酸序列”，过滤掉 `len < 23` 的超短片段（无法满足 `L_pep >= 8` 且 `L_pre >= L_pep + 15` 的物理前体条件）。
2. **产出与可复用性**：
   - 本地由 `uniref50.fasta.gz`（`9.18 GB`）流式压缩生成 `data/uniref50_pure_seq.txt.zst`（**`7.00 GB`**，共 **`41,205,040`** 条纯氨基酸序列，`261.4s`）；
   - 该文件**完全独立于具体数据集与任务划分**，可作为通用资产长期保存并复用于 `fine39`、`major15`、`mtp15`、`mftp21`、`mfbp5` 等任意多肽数据集。

---

## 3. 前体上下文特征提取与零泄漏融合流程

对应脚本：[probe_swissprot_precursor.py](../scripts/probe_swissprot_precursor.py)、[probe_swissprot_signal.py](../scripts/probe_swissprot_signal.py)、[probe_precursor_oof.py](../scripts/probe_precursor_oof.py)

1. **精确无注释纯序列窗口检索**：
   - 仅对 `L >= 8` 的肽建立 8-mer 前缀哈希表，在纯序列库中精确匹配 `prot[pos : pos + L] == pep` 且 `len(prot) >= L + 15` 的天然前体；若多条前体命中，优先选择左右侧翼总长最大的一条，截取上下游各最多 `±64 aa` 组成纯氨基酸窗口 `window_seq`，记录成熟肽精确起止下标 `[pep_start, pep_end]`。
   - 优先使用 `Swiss-Prot`（571,868 条）；若指定 `--extra-pure-pack data/uniref50_pure_seq.txt.zst`，则流式扫描未命中子集进行扩充。
2. **整窗编码 + 成熟肽区间切片（Span Slicing）**：
   - 将整段 `window_seq` 送入冻结 `ESMC-600M`（`[BOS] + window_seq + [EOS]`），让 Transformer 自注意力充分融合信号肽/酶切位点等侧翼上下文；
   - **扔掉左右翼 token**，严格只切片成熟肽自身区间 `[1 + pep_start : 1 + pep_end]`，对 `L12` 与 `L22` 分别做逐残基 `LayerNorm` 并等权平均，再池化为 `[mean, max, std, N3, C3]`（`5760D`）。
3. **Train-only 轻量头与分流融合**：
   - 仅使用 Train 中命中前体的样本训练轻量 256D 瓶颈 MLP（`Dropout -> Linear(5760, 256) -> LN -> GELU -> Dropout -> Linear(256, C)`，2-seed 平均）；
   - 在严格 5 折同源簇交叉验证折内，用 3 参数先验感知 BCE 校准统一尺度后，**仅对命中样本**按全局标量权重 `w` 与主模型融合：`z_final = (1 - w) * z_main + w * z_pre`，未命中样本保持 `z_main` 原封不动，最后统一送入 `StructEJ` 解码。

---

## 4. `Swiss-Prot` 实证结果（`data/therapeutic_2025_v2` `fine39`，零 Test 接触）

- **Gate-1 覆盖率**：`Train 8,273 / 39,455 (20.97%)`、`Val 1,835 / 8,529 (21.51%)`；其中 **`Val Tail-18` 命中率 `35.35%`**、**`Val <0.50` 孤儿区命中率 `31.05%`**。
- **Gate-2 同构对照（`Matched Val 1,835`）**：
  - 256D MLP（仅在 `8,273` 条 Train 上训练）：`Isolated` `MacroAP 40.31% / MicroAP 58.59% / Top-1 60.00%` $\to$ **`Precursor Context` `MacroAP 48.75% (+8.44 pp) / MicroAP 71.16% (+12.57 pp) / Top-1 70.84% (+10.84 pp)`**。
- **Gate-3 叠加于最强多族集成（6 `fine39` + 7 `major15` + `Align-kNN`）5-Fold OOF**：
  - 全集 `FullVal`：**`65.4020%` $\to$ `66.4148%`（`+1.01 pp`）**，`No1272`：**`66.2954%` $\to$ `67.3692%`（`+1.07 pp`）**；
  - `<0.50` 极低同源孤儿区全桶：**`47.47%` $\to$ `50.38%`（`+2.91 pp`）**，`0.50–0.70` 暮光区：**`57.15%` $\to$ `58.99%`（`+1.84 pp`）**，`CZ` 跨轴全错行从 `1,779` 降至 `1,690`。

---

## 5. 论文公平对比口径

为严格区分“模型架构自身能力”与“外部无注释序列库检索增益”，实验汇报采用**双轨制**：
1. **单序列封闭基线轨（No External DB）**：仅使用数据集自身样本（`DualPathMFP` + 四族 PLM + Train-only `Align-kNN` + `S1 ExactMutex`），与文献基线完全同口径公平对比；
2. **检索增强轨（`+ Unlabeled Precursor Context`）**：明确标注使用了无注释纯序列库（等价于蛋白结构/功能预测中的 `UniRef` MSA/PSSM 检索），并补充“跨前体 vs 共享同源前体”消融以透明交代增益来源。
