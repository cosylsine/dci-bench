# DCI Bench 评价体系方案

## 一、主表评价指标总览

| 指标 | 衡量维度 | Agent（变长输出，$1 \le k \le 10$） | Baseline（Embedding / Reranker） |
| :--- | :--- | :--- | :--- |
| **F1（主指标）** | 精准度与自主停止能力 | 按模型每道题实际返回的文档集合计算 | **1. 兜底基准**：固定窗口 `F1@10` 或按测试集平均真实文档数截断的 `F1@Avg-K`<br>**2. 理论上界**：`Oracle-K F1`（等价于 **R-Precision**） |
| **NDCG@10** | 排序质量与召回上限 | 按模型输出文档的先后顺序作为排序，不足 10 篇补零 | 标准 Top-10 计算 |
| **Recall@10** | 信息覆盖率（是否漏找） | 按实际返回集合计算 Recall | 标准 Top-10 计算 |
| **Avg. K** | 上下文效率与停止倾向 | 统计模型在测试集上的平均返回文档数 | 固定为 10（或对应截断值），并与 **Avg. Gold K** 对照 |

---

## 二、核心指标的设计逻辑

### 1. F1 对比架构：兜底基准 + 理论上界

为了解决“Agent 变长输出 vs Baseline 定长输出”的对比难题，为 Baseline 设置两档 F1 参照，形成完整的对比区间：

* **无作弊兜底（Fixed / Avg-K F1）**：在不知道每道题真实相关文档数的前提下，Baseline 只能采用统一截断策略（推荐汇报 `F1@10`，或取测试集平均真实相关文档数 $\bar{k}^*$ 汇报 `F1@Avg-K`）。这代表 Baseline 在真实部署场景下的实际 F1 表现。
* **理论上界（Oracle-K F1 / R-Precision）**：假设 Baseline 提前获知每道题的真实相关文档数 $k^*$，并精准截取 Top-$k^*$ 计算 F1。数学上，此时 $\text{Precision}@k^* = \text{Recall}@k^* = \text{Oracle-}K\text{ F1}$，即经典 IR 指标 **R-Precision**。
  * *叙事价值*：如果 Agent 超过了兜底基准，说明其自主停止机制有效；如果能逼近甚至超过 Oracle-K F1，则证明 Agent 不仅会停，而且在极少文档内实现了比传统检索更高的精准度。

### 2. NDCG@10 与 Recall@10（补齐排序与召回视角）

* **防“偷懒”与防“冗余”互补**：`NDCG@10` 不惩罚凑满 10 篇的冗余噪声，但对漏召回和排序靠后敏感；`F1` 严格惩罚冗余噪声。两者结合可以防止模型通过极端策略（例如永远只输出 1 篇最稳的文档，或永远凑满 10 篇）刷分。
* **补零合理性**：Agent 返回不足 10 篇时按输出顺序计算并在末尾补零（视为不相关文档），只要未漏掉相关文档，其 NDCG@10 与返回 10 篇的模型完全等价，不存在天然吃亏的问题。

### 3. Avg. K（揭示模型行为特征）

在主表中汇报每个模型的平均返回文档数 `Avg. K`，并在数据集统计中给出测试集的平均真实相关文档数 `Avg. Gold K`。两者对照可以直观揭示不同 LLM 的决策风格——是偏保守（`Avg. K` 远小于 `Avg. Gold K`，导致 Recall 偏低），还是偏贪婪（趋近于 10，导致 Precision 偏低）。

---

## 三、可视化对比方案：PR 曲线 + Iso-F1 等高线

在实验分析（Analysis）章节中，用 **Precision-Recall (PR) 曲线** 替代口头讨论的“AUC 曲线”：

* **Baseline 画曲线**：针对 Embedding 和 Reranker，通过滑动截断窗口 $k \in \{1, 2, \dots, 10\}$（或滑动相似度阈值），在 Precision-Recall 坐标系中绘制连续的 PR 曲线。
* **Agent 画散点**：将各个 Agent 模型在测试集上的整体 $(\text{Recall}, \text{Precision})$ 绘制为图上的独立散点。
* **背景加 Iso-F1 等高线**：在坐标系背景中加入淡灰色的 $F1 = 0.2, 0.4, 0.6, 0.8$ 虚线。

这张图能一举两得：既保留了“跨阈值全局对比”（如果 Agent 散点落在 Baseline 曲线的右上方，说明其在任意截断下都严格占优），又通过等高线与主表的 F1 指标在视觉上完全打通。

---

## 四、代码实现对应

* **指标计算 (`dci_bench/scoring/retrieval.py`)**：实现 `f1_at_k`（实际返回长度为分母）、`f1_at_avg_k`、`r_precision` / `oracle_k_f1`、`ndcg_at_k`（不足 10 篇末尾自然等价补零）、`recall_at_k`、`returned_k` / `gold_k`（`Avg. K` 与 `Avg. Gold K`）以及 `compute_pr_curve`（$k=1 \dots 10$）。
* **图表生成 (`dci_bench/scoring/plots.py`)**：`render_pr_iso_f1_svg` 生成带 $F1 \in \{0.2, 0.4, 0.6, 0.8\}$ Iso-F1 等高线背景、Baseline PR 曲线和 Agent 散点的 SVG 图表。
* **报告聚合 (`python -m dci_bench --report`)**：输出包含主表全部指标的 `report.md`、`summary.json` 以及 `pr_curve_lite.svg` / `pr_curve_full.svg`。

---
