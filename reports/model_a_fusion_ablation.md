# 模型 A 融合消融实验

## 实验口径

3 个原始单模型、4 个训练百分位分数融合、6 个两两投票和 3 个三模型投票共 16 组。
融合阈值仅由时间靠前的训练段确定，验证与测试段没有参与调参。
商用 KPI 没有故障真值，因此本报告不计算 Precision、Recall、F1 或 Accuracy。

| 方法 | 家族 | 候选数 | 候选率 | 训练段 | 验证段 | 测试段 | 测试-训练 | 日波动 | 两模型以上支持率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline_isolation_forest | single_model_baseline | 54,192 | 2.45% | 2.04% | 2.75% | 3.92% | +1.88% | 0.915% | 69.78% |
| baseline_robust_zscore | single_model_baseline | 54,941 | 2.48% | 1.97% | 2.98% | 4.22% | +2.25% | 1.104% | 83.59% |
| baseline_autoencoder | single_model_baseline | 49,890 | 2.25% | 2.01% | 2.48% | 3.13% | +1.12% | 0.570% | 76.52% |
| score_mean_if_rz | percentile_score_fusion | 54,448 | 2.46% | 2.00% | 2.85% | 4.09% | +2.09% | 1.021% | 70.49% |
| score_mean_if_ae | percentile_score_fusion | 53,215 | 2.40% | 2.00% | 2.68% | 3.90% | +1.90% | 0.864% | 72.16% |
| score_mean_rz_ae | percentile_score_fusion | 52,262 | 2.36% | 2.00% | 2.72% | 3.59% | +1.59% | 0.804% | 81.57% |
| score_mean_if_rz_ae | percentile_score_fusion | 53,275 | 2.41% | 2.00% | 2.71% | 3.89% | +1.89% | 0.896% | 80.04% |
| vote_if_rz_or | pair_vote_fusion | 78,539 | 3.55% | 3.05% | 3.97% | 5.32% | +2.27% | 1.148% | 67.67% |
| vote_if_rz_and | pair_vote_fusion | 30,594 | 1.38% | 0.97% | 1.76% | 2.82% | +1.85% | 0.877% | 100.00% |
| vote_if_ae_or | pair_vote_fusion | 81,236 | 3.67% | 3.24% | 4.03% | 5.20% | +1.96% | 1.007% | 65.42% |
| vote_if_ae_and | pair_vote_fusion | 22,846 | 1.03% | 0.81% | 1.19% | 1.85% | +1.03% | 0.462% | 100.00% |
| vote_rz_ae_or | pair_vote_fusion | 73,873 | 3.34% | 2.84% | 3.77% | 5.09% | +2.25% | 1.110% | 71.94% |
| vote_rz_ae_and | pair_vote_fusion | 30,958 | 1.40% | 1.14% | 1.68% | 2.26% | +1.12% | 0.547% | 100.00% |
| vote_any_1_of_3 | three_model_vote_fusion | 90,251 | 4.08% | 3.58% | 4.49% | 5.87% | +2.30% | 1.167% | 58.89% |
| vote_majority_2_of_3 | three_model_vote_fusion | 53,146 | 2.40% | 1.98% | 2.81% | 3.87% | +1.89% | 0.929% | 100.00% |
| vote_unanimous_3_of_3 | three_model_vote_fusion | 15,626 | 0.71% | 0.47% | 0.91% | 1.53% | +1.06% | 0.470% | 100.00% |

## 解释边界

No confirmed fault labels are available. This ablation compares candidate volume, temporal drift, stability, consensus and compute cost; it cannot identify the most accurate fusion rule or report Precision/Recall/F1.

- `vote_any_1_of_3` 是高召回候选池，但候选量最大。
- `vote_majority_2_of_3` 是共识复核池，要求至少两个算法同意。
- `vote_unanimous_3_of_3` 最保守，只保留三算法共同候选。
- 分数融合可能发现单个模型阈值外、但多个模型同时偏高的记录。
