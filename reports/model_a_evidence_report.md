# Model A 文献约束证据审查报告

## 结论边界

- 本报告分析三种无监督算法的并集候选，共 90,251 条。
- 所有分类都是代理标签/故障候选，不是真实告警，不写入人工确认标签表。
- 因缺少独立真实标签，本报告不计算 Accuracy、Precision、Recall、F1 或 ROC-AUC。
- 现有字段不能科学区分弱覆盖与干扰，也不能确认硬件、传输、切换或邻区根因。

## 方法

1. 仅使用时间切分中的训练段建立基线，验证和测试记录不参与阈值估计。
2. 基线按“基站-扇区、工作日/周末、一天内 15 分钟时槽”分组；每组少于 8 条时回退到同小区基线。
3. 对每个 KPI 计算训练期 Q05、Q25、中位数、Q75、Q95，稳健尺度为 `(Q75-Q25)/1.349`。
4. 稳健分数为 `z=(当前值-训练中位数)/稳健尺度`；规则同时要求局部尾部分位数和多 KPI 一致证据。
5. 三个模型分别投票；连续相邻的 15 分钟同类候选合并为一个事件。

## 分类结果

| 代理分类 | 记录数 | 事件数 | 候选占比 |
|---|---:|---:|---:|
| 数据质量/物理范围异常候选 | 0 | 0 | 0.00% |
| 不可用或测量中断候选 | 2,457 | 798 | 2.72% |
| 拥塞并伴随无线性能退化候选 | 364 | 236 | 0.40% |
| 资源拥塞风险候选 | 229 | 150 | 0.25% |
| 无线性能退化候选 | 3,653 | 2,259 | 4.05% |
| 业务活动骤降候选 | 38 | 29 | 0.04% |
| 能耗-负载失配候选 | 3 | 3 | 0.00% |
| 连接/计数器突增候选 | 164 | 102 | 0.18% |
| 业务热点候选 | 9,609 | 5,420 | 10.65% |
| 能耗遥测缺口候选 | 4,826 | 2,592 | 5.35% |
| 全局模型画像偏差候选 | 12,277 | 4,511 | 13.60% |
| 多变量未决异常候选 | 56,631 | 23,166 | 62.75% |

## 各类数值画像（中位数）

| 代理分类 | RB 利用率 % | RRC 用户 | 流量 MB/15min | CQI 组合值 | MIMO Rank | RU 能耗 Wh/15min |
|---|---:|---:|---:|---:|---:|---:|
| 不可用或测量中断候选 | 2.50 | 0.00 | 0.00 | NA | NA | NA |
| 拥塞并伴随无线性能退化候选 | 61.15 | 78.49 | 16476.07 | 8.66 | 1.97 | 115.00 |
| 资源拥塞风险候选 | 62.47 | 72.83 | 16860.88 | 8.86 | 1.98 | 116.00 |
| 无线性能退化候选 | 34.56 | 68.46 | 10997.45 | 9.48 | 2.08 | 109.00 |
| 业务活动骤降候选 | 10.39 | 17.78 | 903.90 | 9.26 | 1.64 | 84.00 |
| 能耗-负载失配候选 | 2.50 | 0.00 | 0.00 | 9.90 | 2.01 | 59.00 |
| 连接/计数器突增候选 | 14.85 | 91.50 | 6303.61 | 10.79 | 2.46 | 95.00 |
| 业务热点候选 | 40.95 | 49.57 | 15958.08 | 10.08 | 2.23 | 111.00 |
| 能耗遥测缺口候选 | 2.50 | 0.19 | 4.33 | 9.09 | 1.68 | NA |
| 全局模型画像偏差候选 | 2.50 | 0.00 | 0.00 | 10.01 | 2.18 | 74.00 |
| 多变量未决异常候选 | 21.79 | 41.43 | 8152.76 | 10.29 | 2.27 | 95.00 |

完整 Q25/中位数/Q75、事件时长和算法投票数据见 `model_a_evidence_class_profiles.csv` 与 JSON 摘要。

## 质量控制

- 原始记录：2,213,361 条；三模型并集候选：90,251 条。
- 三模型共同候选：15,626 条。
- 无法进一步分型：56,631 条，占候选 62.75%。
- 物理范围违规：0 条。
- 代理标签确认状态始终为 `weak_supervision_proxy_not_ground_truth`。

## 无法由本数据确认的类别

- 弱覆盖 vs 干扰：需要 RSRP、RSRQ、SINR、BLER/重传及邻区/路测证据。
- 切换、漏配邻区、越区覆盖：需要切换成功率、邻区表、测量事件和位置轨迹。
- 硬件、平台、传输根因：需要基站告警、设备日志、回传时延/丢包和维护工单。
- 真正的模型准确率：需要与模型独立产生的告警、工单或盲审标签。

## 参考依据

- [Performance Management Counters from Live 5G, 4G and 2G Radio Access Network](https://doi.org/10.1038/s41597-026-07723-0): Dataset provenance, units, missing-value semantics and field limitations
- [3GPP TS 28.552: 5G performance measurements](https://www.etsi.org/deliver/etsi_ts/128500_128599/128552/18.10.00_60/ts_128552v181000p.pdf): RRC connection and radio-resource measurement definitions
- [3GPP TS 38.214: NR physical layer procedures for data](https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/): CQI physical-layer context
- [Congestion Analysis of Transport Layer in a Multicell 5G DL Communication System](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346256/): Joint interpretation of PRB use, users, throughput and delay under congestion
- [Measurements and Modelling of Base Station Power Consumption under Real Traffic Loads](https://doi.org/10.3390/s120404281): Load-dependent plus static base-station power behavior
- [A Fault Diagnosis Method for 5G Cellular Networks Based on Knowledge and Data Fusion](https://doi.org/10.3390/s24020401): Required RSRP/RSRQ/SINR evidence and limits of single-KPI rules
- [Automatic fault detection and diagnosis in cellular networks using operations support systems data](https://doi.org/10.1109/NOMS.2016.7502845): Separation of anomaly detection from root-cause diagnosis
- [Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160): Heuristic labeling functions are weak labels, not ground truth
- [Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median](https://doi.org/10.1016/j.jesp.2013.03.013): Robust center and dispersion instead of mean/standard deviation
