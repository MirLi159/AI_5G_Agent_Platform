# AI_5G 真实数据建模策略

更新日期：2026-07-15

## 总体原则

项目不再使用模拟 KPI。三类真实数据的字段、采集对象和标签条件不同，因此采用同一分析接口、不同模型实例：

```text
商用 Dataset 03 -> 模型 A（无监督 Isolation Forest）
SpotLight        -> 模型 B1（有监督 Random Forest）
SHIELD           -> 模型 B2（官方预训练 LSTM）
```

Agent 只通过字段签名路由，不会把已经在一种字段上训练的模型强套到另一种数据。

## 模型 A

1. 使用 `Dataset_03_NR_3500.csv` 的 2,213,361 行商用现网记录。
2. 以 100,000 行为一块清洗时间戳、主键、重复值、全空 KPI 和数值类型。
3. 按整个时间跨度 70/15/15 划分训练、验证和测试，禁止随机行拆分。
4. 通过稳定主键哈希抽取开发集，训练段最多保留 100,000 行。
5. 训练 `SimpleImputer + StandardScaler + IsolationForest`，阈值取训练异常分数第 98 百分位。
6. 再次分块扫描全量数据，保存异常分数和候选解释。

结果只能称为异常候选。验证段和测试段异常率高于训练段可能表示状态变化或分布漂移，需要进一步核验，不能自动解释为真实故障率上升。

### 模型 A 验证结果

1. 使用 15.5 万行时间分层开发样本，对验证集和测试集分别计算 PSI、KS、缺失率变化和中位数偏移。
2. 测试段 16 个特征中有 14 个稳定，`baseband_energy_consumption` 为显著漂移（PSI 0.5636），`cqi_rank_2` 为中度漂移（PSI 0.1158）。
3. 全量 54,192 条异常按 84 个日期和 294 个基站扇区完成聚合；异常最多的小区为 `Site 132|1`，异常率约 83.79%。
4. 从每类候选的全量高分记录中分层抽取并回查原始 KPI，形成 100 条复核清单：资源拥塞 45、无线质量 30、能耗 15、未知异常 10。
5. 每条记录包含主要偏离 KPI、异常分数、小区异常率、复核优先级，以及暂时为空的真实标签字段。

这些结果说明测试异常率上升部分伴随特征分布变化，但不能仅凭 PSI、KS 或 Isolation Forest 分数确认故障。

## 模型 B1

1. 读取 SpotLight 官方平台 KPI 样例和纳秒时间区间标签。
2. 清除重复表头，保留覆盖率至少 90% 且非恒定的 174 个特征。
3. 异常行按所属事件分组，正常行按连续 10 秒窗口分组。
4. 使用 GroupShuffleSplit 进行 75/25 留出，避免相邻行同时进入训练和测试。
5. 用 Random Forest 进行二分类评估，再使用完整样例拟合部署模型。

当前 F1 和 ROC-AUC 只表示同一个官方样例内的分组表现。要证明泛化能力，还需要下载完整数据并做跨运行、跨业务和跨异常类型验证。

## 模型 B2

1. 验证 SHIELD 的 60 个特征及时间顺序，处理缺失和重复时间戳。
2. 从官方 `lstm_scaler.pkl` 提取 RobustScaler 的 center/scale，避免运行期依赖旧版 sklearn pickle。
3. 保存并加载官方 r0 PyTorch 权重。
4. 按 10 个时间点构造滑动窗口，使用两层 LSTM 输出 sigmoid 分数，阈值为 0.5。

本项目复现的是官方推理链路，不是自行训练 B2。由于公开 fused CSV 没有逐行标签，输出只能用于演示和待复核告警。

## 产物

- `models/model_a_live_pm.joblib`
- `models/model_b1_spotlight_rf.joblib`
- `models/model_b2_shield_lstm.pth`
- `models/model_b2_shield_scaler.npz`
- `reports/model_a_data_quality.json`
- `reports/model_a_scores.csv.gz`
- `reports/model_a_summary.json`
- `reports/model_a_validation_summary.json`
- `reports/model_a_drift.csv`
- `reports/model_a_daily_anomaly.csv`
- `reports/model_a_validation_top_cells.csv`
- `reports/model_a_review_queue.csv`
- `reports/model_b1_spotlight_summary.json`
- `reports/model_b2_shield_summary.json`

## 禁止的错误口径

- 不把无标签离群点写成已确认故障。
- 不把人为诱发的试验床异常写成商用现网自然故障。
- 不把 B1 的单样例留出指标写成生产环境准确率。
- 不用 B2 的预测作为伪真值再计算其自身 F1。
- 不声称项目训练了官方 SHIELD r0 权重。
- 不把 Agent 的风险分写成校准后的故障概率。
