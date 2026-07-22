# AI_5G：多源 5G 异常检测与智能运维 Agent

一个可本地运行的简历级 AI 项目。系统针对三种字段不同的真实 5G 数据，自动路由到无监督异常检测、监督分类或时序深度学习模型，并结合 OpenCV/YOLO、故障知识检索和 LangGraph 生成可追溯诊断报告。

## 演示界面

![综合诊断工作台](docs/assets/dashboard_overview.png)

![模型 B1 独立运行评估](docs/assets/model_b1_evaluation.png)

![5G 与摄像头设备接入准备度](docs/assets/device_integration.png)

![OpenCV 与 GPU YOLO 视觉巡检](docs/assets/vision_inspection.png)

![烟火专用 YOLO 真实测试图推理](docs/assets/fire_smoke_inference.jpg)

## 设备接入与服务化

- `src/device_connectors.py` 提供 KPI 文件目录、流式 HTTPS CSV 和 RTSP/RTSPS/HTTP 摄像头抓帧底座，输出来源哈希并隐藏 URL 中的账号、密码和查询参数。
- `src/virtual_5g_adapter.py` 从 Open5GS Prometheus、Docker、UERANSIM/srsRAN 日志、UE TUN 计数和 ICMP 探针采集运行态 KPI，并保留跨来源矛盾与科学边界。
- `src/virtual_5g_experiments.py` 对 GNU Radio 六场景记录自动标签、KPI 时间对齐与质检、过渡区排除、低/中/高强度重复评估、Wilson 95% 区间和 Agent 解释；标签不与模型 A/B1/B2 混用。
- `src/virtual_camera_runtime.py` 读取 FFmpeg/MediaMTX 运行态、核验 PID、隐藏凭据，并将 RTSP 抓拍送入 OpenCV 或视觉 Agent。
- `src/api.py` 额外提供虚拟摄像头与 `/connectors/virtual-5g/experiments` 只读状态接口；大 KPI 上传采用流式落盘，不会一次性装入内存。
- PyTorch、CUDA、Ultralytics、模型 B2 和 Autoencoder 均按需加载；只打开页面、检查 API 或运行 OpenCV 时不会提前占用重型推理内存。
- `Dockerfile` 与 `compose.yaml` 描述 FastAPI 和 Streamlit 双服务；`compose.lowmem.yaml` 将每个服务限制为 640 MB、单 CPU 和单线程数学运行时。容器固定使用官方 CPU PyTorch，避免在 WSL 中重复安装 CUDA；Windows 本地环境仍可使用 RTX 4060。
- 当前重点是虚拟 5G 和虚拟摄像头闭环；真实设备接口保留为后续只读扩展，不作为本项目验收前提。

完整路线、协议选择、安全要求和分阶段验收见 [设备与摄像头接入方案](docs/device_integration_plan.md)，虚拟网络见 [Open5GS + srsRAN + GNU Radio 实验说明](docs/virtual_5g_lab.md)，视频链路见 [FFmpeg + MediaMTX 虚拟摄像头](docs/virtual_camera_lab.md)，演示顺序见 [三分钟演示脚本](docs/demo_script.md)。

> 注意：紧随其后的 25 条 KPI/19 个窗口是历史中等强度快照；最新结论以本文件的“2026-07-21 最终虚拟 5G 验收快照”和 `campaign-final-v17-20260721` 报告为准。

当前虚拟 5G **六场景连续全栈验收已完成**：Open5GS、srsRAN、UE 与 GNU Radio 完成注册、PDU 会话和用户面检查，正式运行生成 25 条 KPI、19 条可对齐窗口（18 条进入评分），时间质检为 `ok`。中等强度场景下透明规则检测器 `TP=0、FP=0、FN=16、TN=2、Recall=0、F1=0`，说明链路和标签流程可用，但现有运行态 KPI 尚不足以识别这些 RF 扰动；该结果不得描述为故障诊断已达标。

当前 Docker **低内存双服务验收已完成**：镜像内为 `torch 2.13.0+cpu` 与 `torchvision 0.28.0+cpu`，API 和 Web 均通过健康检查；受控重启后 API 恢复为 `ready`。两个容器各限制为 640 MB/1 CPU/128 PIDs，验收时 API/Web 分别约占 212/83 MiB，最终镜像构建的主机内存采样峰值为 88.3%，未越过 90% 安全线。机器可读证据见 `reports/container_acceptance.json`。

## 2026-07-21 最终虚拟 5G 验收快照

本节覆盖本轮最终活动 `campaign-final-v17-20260721`，优先于下方历史实验快照。实验只使用虚拟 Open5GS + srsRAN + GNU Radio/ZMQ 链路，不代表商用网络告警、真实射频测量或现场故障真值。

- 完成 16 个实验运行：1 个 `normal` 基线，加 6 类故障场景各 `low/medium/high` 1 次；全部状态为 `completed`，没有失败或内存中断记录。
- 六类场景为：`weak_coverage`、`high_noise`、`narrowband_interference`、`wideband_interference`、`burst_interference`，以及正常基线。实验标签只来自受控 GNU Radio 注入参数。
- 评估范围为 179 条本活动源观测、61 条进入评估流程的观测窗口；混淆矩阵计入 44 个窗口：`TP=24, FP=0, FN=18, TN=2`。
- 透明规则检测器指标为 Precision `1.000`、Recall `0.571`、F1 `0.727`、Accuracy `0.591`。Wilson 95% 区间为 Precision `[0.862, 1.000]`、Recall `[0.422, 0.709]`、Accuracy `[0.444, 0.723]`。
- 分场景检测率：弱覆盖 `6/9=0.667`，高噪声 `6/6=1.000`，窄带干扰 `0/9=0.000`，宽带干扰 `7/9=0.778`，突发干扰 `5/9=0.556`，正常基线 `0/2=0.000`。
- 窄带干扰的 9 个窗口全部漏检，是当前透明规则对 RF 单音扰动的明确盲点；不能把该结果写成“六类故障均已识别”。后续应增加频域功率、峰度/谱峰、CQI/MCS/BLER 与 RSRP/SINR 的稳定观测，并用新的独立重复实验验证。
- 机器可读产物位于 `reports/campaigns/campaign-final-v17-20260721.json`、`data/processed/campaigns/campaign-final-v17-20260721_predictions.csv`、`reports/virtual_5g_alignment_quality.json` 和 `data/processed/virtual_5g_experiments.jsonl`。
- 低内存策略为 WSL `1536MB/4 CPU`、实验保护线 `88%` 或可用内存低于 `1.5GB` 即停止，GNU Radio `256MB`、srsGNB/srsUE 各 `896MB`；本轮主机采样峰值约 `69.2%`。实验结束后已停止容器、Docker Desktop 和 WSL。

## 已实现功能

- **模型 A：商用现网 KPI**
  - 分块清洗 2,213,361 行 5G NR 3500 MHz 性能计数器，避免全量载入内存。
  - 提取能耗、流量、用户数、RB 利用率、CQI 和 MIMO 等 16 个特征。
  - 按时间先后进行 70/15/15 划分，使用 `SimpleImputer + StandardScaler + IsolationForest`。
  - 使用 Isolation Forest、Robust Z-score 与 Autoencoder 的候选并集执行文献约束证据审查；按同小区、工作日/周末和 15 分钟时槽建立训练期稳健基线。
  - 将 90,251 条并集候选归并为 39,266 个事件，输出代理分类、KPI 数值画像、证据维度和置信度；62.75% 证据不足的记录保持未决。
  - 代理标签与 SQLite 真实标签表完全隔离，不用模型输出反向构造 F1。
  - 在相同数据、相同时间切分下增加 Robust Z-score 与 GPU Autoencoder 基线，每个模型仅用训练段第 98 百分位确定阈值。
  - 对比全量与 Top 1000 候选 Jaccard、每日异常率稳定性、训练/推理耗时、CPU 内存、GPU 显存和模型体积。
  - 输出全量异常分数、候选类型、受影响小区和数据质量报告。
  - 使用 PSI 与 KS 检验验证特征漂移，按日期和小区聚合异常趋势。
  - 为高分记录生成主要 KPI 偏离解释和分层 Top 100 外部复核清单。
  - 建立 50 条模型异常与 50 条模型正常的分层随机盲审样本，支持按总体分层规模加权评估。
- **模型 B1：SpotLight 物理试验床**
  - 下载并校验官方完整集：16 个异常运行、57 个基线运行、89 个文件。
  - 对齐平台与无线时间序列，清洗后得到 185,435 行、363 个可用特征。
  - 比较基础/时序 Random Forest、Extra Trees 和 HistGradientBoosting，全部使用按实验运行分组的 OOF 预测选择算法与阈值。
  - 将评估模型、挑战模型和全量部署模型分离，并用 SHA-256 清单绑定测试预测与评估模型。
  - 按完整实验运行划分拟合、阈值验证和测试，输出逐运行、分场景、事件级指标、混淆矩阵、特征重要性和运行级 Bootstrap 区间。
  - 新挑战模型未通过冻结测试集晋级门槛，因此保留跨运行泛化更好的 Random Forest 正式模型。
- **模型 B2：SHIELD 干扰识别**
  - 校验 12 个原始指标衍生的 60 个时序特征。
  - 复现官方 RobustScaler、10 秒滑动窗口和两层 LSTM 推理流程。
  - 使用官方预训练 r0 权重；项目不冒充自行训练该模型。
  - 审计本地官方数据包的标签列与攻击时间表，并输出阈值敏感性、3/5 连续告警、事件汇总和输入分布漂移。
- **Agent 与应用**
  - 根据 CSV 字段自动选择 A、B1 或 B2，并把路由过程写入工具轨迹。
  - 使用独立 OpenCV 管线检查分辨率、曝光、对比度、清晰度、噪声、偏色、信息熵、边缘密度与摄像头遮挡，并输出可解释质量分。
  - 支持固定机位参考帧差分，区分结构变化与全局光照变化；使用 YOLO11n 执行可选 GPU 目标检测。
  - 对 D-Fire 21,527 张公开图片执行跨划分哈希审计、无效框清洗和 GPU 微调，接入独立烟雾/火焰 YOLO11n 候选检测器。
  - 使用中文字符级 TF-IDF 检索故障知识，Pydantic 生成 JSON/Markdown 报告。
  - 使用 SQLite 保存诊断历史和独立人工标签，原始 KPI 与模型分数不会被复核操作改写。
  - 在报告生成前执行证据分级、冲突检查和来源可靠性审查；证据不足时自动降置信度或拒绝给出确定故障结论。
  - 输出最多 3 个候选假设、支持/反对证据、缺失证据以及 3GPP、SpotLight 和 SHIELD 来源链接。
  - Streamlit 提供综合诊断、KPI、模型监控、自动证据审查、三模型基线对比、人工复核、视觉和历史视图；结果可导出 CSV。
  - 高优先级候选用于排障，分层随机盲审样本用于 Precision、Recall 与 F1 评估，两类记录不混算。

## 系统架构

```mermaid
flowchart LR
    A[上传 CSV] --> R{字段路由}
    R --> M1[模型 A: Isolation Forest]
    R --> M2[模型 B1: 两阶段 Random Forest]
    R --> M3[模型 B2: SHIELD LSTM]
    I[巡检图片] --> V1[OpenCV 质检]
    I --> V2[YOLO11n]
    M1 --> G[LangGraph Agent]
    M2 --> G
    M3 --> G
    V1 --> G
    V2 --> G
    K[故障知识库] --> G
    G --> P[Pydantic 报告]
    P --> D[SQLite 历史]
    P --> U[Streamlit 控制台]
    M1 --> H[人工复核工作台]
    H --> L[SQLite 独立标签表]
    L --> E[分层加权评估]
```

模型 A 输入时的实际 Agent 轨迹：

```text
select_kpi_model
-> analyze_model_a
-> search_fault_knowledge
-> assess_evidence
-> generate_report
-> save_diagnosis_history
```

## 当前实验结果

> 表中的虚拟 5G 行保留早期中等强度验收快照，最新结论以“2026-07-21 最终虚拟 5G 验收快照”和 `campaign-final-v17-20260721` 报告为准；虚拟规则检测器指标不能替代模型 A/B1/B2 的真实数据评估。

| 模型 | 数据与评估 | 当前结果 | 科学口径 |
|---|---|---|---|
| A | 2,213,361 行商用现网 KPI；时间切分 | 54,192 个异常候选；训练/验证/测试异常率 2.04%/2.75%/3.92%；测试段 1 个显著和 1 个中度漂移特征 | 无故障标签，不报告 Accuracy/F1，不把离群点写成已确认故障 |
| A 基线对比 | 同一商业现网 KPI、同一 70/15/15 时间切分、各自训练段 98% 阈值 | IF/Robust Z/Autoencoder 分别检出 54,192/54,941/49,890 条；三模型共同候选 15,626 条；Autoencoder 测试-训练异常率增量最低（1.12%） | 只能比较行为、重合与效率；“更稳定”不等于“更准确”，人工标签达标前锁定 Precision/Recall/F1 |
| A 自动证据审查 | 三算法并集 90,251 条；训练期同小区季节基线；多 KPI 弱监督规则 | 39,266 个事件；拥塞风险 229 条、拥塞伴无线退化 364 条、无线退化 3,653 条、热点 9,609 条；56,631 条保持未决 | 全部为代理标签；不能区分弱覆盖与干扰，不写入真实标签表，不解锁 F1 |
| A 复核 | Top 100 排障候选；50/50 模型正常与异常随机盲审样本 | 独立 SQLite 标签表、来源快照、CSV 导出与分层加权指标已就绪；当前真实标签 0 条 | 排障候选不参与指标计算；录入告警或人工结论后才报告 Precision/Recall/F1 |
| B1 | SpotLight 完整集 185,435 行；按实验运行分组 OOF；18 个冻结测试运行 | 正式 RF：Precision 0.433、Recall 0.326、F1 0.371、ROC-AUC 0.848；运行级 F1 95% 区间 0.207-0.506；事件 F1 0.356 | 时序 HGB 在 OOF 上胜出但冻结测试 F1 仅 0.360，未晋级；该测试集在本轮晋级判断后已消耗，不能继续用于调参 |
| B2 | SHIELD Dataset v1；官方 r0 LSTM；标签文件审计 | 649 个窗口中 175 个超过 0.5，合并为 8 个候选事件；67.5% 窗口靠近阈值；50.2% 特征处于极端缩放区 | 发布包没有逐窗口标签或攻击时间表，不计算 Accuracy/F1；输入与官方 scaler 训练分布明显偏移，输出仅作干扰候选 |
| Agent | 4 个确定性证据契约场景 | 状态判断、拒答行为和来源完整性均为 100%，无不受支持的“已确认”结论 | 这是逻辑契约测试，不代表现场故障诊断准确率 |
| 视觉 | OpenCV、通用 YOLO11n 与 D-Fire 专用烟火 YOLO11n | D-Fire 测试集：Precision 0.598、Recall 0.523、mAP50 0.568、mAP50-95 0.288；烟雾 mAP50 0.619，火焰 mAP50 0.517 | 两阶段共 7 个完整训练轮次的公开数据基线；尚无机房现场样本，不宣称现场烟火准确率 |
| 虚拟 5G | Open5GS + UERANSIM/srsRAN + GNU Radio | 六场景低内存全栈验收完成；25 条 KPI、19 条有效对齐窗口，时间质检 `ok`；透明规则检测器 F1=0，后续需增加 PHY/RF 指标 | 90% 主机内存主动停止；注入标签只验证虚拟实验分支，不是商用告警或现场射频测量 |
| 测试 | 模型、时序评估、漂移、路由、Agent、API、连接器、数据库和 UI | 121 passed | 三条真实数据链路、模型 A 融合消融、B1 校准门禁、B2 标签边界、跨模态对齐与冲突处理、公开视觉外测、虚拟 5G 质检、流式上传和 Streamlit 均纳入回归测试 |

最新回归结果为 **130 passed**；其中最终虚拟 5G 活动的标签和评估结果独立留存在 `reports/campaigns/campaign-final-v17-20260721.json`，不会覆盖模型 A/B1/B2 的原始评估口径。

详细数据审计见 [docs/data_sources.md](docs/data_sources.md)，烟火数据与模型报告见 [docs/fire_smoke_model.md](docs/fire_smoke_model.md)，开发状态见 [docs/task_tree.md](docs/task_tree.md)。

## 本轮证据融合与外部验证

- **站点与时间对齐**：综合诊断支持 KPI 站点/窗口和摄像头站点/采集时间元数据。严格同站同窗才允许跨模态增强；错站、错时或元数据不足时只保留各自证据，不进行联合加分。
- **联合证据强度**：按 `raw_strength × reliability` 计算单模态有效证据，对齐后使用 noisy-OR；配置、权重依据与显式冲突矩阵位于 `config/evidence_fusion.json`。输出是分诊强度，不是真实故障概率。
- **模型 A 完整融合消融**：在 2,213,361 行评分上运行 3 个单模型、4 个分数融合、6 个两两 OR/AND 和 3 个三模型投票，共 16 组。任一模型候选 90,251 条，2/3 共识 53,146 条，复核量下降 41.1%；三模型一致 15,626 条。由于没有故障真值，实验不计算 Accuracy/Precision/Recall/F1，也不宣称某一融合最准确。
- **B1 概率校准门禁**：Platt 校准仅在 13,256 行独立验证运行上拟合。它在验证集改善 Brier/ECE，但在 62,538 行冻结测试的运行均衡口径下两项均恶化，因此状态为 `rejected`，只保留审计报告，不进入 Agent 正式推理。
- **视觉公开外测**：D-Fire 21,527 张图像用于训练/内部测试；FURG CC0 固定提交含 23 个视频与 17,936 个火焰框，用冻结阈值按完整视频 1 FPS 外测。940 帧上帧级 F1 0.685、火焰框 AP50 0.235，视频级检出 15/17，6 个负视频均无火焰告警。该结果只证明公开跨数据集原型能力，不是机房现场准确率。
- **来源质检**：许可明确的 D-Fire 与 FURG 可使用；FASDD 因未核验到明确许可证保持隔离；MIVIA 和 Zenodo Indoor Fire Smoke 在条款确认前禁止自动下载。安全演练只允许遮挡、光照、预录蒸汽和 FDS 仿真，禁止在设备附近制造明火、电气故障、烟或水。

联合公式、事件元数据和冲突矩阵见 [联合证据说明](docs/evidence_fusion.md)，公开视频来源与安全演练见 [视觉验证方案](docs/vision_validation_protocol.md)。

## 项目结构

```text
AI_5G/
├─ app.py                         Streamlit 控制台
├─ src/
│  ├─ live_pm_adapter.py          商用现网分块清洗与时间切分
│  ├─ spotlight_full_adapter.py   SpotLight 完整集、多模态对齐与运行划分
│  ├─ shield_adapter.py           SHIELD 60 维时序特征质检
│  ├─ model_a.py                  Isolation Forest
│  ├─ model_a_baselines.py        Robust Z-score 与 GPU Autoencoder
│  ├─ model_a_benchmark.py        三模型全量公平对比与标签评估
│  ├─ model_b1.py                 B1 多算法选择、冠军/挑战者隔离与跨运行评估
│  ├─ model_b2.py                 官方 SHIELD LSTM 推理与无标签敏感性分析
│  ├─ temporal_evaluation.py      连续告警与事件级指标
│  ├─ model_a_validation.py       PSI/KS 漂移、聚合、解释与复核队列
│  ├─ model_router.py             CSV 字段自动路由
│  ├─ kpi_analysis.py             统一分析接口与风险分级
│  ├─ virtual_5g_adapter.py        Open5GS/UERANSIM 运行态 KPI 与质量审计
│  ├─ virtual_camera_runtime.py    MediaMTX/FFmpeg 状态、抓拍与安全端点
│  ├─ runtime_resources.py         无 PyTorch 的 GPU/资源探测
│  ├─ opencv_inspector.py         可解释图像质检与固定机位差分
│  ├─ vision_inspector.py         OpenCV + 可选 YOLO 编排
│  ├─ fire_smoke_training.py      D-Fire 审计、清洗、训练与检查点收尾
│  ├─ fault_knowledge.py          故障知识检索
│  ├─ agent_evidence.py           证据分级、冲突检查与可信度上限
│  ├─ agent_evaluation.py         Agent 确定性契约评估
│  ├─ agent.py                    LangGraph Agent
│  ├─ report_generator.py         结构化报告
│  └─ database.py                 SQLite 历史
├─ scripts/download_spotlight_full.py  SpotLight 断点下载与 SHA-256 清单
├─ scripts/run_vision_inspection.py    OpenCV/YOLO 命令行巡检入口
├─ scripts/collect_virtual_5g_kpi.py   虚拟 5G 运行态单次采集入口
├─ scripts/start_virtual_camera.ps1    低内存 RTSP/HLS 虚拟摄像头启动
├─ scripts/stop_virtual_camera.ps1     仅停止项目管理的视频进程
├─ scripts/run_model_a_evidence_review.py  模型 A 全量自动证据审查
├─ scripts/train_model_a_benchmark.py  模型 A 三基线独立复现实验
├─ scripts/evaluate_agent.py      Agent 证据契约评估
├─ scripts/train_real_models.py   全部真实数据模型统一准备入口
├─ data/fault_knowledge.csv       故障知识库
├─ tests/
├─ docs/
├─ reports/
└─ models/
```

## 本机运行

项目已在 Windows 11、Python 3.14.5、RTX 4060 Laptop GPU 上验证。

```powershell
cd D:\AI_Projects\AI_5G
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python scripts\collect_virtual_5g_kpi.py
scripts\start_virtual_camera.cmd
python scripts\run_vision_inspection.py
python scripts\build_demo_video.py
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
scripts\start_ai5g_local_lowmem.cmd
```

低内存 Docker 双服务运行方式：

```powershell
docker compose -f compose.yaml -f compose.lowmem.yaml build
docker compose -f compose.yaml -f compose.lowmem.yaml up -d
docker compose -f compose.yaml -f compose.lowmem.yaml ps

# 使用结束后释放 Docker/WSL 内存
docker compose -f compose.yaml -f compose.lowmem.yaml down
docker desktop stop
wsl --shutdown
```

浏览器打开 Streamlit `http://localhost:8501`，FastAPI 交互文档位于 `http://localhost:8000/docs`。
自动中文字幕与中文旁白演示视频输出到 `D:\Codex\outputs\AI_5G_demo_cn.mp4`。

虚拟摄像头默认地址为 `rtsp://127.0.0.1:8554/ai5g-camera`，HLS 地址为
`http://127.0.0.1:8888/ai5g-camera/index.m3u8`。本机脚本在物理内存达到
88% 或可用内存低于 1.5 GiB 时主动停止；日常演示不要同时启动完整 5G 栈、Docker 双服务和重型训练。

低内存虚拟 5G 实验示例：

```powershell
scripts\run_virtual_5g_fault_campaign.cmd `
  --start-lab `
  --severities low medium high `
  --repetitions 1 `
  --memory-stop-percent 88 `
  --minimum-available-gb 1.5
```

脚本只使用完整结束且互不重叠的实验区间生成标签；内存中断、失败、时间戳无效或区间歧义的数据不会进入 Precision、Recall、F1。

## 从数据源复现

先下载 SpotLight 完整集，再设置其他本地数据路径：

```powershell
$env:AI5G_LIVE_PM_PATH="D:\data\Dataset_03_NR_3500.csv"
$env:AI5G_SPOTLIGHT_FULL_ROOT="D:\Codex\work\spotlight_full"
$env:AI5G_SHIELD_PATH="D:\data\SHIELD_Dataset_v1\data\processed\fused_data.csv"
$env:AI5G_SHIELD_MODEL_ROOT="D:\data\MLSysOps_Android_JD\models\pretrained\r0"

py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt
python scripts\download_spotlight_full.py
python scripts\train_model_a_benchmark.py
python scripts\train_real_models.py
python -m pytest -q
python -m streamlit run app.py
```

`requirements-gpu.txt` 使用 CUDA 12.6 PyTorch wheel。Isolation Forest、Robust Z-score 与 B1 使用 CPU，自编码器、B2 与 YOLO 在可用时使用 NVIDIA GPU。

## 关键边界

- 三类数据字段不同，因此是三套模型实例，不能把 B1 模型直接套到商用现网或 SHIELD 字段上。
- Open5GS/UERANSIM 采集值是虚拟协议实验的真实运行观测，不是随机数据，但也不是商用现网 PM 或真实射频/物理层测量；当前字段不强行送入 A/B1/B2。
- 模型 A 的“拥塞、无线质量、能耗”输出是基于分位数的候选解释，需要告警、频谱或人工复核。
- 自动证据审查使用文献约束的弱监督规则替代人工初筛，但不替代外部真实标签；详细公式和边界见 [docs/model_a_evidence_methodology.md](docs/model_a_evidence_methodology.md)。
- 模型 A 三基线的阈值都只来自训练时间段；异常率、Jaccard 和时间稳定性不能替代真实故障标签上的 Precision、Recall 与 F1。
- 模型 A 测试段的显著漂移集中在基带能耗，中度漂移集中在 CQI Rank 2；漂移证据本身不是故障证据。
- B1 使用完整实验运行隔离评估，当前跨运行 F1 明显低于旧版样例内评估，说明样例内高分不能代表新运行泛化。
- B1 的新算法只通过训练运行 OOF 选择；冻结测试集只用于一次晋级判断。当前测试集已经在本轮比较中消耗，后续改进需要新的独立运行。
- B1 的平台来源模型无法从 PDCP 训练运行迁移到 MAC 测试运行；无线和网络各只有一个官方运行，因此 Agent 来源输出只能作为排查线索。
- B2 使用官方预训练模型；发布数据没有标签，不能用其预测结果反过来当标签计算 F1。当前输入相对官方 scaler 存在明显分布偏移，因此阈值结果只能用于敏感性观察。
- Agent 的置信度是基于证据完整性和数据来源的规则上限，不是经过现场标注校准的故障概率。
- OpenCV 遮挡、曝光和参考帧差分均为规则候选；烟火 YOLO 的公开测试集指标不能替代特定机房摄像头的独立现场验证。
- 风险分用于告警排序，不是经过校准的故障概率。

## 简历描述参考

> 设计并实现多源 5G 智能运维 Agent：对 221 万行商用现网 KPI 公平比较 Isolation Forest、Robust Z-score 和 GPU Autoencoder；对 SpotLight 完整集执行按实验运行 OOF、多算法冠军/挑战者评估并获得冻结测试 ROC-AUC 0.848；复现 SHIELD 官方 LSTM，并审计无标签与输入漂移边界。自研 OpenCV 巡检管线，并将证据分级、冲突检查、知识检索、GPU YOLO、LangGraph、SQLite 与 Streamlit 集成为可追溯诊断系统。

## 公开来源

- 商用现网 PM 数据：[Zenodo 17815388](https://zenodo.org/records/17815388)
- SpotLight：[GitHub](https://github.com/netsys-edinburgh/SpotLight)
- SHIELD：[数据说明](https://github.com/jxu96/MLSysOps_Android_JD)
- Ultralytics YOLO11：[官方文档](https://docs.ultralytics.com/models/yolo11/)
