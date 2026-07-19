# Open5GS + srsRAN + GNU Radio/ZMQ 虚拟 5G 实验环境

## 1. 目标与数据口径

这套环境用于在没有真实基站和手机终端的条件下，验证 5G SA 核心网、gNB、UE、
注册、PDU 会话和用户面数据链路。

采集器保存的是容器和协议栈**实际运行时观测值**，不是随机生成的 CSV。其科学
边界也必须保留：

- Open5GS 模拟 5G 核心网。
- srsRAN 4G 的 srsGNB/srsUE 负责 5G SA 协议栈，GNU Radio 在 ZMQ 链路中转发基带样本。
- UERANSIM 保留为更轻量的协议级回退方案，不是当前最终演示链路。
- 数据可以证明协议流程和虚拟用户面是否工作。
- 数据不能代表商用现网 PM，不能代表真实天线、射频、信道或物理层性能。
- 当前运行态字段与模型 A、B1、B2 的训练字段不同，不能强行套用已有模型。

## 2. 当前架构

```mermaid
flowchart LR
    UE["srsUE<br/>ZMQ"] <--> GR["GNU Radio<br/>ZMQ Broker"]
    GR <--> GNB["srsGNB<br/>ZMQ"]
    GNB --> AMF["Open5GS AMF"]
    AMF --> SMF["Open5GS SMF"]
    SMF --> UPF["Open5GS UPF<br/>192.168.100.1"]
    UPF --> NET["外部网络"]
    AMF --> PROM["Prometheus"]
    SMF --> PROM
    UPF --> PROM
    UE --> COL["AI_5G 只读采集器"]
    PROM --> COL
    COL --> CSV["virtual_5g_kpi.csv"]
    COL --> UI["Streamlit 设备接入页"]
```

本机实验目录为 `D:\5G_Lab\open5gs`，AI 项目目录为
`D:\AI_Projects\AI_5G`。

## 3. 启动顺序

先确认 Docker Desktop 处于 Running，而不是 Paused，然后执行低内存启动脚本：

```powershell
cd D:\5G_Lab\open5gs
powershell -ExecutionPolicy Bypass -File .\start-srsran-gnuradio-lowmem.ps1
```

顺序不能颠倒：

1. 核心网先启动并完成 NRF/SCP/AMF/SMF/UPF 等服务注册。
2. GNU Radio ZMQ Broker 以固定容器地址启动。
3. srsGNB 再通过 SCTP 与 AMF 完成 NG Setup。
4. srsUE 最后执行鉴权、注册和 PDU Session 建立。

停止时执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\stop-srsran-gnuradio-lowmem.ps1
```

## 4. KPI 证据映射

| 项目字段 | 原始证据 | 含义 |
|---|---|---|
| `gnb_count` | AMF `gnb` | AMF 当前识别到的 gNB 数量 |
| `ran_ue_count` | AMF `ran_ue` | 当前 RAN UE 上下文数量 |
| `registered_subscriber_count` | AMF `fivegs_amffunction_rm_registeredsubnbr` | 已注册用户数量 |
| `smf_session_count` | SMF `fivegs_smffunction_sm_sessionnbr` | SMF 会话数量 |
| `upf_session_count` | UPF `fivegs_upffunction_upf_sessionnbr` | UPF 会话数量 |
| `qos_flow_count` | UPF `fivegs_upffunction_upf_qosflows` | QoS Flow 数量 |
| `pfcp_session_count` | SMF `pfcp_sessions_active` | N4/PFCP 活跃会话数量 |
| `ue_ipv4` | `nr_ue` 的 `uesimtun0` | PDU 会话分配的 UE 地址 |
| TUN 字节/包计数 | Linux sysfs | UE 隧道真实收发计数 |
| 网关/公网丢包与 RTT | 经 `uesimtun0` 的 ICMP | 用户面可达性和时延样本 |
| 注册和 PDU 日志证据 | `nr_gnb`/`nr_ue` 日志 | NG Setup、注册和会话过程证据 |

每条记录还保存 `measurement_type=runtime_observation`、数据来源、采集时间和
质量告警，避免把实验数据误写为现场数据。

## 5. 采集与输出

命令行采集一条快照：

```powershell
cd D:\AI_Projects\AI_5G
.\.venv\Scripts\python.exe .\scripts\collect_virtual_5g_kpi.py
```

输出：

- `data\processed\virtual_5g_kpi.csv`：追加式历史记录。
- `reports\virtual_5g_kpi_summary.json`：最近一次快照。
- Streamlit 的“设备接入”页：状态、主要 KPI、质量告警和 JSON 导出。

也可以设置其他 Prometheus 地址：

```powershell
$env:AI5G_PROMETHEUS_URL="http://127.0.0.1:9090"
```

## 6. 质量评分

质量分只衡量本次采集证据是否完整，不是网络性能评分：

| 检查项 | 分值 |
|---|---:|
| 12 个必要核心/监控容器运行 | 20 |
| `nr_gnb` 与 `nr_ue` 运行 | 10 |
| AMF/SMF/PCF/UPF Prometheus 目标健康 | 10 |
| 至少 1 个 gNB | 10 |
| 至少 1 个已注册 RAN UE | 15 |
| SMF 与 UPF 均存在 PDU 会话 | 15 |
| UE TUN 地址存在 | 5 |
| UE 到 UPF 网关零丢包 | 10 |
| UE 经用户面可达公网 | 5 |

即使得分为 100，只要不同证据互相矛盾，状态仍为 `warning`。例如当前环境中
Open5GS N3 exporter 的包计数为 0，但 TUN 计数和 ping 均证明存在流量。系统会
保留该矛盾，不能据此误判“没有数据面流量”。

## 7. 已完成验收

当前本机已验证：

- 低内存 Open5GS 核心网、srsGNB、srsUE 与 GNU Radio Broker 已完成联合运行。
- Prometheus 的 AMF、SMF、PCF、UPF 目标 4/4 健康。
- gNB 完成 SCTP 连接和 NG Setup。
- UE 完成 5G 注册与 PDU Session 建立。
- UE 地址为 `192.168.100.2`，UPF 网关为 `192.168.100.1`。
- UE 到网关和公网的用户面测试均为 0% 丢包。
- GNU Radio 容器限制为 256 MB，srsGNB/srsUE 各限制为 896 MB。
- 本机联合验收峰值为 92.1%，未越过 93% 主动停止线；不要与模型训练并发运行。
- 采集器的正常、矛盾、持久化和 Docker 停止场景均有自动测试。

## 8. 常见问题

### Docker Desktop is manually paused

执行：

```powershell
docker desktop restart
```

然后重新按核心网、gNB、UE 顺序启动。

### WSL 提示 localhost 代理未镜像

这是 Windows 代理与 WSL NAT 的提示，不等于 WSL 或 Docker 失效。以
`docker run --rm hello-world` 是否成功作为 Docker 集成验收。

### 首次鉴权出现 SQN out of range

UERANSIM/Open5GS 可执行一次 AKA 重同步。若后续出现
`Initial Registration is successful`，且 AMF/SMF/UPF 会话均为 1，则该次重同步
已经完成；若持续失败，再核对 IMSI、K、OP/OPc 和 AMF。

## 9. srsRAN/GNU Radio 科学边界

srsRAN + GNU Radio/ZMQ 已完成软件闭环和可审计的故障注入，但没有接入真实 SDR、
天线或标定信道。因此不能把实验值写成真实 RSRP、RSRQ、SINR、BLER 或商用吞吐率。
注入参数只作为“虚拟实验条件”保存，不能伪装成现场测量或运营商告警。

## 10. 故障注入与自动评估

Broker 支持六种互斥场景，始终复用同一个 256 MB 容器：

| 场景键 | 中文含义 | 默认参数 | 证据边界 |
| --- | --- | --- | --- |
| `normal` | 正常基线 | 透明信道 | 供稳健阈值校准 |
| `weak_coverage` | 弱覆盖 | 上下行各衰减 8 dB | 虚拟路径损耗 |
| `high_noise` | 高噪声 | 高斯噪声幅度 0.02 | 虚拟宽带噪声 |
| `narrowband_interference` | 窄带干扰 | 150 kHz 单音，幅度 0.03 | 虚拟单频干扰 |
| `wideband_interference` | 宽带干扰 | 高斯噪声幅度 0.04 | 虚拟宽带干扰 |
| `burst_interference` | 突发干扰 | 0.5 秒开、1.5 秒关 | 虚拟周期性干扰 |

首次更新 Broker 后执行一次镜像构建：

```powershell
cd D:\5G_Lab\open5gs
docker compose -f gnuradio_zmq.yaml build gnuradio_zmq
```

完整低内存实验命令：

```powershell
cd D:\AI_Projects\AI_5G
scripts\run_virtual_5g_fault_campaign.cmd `
  --start-lab `
  --scenarios normal weak_coverage high_noise narrowband_interference wideband_interference burst_interference `
  --duration-seconds 30 `
  --sample-interval-seconds 10 `
  --memory-stop-percent 93
```

脚本依次完成场景确认、KPI 采集、实验清单写入、时间标签对齐、过渡区排除、
混淆矩阵计算和 Agent 解释。默认完成后关闭整套 5G 环境；只有显式传入
`--keep-lab-running` 才会保留容器。

为避免评估泄漏，最早一半符合条件的 `normal` 窗口只用于建立检测基线，
不会进入 Precision、Recall、F1 或混淆矩阵；其余正常窗口与全部故障窗口才用于评分。
如果正常校准样本不足，评估器会明确返回不可评估，而不是用故障样本反推阈值。

输出文件：

- `data/processed/virtual_5g_experiments.jsonl`：实验清单。
- `data/processed/virtual_5g_kpi.csv`：原始运行态 KPI。
- `data/processed/virtual_5g_kpi_labeled.csv`：时间对齐标签。
- `data/processed/virtual_5g_kpi_predictions.csv`：透明规则检测结果。
- `reports/virtual_5g_fault_evaluation.json`：Precision、Recall、F1 和分场景结果。

内存保护：

- 主机达到 93% 时立即终止实验并关闭 5G 栈；参数不允许设置超过 94%。
- GNU Radio 上限 256 MB，gNB 和 UE 各 896 MB。
- 标签和评估过程不加载 PyTorch、YOLO 或模型 B2。

## 11. 与模型 A/B1/B2 的关系

虚拟实验评估器为 `virtual_lab_transparent_rules_v1`，不是模型 A、B1 或 B2。
模型 A、B1、B2 继续使用各自原始数据字段和标签；虚拟注入标签只验证虚拟 5G
分支，不能作为商用网络真实 Precision/Recall。
