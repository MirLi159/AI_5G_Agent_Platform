# AI_5G 设备与摄像头接入方案

## 1. 目标与边界

目标是把当前本地分析项目演进为可部署在机房边缘主机上的只读运维软件：持续接收 5G KPI、告警和摄像头画面，自动路由模型 A/B1/B2 与视觉管线，关联同站点事件，由 Agent 生成带证据和来源的诊断报告。

第一版必须保持只读：不自动修改基站参数、不下发重启或功率控制命令，也不把模型候选写成已确认故障。控制闭环要等设备厂商接口、权限审计、回滚机制和现场验收全部完成后另立版本。

本文所说的“接入 5G 设备端口”是接入网管、SMO 或网元的受控管理接口，不是直接连接天线、射频、前传或用户面数据口。软件应部署在获准进入管理 VLAN 的边缘主机上，只访问白名单设备和只读接口。

## 2. 当前已经具备的底座

| 能力 | 当前状态 | 代码位置 |
|---|---|---|
| KPI 文件目录采集 | 已实现，可复制最新 CSV、计算 SHA-256、识别 A/B1/B2 | `src/device_connectors.py` |
| HTTP KPI 采集 | 已实现流式下载、大小限制、TLS 校验开关和凭据脱敏 | `src/device_connectors.py` |
| 摄像头抓帧 | 已实现 RTSP/RTSPS/HTTP/本地视频抓帧与超时 | `src/device_connectors.py` |
| 诊断接口 | 已实现 KPI、图片、健康检查、接入准备度和报告查询 | `src/api.py` |
| 大文件保护 | KPI 上传流式落盘，图片限制 20 MB，KPI 限制 512 MB | `src/api.py` |
| 模型与 Agent | A/B1/B2、OpenCV、通用 YOLO、证据审计、知识检索、报告和历史 | `src/` |
| 部署描述 | FastAPI、Streamlit、Dockerfile、Compose 和 Windows CI | 项目根目录、`.github/workflows/ci.yml` |

当前连接器是厂商无关底座，不等于已经接通某一台真实设备。真正接通还需要设备型号、接口权限、字段字典和网络连通性。

## 3. 推荐总体架构

```mermaid
flowchart LR
    NMS["5G 网管/SMO/基站"] --> KC["KPI 与告警采集器"]
    CAM["IP 摄像头"] --> VC["ONVIF 发现 + RTSP 抓帧"]
    KC --> Q["本地缓冲队列"]
    VC --> Q
    Q --> NM["字段标准化与数据质检"]
    NM --> A["模型 A/B1/B2"]
    NM --> V["OpenCV + 烟火 YOLO"]
    A --> C["站点/小区/时间窗口关联"]
    V --> C
    C --> AG["证据约束 Agent"]
    AG --> DB["SQLite/PostgreSQL + 对象存储"]
    AG --> API["FastAPI"]
    API --> WEB["Streamlit/Web 控制台"]
    API --> ALM["短信/邮件/企业消息，可选"]
```

边缘主机负责采集、短期缓存和推理。训练数据与大模型训练不应放在生产采集进程中；模型训练完成并验收后，以带版本和哈希的只读制品发布到边缘主机。

### 3.1 推荐软件组件

| 层 | 第一版 | 产品化阶段 | 说明 |
|---|---|---|---|
| 5G HTTPS/文件 | `requests`、现有文件连接器 | `httpx`、`paramiko` | 先覆盖网管 REST 和 SFTP PM 文件 |
| NETCONF/YANG | 按设备需要安装 `ncclient`、`pyang` | 厂商 YANG 版本仓库 | 未确认设备能力前不安装、不猜字段 |
| RESTCONF/SNMP | 按设备需要安装 `httpx`、`pysnmp` | 适配器兼容矩阵 | SNMP 只接受 v3 只读账号 |
| 摄像头 | OpenCV + 系统 FFmpeg | ONVIF 客户端、PyAV/FFmpeg 独立解码进程 | ONVIF 做发现，RTSP/RTSPS 传视频 |
| 调度与队列 | APScheduler 或独立轮询进程 | Redis Streams、NATS 或 RabbitMQ | 采集与模型推理解耦，支持背压 |
| 数据库 | SQLite | PostgreSQL + 对象存储 | 元数据入库，原始 CSV/图片按策略留存 |
| 可观测性 | 结构化日志、健康检查 | Prometheus + Grafana | 监控延迟、积压、掉线、丢帧和磁盘 |
| 部署 | Windows 本机服务 | Docker Compose 或 Linux systemd/Kubernetes | 边缘现场优先选择易回滚的单机部署 |

第一台设备联调前只需要安装它实际使用的适配器依赖。生产环境使用锁定版本的依赖文件和离线安装包，不在设备现场临时升级核心库。

## 4. 5G 设备接入设计

### 4.1 接入优先级

1. **厂商网管导出或只读 REST/HTTPS 接口**：最适合第一台设备，改造量小，先打通真实 KPI。
2. **O-RAN O1/SMO**：用于标准化管理面。O-RAN 将 O1定义为 SMO 与受管网元之间的运维接口；O-RAN SC 的 OAM 参考实现说明，配置管理使用 NETCONF，故障/性能及其他事件使用 HTTP 客户端机制。
3. **NETCONF/RESTCONF + YANG**：用于能力发现、配置/状态读取和厂商 YANG 数据。NETCONF 是 XML/RPC 配置协议；RESTCONF 为 YANG 数据提供 HTTP 接口。第一版只调用读取操作。
4. **SFTP/FTP PM 文件或 SNMP**：作为老设备兼容方式；必须按厂商 MIB、文件规范和采集周期开发独立适配器。

参考标准：

- [3GPP TS 28.532：通用管理服务](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=3427)
- [3GPP 28 系列：性能保障、5G 性能测量与端到端 KPI](https://www.3gpp.org/dynareport?code=28-series.htm)
- [O-RAN 架构与 O1 定义](https://docs.o-ran-sc.org/en/latest/architecture/architecture.html)
- [O-RAN SC OAM 接口说明](https://docs.o-ran-sc.org/projects/o-ran-sc-oam/en/latest/overview.html)
- [IETF RFC 6241: NETCONF](https://www.rfc-editor.org/info/rfc6241/)
- [IETF RFC 8040: RESTCONF](https://www.rfc-editor.org/info/rfc8040/)

### 4.2 协议与端口矩阵

以下只是常见默认值，最终以厂商接口手册、设备实际配置和网络安全审批为准；只放行软件主机到指定设备 IP 的必要出站连接，不批量开放端口。

| 数据源 | 推荐协议 | 常见端口 | 第一版动作 |
|---|---|---:|---|
| 厂商 EMS/NMS/SMO | HTTPS REST/文件 API | 443 | 读取 KPI、告警和资源清单 |
| O-RAN O1/网元管理面 | NETCONF over SSH | 830 | 查询能力与只读状态 |
| YANG 数据服务 | RESTCONF over HTTPS | 443 | `GET` 只读资源与状态 |
| PM 批量文件 | SFTP | 22 | 拉取带时间戳的 CSV/XML/ZIP |
| 传统性能/状态 | SNMPv3 | UDP 161 | 只读轮询厂商 MIB；不使用 v1/v2c 明文口令 |
| 摄像头发现与配置 | ONVIF over HTTPS/HTTP | 443/80 | 发现媒体 Profile、事件和子码流 URI |
| 摄像头视频 | RTSPS/RTSP | 322/554（常见） | 读取低码率子码流并抽帧 |

每个真实适配器都必须实现 `health_check`、`collect`、超时、指数退避、幂等去重、凭据脱敏和来源哈希。设备不支持标准协议时，在同一接口下新增厂商适配器，不能把厂商字段直接泄漏给模型层。

### 4.3 内部标准 KPI 数据契约

所有厂商字段先映射为长表，原始文件仍保留哈希与只读副本：

| 字段 | 含义 | 必填 |
|---|---|---|
| `event_time` | 设备侧采样时间，带时区 | 是 |
| `ingested_at` | 软件接收时间 | 是 |
| `site_id` / `cell_id` | 站点与小区唯一标识 | 是 |
| `vendor` / `device_model` | 厂商和型号 | 是 |
| `technology` | 如 NR、LTE | 是 |
| `kpi_name` | 内部规范名称 | 是 |
| `raw_name` | 厂商原字段名 | 是 |
| `value` / `unit` | 数值和单位 | 是 |
| `interval_seconds` | 采样周期 | 是 |
| `quality_flags` | 缺失、迟到、重复、复位、越界等 | 是 |
| `source_hash` | 原始制品 SHA-256 | 是 |

字段映射必须保存版本，例如 `vendor_x_model_y_v1.yaml`。计数器和比率不能混用；累计计数器要先按采样周期求增量，并识别设备重启导致的归零。

### 4.4 告警契约

告警至少包含 `alarm_id`、`site_id`、`cell_id`、`raised_at`、`cleared_at`、`severity`、`probable_cause`、`vendor_code` 和 `raw_payload_hash`。它与模型分数是两条独立证据链：只有外部告警或人工结论才可进入真实标签表。

## 5. 摄像头接入设计

推荐使用 ONVIF Profile T 做设备发现、媒体配置、事件与 PTZ 能力协商，实际视频通过 RTSP/RTSPS 解码。Profile T 支持 H.264/H.265、元数据、运动/遮挡事件和 HTTPS；ONVIF 已建议新系统从 Profile S 转向 Profile T。

- [ONVIF Profile T](https://www.onvif.org/profiles/profile-t/)
- [ONVIF 关于 Profile S 与 Profile T 的安全建议](https://www.onvif.org/pressrelease/onvif-to-end-support-for-profile-s/)

第一版处理策略：

1. 主码流只用于录像系统，AI 默认读取低码率子码流。
2. 正常状态每 2-5 秒抽一帧；运动/遮挡事件或 KPI 高风险时临时提高到 2-5 FPS。
3. 断流采用指数退避重连，并记录掉线开始、恢复时间和丢帧率。
4. 保存告警前后短窗口的关键帧，不默认长期保存完整视频。
5. 每个固定机位保存一组白天、夜间和恶劣天气正常参考帧。
6. 烟火模型输出仅是视觉候选；完成现场正常负样本、真实/演练正样本验证前，不联动消防控制。

## 6. 事件关联与 Agent

关联键使用 `site_id + cell_id + 时间窗口`。建议窗口为 KPI 采样周期的 2-3 倍，并保留设备时钟偏差。一个事件可以同时包含：

- KPI 异常分数、主要偏离特征和模型版本；
- 设备告警或恢复记录；
- 摄像头质量、遮挡、结构变化和烟火候选；
- 数据完整性、延迟、缺失率与来源哈希；
- Agent 的候选原因、支持/反对证据、缺失证据和下一步检查。

Agent 只负责编排、检索、解释和生成报告，不替代检测模型，也不能自行制造标签。证据冲突时应降低置信度或输出“证据不足”。

## 7. 安全与运维要求

1. 为网管和摄像头创建独立只读账号，禁止使用管理员账号。
2. API 对外开放前必须设置长随机 `AI5G_API_KEY`，生产环境再升级为反向代理 TLS、OIDC/JWT 和角色权限。
3. 凭据放在 `.env`、Windows Credential Manager 或部署平台 Secret 中，不写入 Git、报告、URL 查询参数或日志。
4. 仅允许连接配置清单中的设备地址，阻止用户输入任意 URL，降低 SSRF 风险。
5. 将管理网、摄像网和办公网分区；边缘主机通过防火墙白名单访问设备。
6. 原始 KPI、图片和报告设置保留期限；涉及人员画面时执行脱敏和访问审计。
7. 模型制品保存版本、训练数据摘要、指标、SHA-256 和回滚版本。
8. 采集器、分析器与 Web 服务分进程运行；某个摄像头或模型失败不能拖垮全部采集。

## 8. 分阶段实施与验收

### 阶段 0：软件底座（当前）

交付：本地模型、连接器、FastAPI、Web、Docker/Compose 描述、CI、测试和演示截图。

验收：样例 CSV/图片可经 API 完成诊断；凭据不出现在响应和日志；模型边界在报告中可见。

### 阶段 1：单设备 + 单摄像头试接

需要设备厂商、型号、接口文档、只读测试账号、字段字典、5-10 个原始 KPI 文件，以及一个 RTSP/ONVIF 测试地址。

交付：厂商适配器、字段映射、连接测试页、时钟/单位检查、断线重连和首份真实联调报告。

验收：连续运行 8 小时；KPI 记录数与设备侧相符；凭据脱敏；断网恢复后自动续采；摄像头时间戳可与 KPI 对齐。

### 阶段 2：连续边缘运行

交付：任务调度、磁盘队列、幂等去重、失败重试、结构化日志、Prometheus 指标、PostgreSQL/对象存储和备份策略。

验收：连续运行 7 天；进程重启不丢已落盘数据；重复数据可识别；磁盘达到阈值时自动限流和告警。

### 阶段 3：多模态事件关联

交付：站点拓扑、告警关联、KPI 与视频事件时间窗、烟火专用模型、人工复核闭环和指标看板。

验收：在隔离测试或合规演练中验证误报、漏报和端到端延迟；所有指标按设备/站点/场景分别报告，不用同一阈值冒充全网有效。

### 阶段 4：产品化部署

交付：签名安装包或容器镜像、反向代理、账号权限、审计日志、升级/回滚、设备兼容矩阵、运维手册和故障恢复演练。

验收：安全扫描、断电恢复、模型回滚、并发设备容量和用户验收测试全部通过后，才能讨论有限的人工确认控制功能。

## 9. 你后续必须提供的信息

这些信息无法由代码或公开数据代替，可以暂时不做：

1. 5G 设备厂商、完整型号、软件版本和网络拓扑。
2. 可用协议与端口、接口手册/YANG/MIB、只读账号和测试 IP。
3. KPI 字段字典、单位、采样周期及 5-10 份脱敏原始样本。
4. 告警字段说明和可用于验证的告警/工单时间记录。
5. 摄像头品牌型号、是否支持 Profile T、RTSP 子码流地址和正常参考帧。
6. 数据留存、隐私、网络安全和现场安装限制。

收到这些内容后，下一次开发不需要推翻模型，只需新增厂商适配器和字段映射，并在真实设备上完成联调与验收。
