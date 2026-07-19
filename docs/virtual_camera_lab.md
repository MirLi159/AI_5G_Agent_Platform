# FFmpeg + MediaMTX 低内存虚拟摄像头

## 1. 目标与边界

该链路在没有真实摄像头时生成一个稳定、可重复的 RTSP/HLS 视频源，用于验证
抓帧、OpenCV 图像质量检查、可选 YOLO、Agent 证据审查和报告保存。视频是 FFmpeg
生成的动态测试画面，不是机房现场图像，因此不能用于证明烟火识别的现场准确率。

```mermaid
flowchart LR
    FF["FFmpeg testsrc2<br/>640×360, 10 FPS"] --> MTX["MediaMTX"]
    MTX --> RTSP["RTSP :8554"]
    MTX --> HLS["HLS :8888"]
    RTSP --> CAP["CameraStreamConnector"]
    CAP --> CV["OpenCV 质量与变化检查"]
    CV --> AG["LangGraph 视觉 Agent"]
    AG --> REP["证据与诊断报告"]
```

## 2. 本机组件

- FFmpeg：`D:\ffmpeg\bin\ffmpeg.exe`
- MediaMTX：`D:\MediaMTX\mediamtx.exe`
- 配置：`config\mediamtx.virtual.yml`
- 运行态：`data\runtime\virtual_camera_status.json`
- 最新抓拍：`data\ingestion\virtual_camera\camera_snapshot.jpg`

## 3. 启动与停止

```powershell
cd D:\AI_Projects\AI_5G
.\scripts\start_virtual_camera.cmd
```

脚本只启动本项目管理的两个进程，并写入 PID 文件。默认参数为 640×360、10 FPS、
H.264 ultrafast、约 600 kbit/s；启动前若物理内存达到 93%，脚本会拒绝继续。

```powershell
.\scripts\stop_virtual_camera.cmd
```

停止脚本核对 PID 与进程名，只终止由本项目记录的 FFmpeg/MediaMTX，不会按名称
批量结束其他程序。

## 4. 接口

- RTSP：`rtsp://127.0.0.1:8554/ai5g-camera`
- HLS：`http://127.0.0.1:8888/ai5g-camera/index.m3u8`
- MediaMTX API：`http://127.0.0.1:9997/v3/paths/list`
- FastAPI 状态：`GET /connectors/virtual-camera`
- FastAPI 抓拍：`POST /connectors/virtual-camera/snapshot`
- FastAPI Agent 巡检：`POST /connectors/virtual-camera/inspect?run_yolo=false`

`run_yolo=false` 是低内存默认值，此时仅执行 OpenCV、知识检索、证据分级和报告
生成。需要目标检测时再显式设为 `true`。

## 5. Docker 地址

MediaMTX 运行在 Windows 主机时，容器内不能使用 `127.0.0.1`。在 `.env` 设置：

```dotenv
AI5G_CAMERA_URL=rtsp://host.docker.internal:8554/ai5g-camera
```

真实摄像头的账号和密码只能放在未提交的 `.env`；API 和页面只返回脱敏后的地址。

## 6. 已完成验收

- MediaMTX、FFmpeg 进程和三个端口均可核验。
- 项目连接器成功抓取 640×360 图像，通常读取 3 帧后保存。
- 页面可显示运行态、原图、标注图、OpenCV 质量分和 Agent 报告。
- API、Agent、状态文件失效、PID 失效、凭据脱敏均有自动测试。
- 实测 FFmpeg 与 MediaMTX 合计约 65 MB 工作集；不同机器会有小幅波动。
