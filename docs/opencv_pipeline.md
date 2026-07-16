# OpenCV 巡检管线

## 当前能力

OpenCV 2.0 管线与 YOLO 相互独立，可以只运行传统视觉质检，也可以把质检证据叠加到 YOLO 检测结果上。

| 检查项 | 方法 | 输出 |
|---|---|---|
| 分辨率 | 原图宽高和像素数 | `low_resolution` |
| 曝光 | 灰度均值、暗/亮像素比例、局部网格统计 | `too_dark`、`too_bright` |
| 对比度 | 标准差与 5%-95% 动态范围 | `low_contrast` |
| 清晰度 | 拉普拉斯方差 | `blurry` |
| 噪声 | 原图与 3×3 中值滤波残差 | `excessive_noise` |
| 偏色 | B/G/R 通道均值差异 | `strong_color_cast` |
| 遮挡/空白帧 | 信息熵、Canny 边缘密度与局部平坦比例 | `possible_obstruction` |
| 固定机位变化 | 高斯平滑、绝对差分、Otsu 阈值和形态学处理 | 结构变化、光照变化、变化区域框 |

所有阈值集中在 `QualityThresholds`，质量分由可见的规则扣分得到。原始指标、触发标志、严重度、阈值和处理耗时都会进入 JSON 报告。

## 文件职责

- `src/opencv_inspector.py`：传统视觉指标、规则、参考帧比较和标注层。
- `src/vision_inspector.py`：组合 OpenCV 与可选 YOLO 推理。
- `scripts/run_vision_inspection.py`：命令行运行入口。
- `src/agent.py`：把视觉结果送入 LangGraph 诊断流程。
- `src/report_generator.py`：生成风险、证据与处理建议。
- `app.py`：上传图片、切换 YOLO、参考帧对比和三页结果展示。

## 运行方式

只运行 OpenCV，不加载 YOLO：

```powershell
python scripts\run_vision_inspection.py --opencv-only
```

运行 OpenCV 和 GPU YOLO：

```powershell
python scripts\run_vision_inspection.py
```

对比固定机位参考图片：

```powershell
python scripts\run_vision_inspection.py current.jpg --reference normal.jpg
```

默认输出到 `reports/vision_demo/`。网页入口为 `http://localhost:8501` 的“视觉巡检”。

## 科学边界

- 传统 OpenCV 规则只能发现图像质量、遮挡、曝光和场景变化候选，不是设备故障标签。
- 参考帧比较要求摄像头机位固定；摄像头移动会被视为大面积场景变化。
- 当前 YOLO11n 是 COCO 通用模型，可识别人、车辆等类别，但没有火焰和烟雾专用训练结果。
- 系统不会用颜色阈值冒充火焰/烟雾检测。只有后续接入经过独立测试的专用模型，才开放该类告警。
