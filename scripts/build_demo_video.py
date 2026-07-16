from __future__ import annotations

import hashlib
import json
import os
import subprocess
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = PROJECT_ROOT / "docs" / "assets"
OUTPUT_PATH = Path(r"D:\Codex\outputs\AI_5G_demo_cn.mp4")
WORK_ROOT = Path(r"D:\Codex\work\ai5g_demo")
REPORT_PATH = PROJECT_ROOT / "reports" / "demo_video.json"
FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
VOICE_NAME = "Microsoft Huihui Desktop"
FPS = 24
WIDTH = 1280
HEIGHT = 720
SILENCE_SECONDS = 0.7


@dataclass(frozen=True)
class Segment:
    image_name: str
    title: str
    subtitle: str
    narration: str


SEGMENTS = [
    Segment(
        "dashboard_overview.png",
        "AI_5G 多源智能运维 Agent",
        "真实 5G 数据、机器学习、计算机视觉、Agent 与工程服务化",
        (
            "这是 AI 五 G 多源智能运维系统。项目不是简单调用大模型，"
            "而是把真实五 G 数据清洗、三类机器学习模型、计算机视觉、"
            "证据约束 Agent、数据库和 Web 应用整合成可追溯的诊断流程。"
        ),
    ),
    Segment(
        "model_b1_evaluation.png",
        "模型 B1：跨实验运行评估",
        "冻结测试 F1 0.371，ROC-AUC 0.848，未让较差挑战模型上线",
        (
            "模型 B 一使用 SpotLight 真实五 G 物理试验床数据。"
            "训练、阈值验证和测试按照完整实验运行隔离。"
            "四种候选算法经过分组交叉验证后，新挑战模型在冻结测试集上的 F 一"
            "低于原随机森林，因此系统保留泛化更好的正式模型，避免为了追求新算法而过拟合。"
        ),
    ),
    Segment(
        "vision_inspection.png",
        "OpenCV 与烟火专用 YOLO",
        "图像质量、遮挡、场景变化、通用目标和烟火候选分层输出",
        (
            "视觉管线先用 Open C V 检查清晰度、曝光、噪声、遮挡和固定机位变化，"
            "再调用 GPU 目标检测。烟火专用 Yolo 使用二万一千五百二十七张"
            "D Fire 图片完成质检和两阶段微调。公开测试集的精确率为零点五九八，"
            "召回率为零点五二三，mAP 五十为零点五六八。"
            "这些指标只代表公开数据，不能替代真实机房现场验证。"
        ),
    ),
    Segment(
        "device_integration.png",
        "5G 设备与摄像头接入底座",
        "HTTPS/文件 KPI、RTSP/RTSPS 与未来 O-RAN O1 适配",
        (
            "设备接入层已经支持 CSV 文件目录、流式 HTTPS KPI 和 RTSP 摄像头抓帧，"
            "并提供 Fast API 健康检查和诊断接口。"
            "未来接入真实网元时，通过厂商网管或 O RAN O 一管理接口只读采集，"
            "不直接连接射频、前传或用户面端口，也不自动修改基站参数。"
        ),
    ),
    Segment(
        "dashboard_overview.png",
        "工程与科学边界",
        "模型候选、设备告警和人工标签彼此隔离",
        (
            "系统已经加入证据分级、冲突检查、置信度上限和证据不足拒答，"
            "并通过八十项回归测试。当前版本适合本地演示和只读辅助运维。"
            "真正部署前还需要厂商接口文档、只读账号、真实告警标签、"
            "机房摄像头样本以及连续七天的现场验收。"
        ),
    ),
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _synthesize_speech(text: str, output_path: Path) -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "AI5G_SPEECH_TEXT": text,
            "AI5G_SPEECH_OUTPUT": str(output_path),
            "AI5G_SPEECH_VOICE": VOICE_NAME,
        }
    )
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice($env:AI5G_SPEECH_VOICE); "
        "$s.Rate = 0; $s.Volume = 100; "
        "$s.SetOutputToWaveFile($env:AI5G_SPEECH_OUTPUT); "
        "$s.Speak($env:AI5G_SPEECH_TEXT); "
        "$s.Dispose()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        check=True,
        env=environment,
    )


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as source:
        return source.getnframes() / source.getframerate()


def _combine_audio(paths: list[Path], output_path: Path) -> None:
    with wave.open(str(paths[0]), "rb") as first:
        params = first.getparams()
    silence_frames = int(params.framerate * SILENCE_SECONDS)
    silence = b"\x00" * silence_frames * params.nchannels * params.sampwidth

    with wave.open(str(output_path), "wb") as destination:
        destination.setparams(params)
        for path in paths:
            with wave.open(str(path), "rb") as source:
                if (
                    source.getnchannels(),
                    source.getsampwidth(),
                    source.getframerate(),
                ) != (params.nchannels, params.sampwidth, params.framerate):
                    raise ValueError("Narration WAV formats do not match")
                destination.writeframes(source.readframes(source.getnframes()))
            destination.writeframes(silence)


def _cover_image(image: np.ndarray) -> np.ndarray:
    source_height, source_width = image.shape[:2]
    scale = max(WIDTH / source_width, HEIGHT / source_height)
    resized = cv2.resize(
        image,
        (round(source_width * scale), round(source_height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    start_x = max(0, (resized.shape[1] - WIDTH) // 2)
    start_y = max(0, (resized.shape[0] - HEIGHT) // 2)
    return resized[start_y : start_y + HEIGHT, start_x : start_x + WIDTH]


def _zoom_frame(image: np.ndarray, progress: float) -> np.ndarray:
    zoom = 1.0 + 0.025 * progress
    crop_width = round(WIDTH / zoom)
    crop_height = round(HEIGHT / zoom)
    start_x = (WIDTH - crop_width) // 2
    start_y = (HEIGHT - crop_height) // 2
    crop = image[
        start_y : start_y + crop_height,
        start_x : start_x + crop_width,
    ]
    return cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def _wrap_chinese(text: str, width: int) -> list[str]:
    return [text[index : index + width] for index in range(0, len(text), width)]


def _caption_frame(
    frame: np.ndarray,
    segment: Segment,
    segment_index: int,
    progress: float,
) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, HEIGHT - 176, WIDTH, HEIGHT), fill=(16, 24, 32, 218))
    draw.rectangle(
        (0, HEIGHT - 6, round(WIDTH * progress), HEIGHT),
        fill=(31, 163, 139, 255),
    )
    title_font = ImageFont.truetype(str(FONT_BOLD), 34)
    body_font = ImageFont.truetype(str(FONT_REGULAR), 24)
    small_font = ImageFont.truetype(str(FONT_REGULAR), 19)
    draw.text((54, HEIGHT - 150), segment.title, font=title_font, fill="white")
    lines = _wrap_chinese(segment.subtitle, 44)
    for index, line in enumerate(lines[:2]):
        draw.text(
            (54, HEIGHT - 96 + index * 32),
            line,
            font=body_font,
            fill=(220, 228, 234, 255),
        )
    draw.text(
        (WIDTH - 115, 28),
        f"{segment_index + 1}/{len(SEGMENTS)}",
        font=small_font,
        fill=(35, 73, 78, 255),
    )
    composed = Image.alpha_composite(canvas, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


def _write_video(segment_durations: list[float], output_path: Path) -> int:
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create the MP4 video")

    frame_count = 0
    try:
        for segment_index, (segment, duration) in enumerate(
            zip(SEGMENTS, segment_durations, strict=True)
        ):
            image = cv2.imread(str(ASSET_ROOT / segment.image_name))
            if image is None:
                raise FileNotFoundError(f"Demo image cannot be read: {segment.image_name}")
            base = _cover_image(image)
            frames = max(1, round(duration * FPS))
            fade_frames = max(1, round(0.35 * FPS))
            for frame_index in range(frames):
                progress = frame_index / max(1, frames - 1)
                frame = _zoom_frame(base, progress)
                frame = _caption_frame(frame, segment, segment_index, progress)
                fade = min(
                    1.0,
                    (frame_index + 1) / fade_frames,
                    (frames - frame_index) / fade_frames,
                )
                if fade < 1.0:
                    frame = np.clip(frame.astype(np.float32) * fade, 0, 255).astype(
                        np.uint8
                    )
                writer.write(frame)
                frame_count += 1
    finally:
        writer.release()
    return frame_count


def _verify_video(path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Generated video cannot be opened: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        samples = []
        for position in (0, max(0, frame_count // 2), max(0, frame_count - 2)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not decode verification frame {position}")
            samples.append(float(frame.std()))
    finally:
        capture.release()
    if min(samples) < 4.0:
        raise RuntimeError("Generated video contains a near-blank verification frame")
    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": frame_count / fps,
        "minimum_sample_stddev": min(samples),
    }


def main() -> None:
    for required in (FONT_REGULAR, FONT_BOLD):
        if not required.exists():
            raise FileNotFoundError(f"Chinese font not found: {required}")
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    narration_paths = []
    durations = []
    for index, segment in enumerate(SEGMENTS):
        narration_path = WORK_ROOT / f"narration_{index:02d}.wav"
        _synthesize_speech(segment.narration, narration_path)
        narration_paths.append(narration_path)
        durations.append(_wav_duration(narration_path) + SILENCE_SECONDS)

    narration_path = WORK_ROOT / "narration.wav"
    silent_video_path = WORK_ROOT / "silent_demo.mp4"
    _combine_audio(narration_paths, narration_path)
    written_frames = _write_video(durations, silent_video_path)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(silent_video_path),
            "-i",
            str(narration_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-shortest",
            str(OUTPUT_PATH),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    verification = _verify_video(OUTPUT_PATH)
    report = {
        "output_path": str(OUTPUT_PATH),
        "sha256": _sha256(OUTPUT_PATH),
        "size_bytes": OUTPUT_PATH.stat().st_size,
        "generated_at": datetime.now().astimezone().isoformat(),
        "voice": VOICE_NAME,
        "audio_track": True,
        "captioned": True,
        "segments": len(SEGMENTS),
        "frames_written_before_mux": written_frames,
        **verification,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
