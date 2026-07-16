import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


QUALITY_FLAG_SEVERITY = {
    "low_resolution": "warning",
    "too_dark": "critical",
    "too_bright": "critical",
    "low_contrast": "warning",
    "blurry": "critical",
    "excessive_noise": "warning",
    "strong_color_cast": "warning",
    "possible_obstruction": "critical",
}
QUALITY_PENALTIES = {
    "low_resolution": 15,
    "too_dark": 28,
    "too_bright": 28,
    "low_contrast": 18,
    "blurry": 24,
    "excessive_noise": 10,
    "strong_color_cast": 8,
    "possible_obstruction": 35,
}
BLOCKING_FLAGS = {
    "low_resolution",
    "too_dark",
    "too_bright",
    "low_contrast",
    "blurry",
    "possible_obstruction",
}


@dataclass(frozen=True)
class QualityThresholds:
    minimum_width: int = 640
    minimum_height: int = 480
    minimum_brightness: float = 45.0
    maximum_brightness: float = 220.0
    dark_pixel_value: int = 25
    bright_pixel_value: int = 245
    maximum_clipped_ratio: float = 0.65
    minimum_contrast: float = 25.0
    minimum_dynamic_range: float = 70.0
    minimum_blur_score: float = 80.0
    maximum_noise_score: float = 18.0
    maximum_color_cast: float = 0.35
    minimum_entropy: float = 3.2
    minimum_edge_density: float = 0.012
    maximum_flat_region_ratio: float = 0.88
    local_clipped_ratio: float = 0.85
    scene_change_ratio: float = 0.05
    illumination_delta: float = 25.0


def _validate_bgr_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected image as a numpy array")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR color image")
    if image.size == 0:
        raise ValueError("Image is empty")


def _analysis_view(image: np.ndarray, maximum_side: int = 960) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= maximum_side:
        return image
    scale = maximum_side / longest
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _entropy(gray: np.ndarray) -> float:
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probabilities = histogram[histogram > 0] / gray.size
    return float(-(probabilities * np.log2(probabilities)).sum())


def _local_exposure_regions(
    gray: np.ndarray,
    thresholds: QualityThresholds,
    rows: int = 3,
    columns: int = 4,
) -> list[dict[str, Any]]:
    height, width = gray.shape
    regions: list[dict[str, Any]] = []
    for row in range(rows):
        y1 = round(row * height / rows)
        y2 = round((row + 1) * height / rows)
        for column in range(columns):
            x1 = round(column * width / columns)
            x2 = round((column + 1) * width / columns)
            cell = gray[y1:y2, x1:x2]
            dark_ratio = float(np.mean(cell <= thresholds.dark_pixel_value))
            bright_ratio = float(np.mean(cell >= thresholds.bright_pixel_value))
            issue = None
            ratio = 0.0
            if dark_ratio >= thresholds.local_clipped_ratio:
                issue, ratio = "dark_region", dark_ratio
            elif bright_ratio >= thresholds.local_clipped_ratio:
                issue, ratio = "bright_region", bright_ratio
            if issue:
                regions.append(
                    {
                        "issue": issue,
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "clipped_ratio": round(ratio, 4),
                    }
                )
    return regions


def assess_image_quality(
    image: np.ndarray,
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    _validate_bgr_image(image)
    thresholds = thresholds or QualityThresholds()
    height, width = image.shape[:2]
    view = _analysis_view(image)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean())
    contrast = float(gray.std())
    low_percentile, high_percentile = np.percentile(gray, [5, 95])
    dynamic_range = float(high_percentile - low_percentile)
    dark_pixel_ratio = float(np.mean(gray <= thresholds.dark_pixel_value))
    bright_pixel_ratio = float(np.mean(gray >= thresholds.bright_pixel_value))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    median = float(np.median(gray))
    edge_map = cv2.Canny(
        gray,
        int(max(0, 0.66 * median)),
        int(min(255, max(1, 1.33 * median))),
    )
    edge_density = float(np.mean(edge_map > 0))
    entropy = _entropy(gray)

    denoised = cv2.medianBlur(gray, 3)
    noise_score = float(cv2.absdiff(gray, denoised).mean())
    channel_means = view.reshape(-1, 3).mean(axis=0)
    color_cast_score = float(
        (channel_means.max() - channel_means.min())
        / max(float(channel_means.mean()), 1.0)
    )
    mean_local = cv2.blur(gray.astype(np.float32), (15, 15))
    mean_local_squared = cv2.blur(gray.astype(np.float32) ** 2, (15, 15))
    local_variance = np.maximum(mean_local_squared - mean_local**2, 0)
    flat_region_ratio = float(np.mean(local_variance < 9.0))

    flags: list[str] = []
    if width < thresholds.minimum_width or height < thresholds.minimum_height:
        flags.append("low_resolution")
    if (
        brightness < thresholds.minimum_brightness
        or dark_pixel_ratio >= thresholds.maximum_clipped_ratio
    ):
        flags.append("too_dark")
    elif (
        brightness > thresholds.maximum_brightness
        or bright_pixel_ratio >= thresholds.maximum_clipped_ratio
    ):
        flags.append("too_bright")
    if (
        contrast < thresholds.minimum_contrast
        or dynamic_range < thresholds.minimum_dynamic_range
    ):
        flags.append("low_contrast")
    if blur_score < thresholds.minimum_blur_score:
        flags.append("blurry")
    if noise_score > thresholds.maximum_noise_score:
        flags.append("excessive_noise")
    if color_cast_score > thresholds.maximum_color_cast:
        flags.append("strong_color_cast")
    if flat_region_ratio >= thresholds.maximum_flat_region_ratio or (
        entropy < thresholds.minimum_entropy
        and edge_density < thresholds.minimum_edge_density
    ):
        flags.append("possible_obstruction")

    score = max(0, 100 - sum(QUALITY_PENALTIES[flag] for flag in flags))
    if score >= 85 and not flags:
        status = "good"
    elif score >= 60:
        status = "warning"
    else:
        status = "poor"

    original_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    regions = _local_exposure_regions(original_gray, thresholds)
    return {
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1_000_000, 3),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "dynamic_range": round(dynamic_range, 2),
        "dark_pixel_ratio": round(dark_pixel_ratio, 4),
        "bright_pixel_ratio": round(bright_pixel_ratio, 4),
        "blur_score": round(blur_score, 2),
        "edge_density": round(edge_density, 4),
        "entropy": round(entropy, 3),
        "noise_score": round(noise_score, 2),
        "color_cast_score": round(color_cast_score, 3),
        "flat_region_ratio": round(flat_region_ratio, 4),
        "quality_score": score,
        "quality_status": status,
        "quality_flags": flags,
        "flag_severity": {
            flag: QUALITY_FLAG_SEVERITY[flag] for flag in flags
        },
        "local_exposure_regions": regions,
        "suitable_for_detection": not bool(BLOCKING_FLAGS.intersection(flags)),
    }


def compare_frames(
    reference: np.ndarray,
    current: np.ndarray,
    thresholds: QualityThresholds | None = None,
) -> dict[str, Any]:
    _validate_bgr_image(reference)
    _validate_bgr_image(current)
    thresholds = thresholds or QualityThresholds()
    height, width = current.shape[:2]
    reference_resized = cv2.resize(reference, (width, height), interpolation=cv2.INTER_AREA)
    reference_gray = cv2.cvtColor(reference_resized, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    reference_blurred = cv2.GaussianBlur(reference_gray, (5, 5), 0)
    current_blurred = cv2.GaussianBlur(current_gray, (5, 5), 0)
    difference = cv2.absdiff(reference_blurred, current_blurred)

    otsu_threshold, _ = cv2.threshold(
        difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    applied_threshold = max(20.0, float(otsu_threshold))
    mask = (difference >= applied_threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    changed_pixel_ratio = float(np.mean(mask > 0))
    mean_absolute_difference = float(difference.mean())
    brightness_delta = float(current_gray.mean() - reference_gray.mean())
    minimum_area = width * height * 0.005
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < minimum_area:
            continue
        x, y, box_width, box_height = cv2.boundingRect(contour)
        regions.append(
            {
                "bbox_xyxy": [x, y, x + box_width, y + box_height],
                "area_ratio": round(area / (width * height), 4),
            }
        )
    regions.sort(key=lambda item: item["area_ratio"], reverse=True)

    if (
        abs(brightness_delta) >= thresholds.illumination_delta
        and changed_pixel_ratio >= 0.25
    ):
        status = "illumination_change"
    elif changed_pixel_ratio >= thresholds.scene_change_ratio:
        status = "change_detected"
    else:
        status = "stable"

    return {
        "status": status,
        "changed_pixel_ratio": round(changed_pixel_ratio, 4),
        "mean_absolute_difference": round(mean_absolute_difference, 2),
        "brightness_delta": round(brightness_delta, 2),
        "difference_threshold": round(applied_threshold, 2),
        "changed_regions": regions[:20],
        "comparison_scope": "fixed_camera_heuristic",
    }


def annotate_inspection(
    image: np.ndarray,
    quality: dict[str, Any],
    comparison: dict[str, Any] | None = None,
) -> np.ndarray:
    _validate_bgr_image(image)
    output = image.copy()
    height, width = output.shape[:2]
    status_colors = {
        "good": (65, 122, 75),
        "warning": (27, 139, 197),
        "poor": (61, 79, 201),
    }
    color = status_colors[quality["quality_status"]]
    font_scale = min(0.75, max(0.45, width / 1400))
    panel_height = max(62, round(height * 0.075))
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (20, 24, 28), -1)
    cv2.addWeighted(overlay, 0.82, output, 0.18, 0, output)
    cv2.putText(
        output,
        f"OpenCV quality {quality['quality_score']}/100  {quality['quality_status'].upper()}",
        (12, max(24, panel_height // 2 - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        2,
        cv2.LINE_AA,
    )
    flags = quality["quality_flags"]
    flag_text = "flags: none" if not flags else "flags: " + ", ".join(flags[:4])
    cv2.putText(
        output,
        flag_text,
        (12, panel_height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.82,
        (225, 228, 232),
        1,
        cv2.LINE_AA,
    )

    for region in quality.get("local_exposure_regions", [])[:8]:
        x1, y1, x2, y2 = region["bbox_xyxy"]
        region_color = (0, 165, 255) if region["issue"] == "dark_region" else (0, 220, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), region_color, 2)

    if comparison:
        comparison_color = (210, 85, 185)
        for region in comparison.get("changed_regions", []):
            x1, y1, x2, y2 = region["bbox_xyxy"]
            cv2.rectangle(output, (x1, y1), (x2, y2), comparison_color, 2)
        cv2.putText(
            output,
            f"scene: {comparison['status']} ({comparison['changed_pixel_ratio']:.1%})",
            (12, min(height - 12, panel_height + 26)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.82,
            comparison_color,
            2,
            cv2.LINE_AA,
        )
    return output


class OpenCVInspector:
    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def inspect(
        self,
        image: np.ndarray,
        reference_image: np.ndarray | None = None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        started = time.perf_counter()
        quality = assess_image_quality(image, self.thresholds)
        comparison = (
            compare_frames(reference_image, image, self.thresholds)
            if reference_image is not None
            else None
        )
        alerts = []
        flags = set(quality["quality_flags"])
        if "possible_obstruction" in flags:
            alerts.append("camera_obstruction")
        if flags.intersection({"too_dark", "too_bright"}):
            alerts.append("camera_exposure_abnormal")
        if comparison and comparison["status"] == "change_detected":
            alerts.append("scene_change_candidate")
        elif comparison and comparison["status"] == "illumination_change":
            alerts.append("camera_exposure_abnormal")

        summary = {
            "opencv_version": cv2.__version__,
            "pipeline": [
                "resolution",
                "exposure",
                "contrast",
                "sharpness",
                "noise",
                "color_cast",
                "entropy_and_edges",
                "fixed_camera_comparison",
            ],
            "quality": quality,
            "scene_comparison": comparison,
            "domain_alerts": list(dict.fromkeys(alerts)),
            "thresholds": asdict(self.thresholds),
            "processing_ms": round((time.perf_counter() - started) * 1000, 2),
            "scientific_boundary": (
                "OpenCV rules identify image-quality and fixed-camera change candidates; "
                "they do not identify a confirmed equipment fault or fire/smoke class."
            ),
        }
        return summary, annotate_inspection(image, quality, comparison)
