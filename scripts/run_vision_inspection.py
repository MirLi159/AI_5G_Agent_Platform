import argparse
import json
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision_inspector import DEMO_IMAGE_PATH, VisionInspector, load_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the AI_5G OpenCV quality pipeline with optional YOLO inference."
    )
    parser.add_argument("image", nargs="?", type=Path, default=DEMO_IMAGE_PATH)
    parser.add_argument("--reference", type=Path, help="Fixed-camera normal reference image")
    parser.add_argument(
        "--opencv-only",
        action="store_true",
        help="Skip YOLO and run only the explainable OpenCV pipeline",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "vision_demo",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = load_image(args.image)
    reference = load_image(args.reference) if args.reference else None
    summary, annotated = VisionInspector().inspect(
        image,
        reference_image=reference,
        run_yolo=not args.opencv_only,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "vision_inspection_summary.json"
    image_path = args.output_dir / "vision_inspection_annotated.jpg"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not cv2.imwrite(str(image_path), annotated):
        raise OSError(f"Could not save annotated image: {image_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary: {summary_path}")
    print(f"Annotated image: {image_path}")


if __name__ == "__main__":
    main()
