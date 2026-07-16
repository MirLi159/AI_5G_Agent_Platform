import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fire_smoke_training import (
    audit_fire_smoke_dataset,
    finalize_fire_smoke_checkpoint,
    fine_tune_fire_smoke_training,
    prepare_fire_smoke_dataset,
    train_fire_smoke_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit and train the dedicated D-Fire fire/smoke detector."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path(os.getenv("AI5G_FIRE_DATA_ROOT", r"D:\Codex\work\fire_smoke")),
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--finalize-run",
        type=Path,
        help="Evaluate and publish best.pt from an interrupted or completed run.",
    )
    parser.add_argument(
        "--fine-tune-checkpoint",
        type=Path,
        help="Start a memory-safe stage-2 run from validated checkpoint weights.",
    )
    parser.add_argument(
        "--interruption-reason",
        help="Optional factual reason recorded when finalizing an interrupted run.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--time-hours", type=float)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--workers",
        type=int,
        default=0 if os.name == "nt" else 4,
        help="Use 0 on Windows to avoid one CUDA runtime per spawned worker.",
    )
    parser.add_argument(
        "--reuse-audit",
        action="store_true",
        help="Reuse only a passing audit whose resolved dataset root matches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fine_tune_checkpoint:
        result = fine_tune_fire_smoke_training(
            args.dataset,
            args.fine_tune_checkpoint,
            time_hours=args.time_hours or 0.5,
            image_size=args.image_size,
            batch=args.batch,
            workers=args.workers,
        )
    elif args.finalize_run:
        result = finalize_fire_smoke_checkpoint(
            args.dataset,
            args.finalize_run,
            epochs_requested=args.epochs,
            time_hours=args.time_hours,
            image_size=args.image_size,
            batch=args.batch,
            workers=args.workers,
            interruption_reason=args.interruption_reason,
        )
    elif args.audit_only:
        result = audit_fire_smoke_dataset(args.dataset)
    elif args.prepare_only:
        result = prepare_fire_smoke_dataset(args.dataset)
    else:
        result = train_fire_smoke_model(
            args.dataset,
            epochs=args.epochs,
            time_hours=args.time_hours,
            image_size=args.image_size,
            batch=args.batch,
            workers=args.workers,
            reuse_audit=args.reuse_audit,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
