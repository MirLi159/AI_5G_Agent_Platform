from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.virtual_5g_adapter import OUTPUT_PATH, Virtual5GKpiCollector, persist_snapshot
from src.virtual_5g_experiments import (
    EXPERIMENT_LOG_PATH,
    LABELED_KPI_PATH,
    SCENARIO_SPECS,
    align_kpi_files,
    create_experiment,
    evaluate_virtual_lab_file,
    finish_experiment,
    mark_experiment_active,
)


DEFAULT_LAB_ROOT = Path(r"D:\5G_Lab\open5gs")
BROKER_ENV_NAMES = {
    "dl_attenuation_db": "AI5G_DL_ATTENUATION_DB",
    "ul_attenuation_db": "AI5G_UL_ATTENUATION_DB",
    "noise_amplitude": "AI5G_NOISE_AMPLITUDE",
    "tone_amplitude": "AI5G_TONE_AMPLITUDE",
    "tone_frequency_hz": "AI5G_TONE_FREQUENCY_HZ",
    "burst_on_seconds": "AI5G_BURST_ON_SECONDS",
    "burst_off_seconds": "AI5G_BURST_OFF_SECONDS",
    "frequency_offset_hz": "AI5G_FREQUENCY_OFFSET_HZ",
}
REQUIRED_RADIO_CONTAINERS = {
    "srsgnb_zmq_gr",
    "srsue_5g_zmq_gr",
    "gnuradio_zmq",
}


class MemoryGuardStop(RuntimeError):
    pass


def _run(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    timeout: float = 120.0,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    result = subprocess.run(
        list(args),
        cwd=cwd,
        env=dict(env) if env is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=creation_flags,
    )
    if check and result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        raise RuntimeError(f"Command failed ({result.returncode}) {' '.join(args)}{suffix}")
    return result


def memory_percent() -> float:
    return float(psutil.virtual_memory().percent)


def assert_memory_headroom(
    threshold: float,
    stage: str,
    *,
    announce: bool = True,
) -> float:
    load = memory_percent()
    if announce or load >= threshold:
        print(f"Memory at {stage}: {load:.1f}% (stop threshold {threshold:.1f}%)")
    if load >= threshold:
        raise MemoryGuardStop(
            f"Host memory reached {load:.1f}% during {stage}; stopping before 95%."
        )
    return load


def _running_containers(lab_root: Path) -> set[str]:
    result = _run(
        ["docker", "ps", "--format", "{{.Names}}"],
        cwd=lab_root,
        timeout=15,
    )
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _stop_lab(lab_root: Path) -> None:
    stop_script = lab_root / "stop-srsran-gnuradio-lowmem.ps1"
    _run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(stop_script),
        ],
        cwd=lab_root,
        timeout=90,
        check=False,
    )


def _start_lab(lab_root: Path) -> None:
    start_script = lab_root / "start-srsran-gnuradio-lowmem.ps1"
    _run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(start_script),
        ],
        cwd=lab_root,
        timeout=360,
    )


def _scenario_environment(
    scenario: str,
    parameters: Mapping[str, object],
) -> dict[str, str]:
    environment = os.environ.copy()
    environment["AI5G_FAULT_SCENARIO"] = scenario
    for name in BROKER_ENV_NAMES.values():
        environment.pop(name, None)
    for parameter, value in parameters.items():
        if parameter in BROKER_ENV_NAMES:
            environment[BROKER_ENV_NAMES[parameter]] = str(value)
    return environment


def _activate_scenario(
    lab_root: Path,
    scenario: str,
    parameters: Mapping[str, object],
    *,
    memory_threshold: float,
) -> dict[str, object]:
    assert_memory_headroom(memory_threshold, f"before {scenario} activation")
    _run(
        [
            "docker",
            "compose",
            "-f",
            "gnuradio_zmq.yaml",
            "up",
            "-d",
            "--force-recreate",
            "gnuradio_zmq",
        ],
        cwd=lab_root,
        env=_scenario_environment(scenario, parameters),
        timeout=90,
    )

    deadline = time.monotonic() + 20.0
    latest: dict[str, object] = {}
    while time.monotonic() < deadline:
        assert_memory_headroom(memory_threshold, f"{scenario} broker readiness")
        result = _run(
            [
                "docker",
                "exec",
                "gnuradio_zmq",
                "cat",
                "/run/ai5g/status.json",
            ],
            cwd=lab_root,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            try:
                latest = json.loads(result.stdout)
            except json.JSONDecodeError:
                latest = {}
        if latest.get("state") == "running" and latest.get("scenario") == scenario:
            return latest
        time.sleep(1)
    raise RuntimeError(
        f"GNU Radio broker did not confirm scenario {scenario}: {latest}"
    )


def _collect_for_duration(
    duration_seconds: float,
    sample_interval_seconds: float,
    *,
    memory_threshold: float,
) -> int:
    collector = Virtual5GKpiCollector(command_timeout_seconds=5.0)
    deadline = time.monotonic() + duration_seconds
    next_sample = time.monotonic()
    samples = 0
    while time.monotonic() < deadline:
        assert_memory_headroom(
            memory_threshold,
            "fault campaign sampling",
            announce=False,
        )
        now = time.monotonic()
        if now >= next_sample:
            snapshot = collector.collect()
            persist_snapshot(snapshot)
            samples += 1
            print(
                f"Collected sample {samples}: quality={snapshot.quality_status} "
                f"score={snapshot.quality_score} memory={memory_percent():.1f}%"
            )
            next_sample = now + sample_interval_seconds
        time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run auditable GNU Radio fault scenarios, collect KPI, align labels, "
            "and evaluate a transparent virtual-lab detector."
        )
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=tuple(SCENARIO_SPECS),
        default=list(SCENARIO_SPECS),
    )
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--sample-interval-seconds", type=float, default=10.0)
    parser.add_argument("--transition-guard-seconds", type=float, default=3.0)
    parser.add_argument("--memory-stop-percent", type=float, default=93.0)
    parser.add_argument(
        "--lab-root",
        type=Path,
        default=Path(os.getenv("AI5G_5G_LAB_ROOT", DEFAULT_LAB_ROOT)),
    )
    parser.add_argument("--start-lab", action="store_true")
    parser.add_argument(
        "--keep-lab-running",
        action="store_true",
        help="Opt in to leaving the heavy 5G containers running after the campaign.",
    )
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    if args.sample_interval_seconds <= 0:
        parser.error("--sample-interval-seconds must be positive")
    if not 50.0 <= args.memory_stop_percent <= 94.0:
        parser.error("--memory-stop-percent must be between 50 and 94")
    return args


def main() -> int:
    args = parse_args()
    lab_root = args.lab_root.resolve()
    if not (lab_root / "gnuradio_zmq.yaml").exists():
        raise FileNotFoundError(f"Invalid virtual 5G lab root: {lab_root}")

    memory_guard_triggered = False
    current_experiment: dict[str, object] | None = None
    try:
        assert_memory_headroom(args.memory_stop_percent, "campaign preflight")
        if args.start_lab:
            _start_lab(lab_root)
        running = _running_containers(lab_root)
        missing = sorted(REQUIRED_RADIO_CONTAINERS - running)
        if missing:
            raise RuntimeError(
                "Start the low-memory srsRAN/GNU Radio lab first; missing: "
                + ", ".join(missing)
            )

        for scenario in args.scenarios:
            spec = SCENARIO_SPECS[scenario]
            parameters = dict(spec["defaults"])
            broker_status = _activate_scenario(
                lab_root,
                scenario,
                parameters,
                memory_threshold=args.memory_stop_percent,
            )
            current_experiment = create_experiment(
                scenario,
                parameters=broker_status.get("parameters", parameters),
                started_at=str(broker_status.get("started_at") or "") or None,
            )
            mark_experiment_active(current_experiment)
            print(
                f"Running {scenario} ({spec['label_zh']}) as "
                f"{current_experiment['experiment_id']}"
            )
            _collect_for_duration(
                args.duration_seconds,
                args.sample_interval_seconds,
                memory_threshold=args.memory_stop_percent,
            )
            finish_experiment(current_experiment, status="completed")
            current_experiment = None

        _activate_scenario(
            lab_root,
            "normal",
            {},
            memory_threshold=args.memory_stop_percent,
        )
        aligned = align_kpi_files(
            OUTPUT_PATH,
            experiment_path=EXPERIMENT_LOG_PATH,
            output_path=LABELED_KPI_PATH,
            transition_guard_seconds=args.transition_guard_seconds,
        )
        evaluation = evaluate_virtual_lab_file(LABELED_KPI_PATH)
        print(f"Aligned labeled KPI rows: {len(aligned)}")
        print(json.dumps(evaluation, ensure_ascii=False, indent=2))
        return 0
    except MemoryGuardStop as error:
        memory_guard_triggered = True
        if current_experiment is not None:
            finish_experiment(current_experiment, status="memory_guard_stop")
            current_experiment = None
        print(str(error), file=sys.stderr)
        return 3
    except Exception:
        if current_experiment is not None:
            finish_experiment(current_experiment, status="failed")
            current_experiment = None
        raise
    finally:
        if memory_guard_triggered or not args.keep_lab_running:
            _stop_lab(lab_root)


if __name__ == "__main__":
    raise SystemExit(main())
