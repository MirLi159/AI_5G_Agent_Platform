from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Mapping, Sequence

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.virtual_5g_adapter import OUTPUT_PATH, Virtual5GKpiCollector, persist_snapshot
from src.virtual_5g_experiments import (
    ALIGNMENT_QC_PATH,
    EVALUATION_PATH,
    EXPERIMENT_LOG_PATH,
    LABELED_KPI_PATH,
    PREDICTION_PATH,
    SCENARIO_SPECS,
    align_kpi_files,
    create_experiment,
    evaluate_virtual_lab_file,
    finish_experiment,
    mark_experiment_active,
    recover_stale_active_experiment,
    resolve_scenario_parameters,
)


DEFAULT_LAB_ROOT = Path(r"D:\5G_Lab\open5gs")
REQUIRED_RADIO_CONTAINERS = {
    "srsgnb_zmq_gr",
    "srsue_5g_zmq_gr",
    "gnuradio_zmq",
}


def _campaign_artifact_path(root: Path, campaign_id: str, suffix: str) -> Path:
    """Keep each campaign's prediction/report artifacts separate and auditable."""
    safe_id = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in campaign_id
    )
    return root / "campaigns" / f"{safe_id}{suffix}"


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


def memory_snapshot() -> tuple[float, float]:
    memory = psutil.virtual_memory()
    return float(memory.percent), float(memory.available / 1024**3)


def trim_idle_desktop_working_sets() -> int:
    """Ask Windows to page out idle desktop-app pages without closing apps."""
    if os.name != "nt":
        return 0
    import ctypes

    process_query_information = 0x0400
    process_set_quota = 0x0100
    target_names = {
        "chatgpt.exe",
        "chrome.exe",
        "msedge.exe",
        "telegram.exe",
        "explorer.exe",
        "taskmgr.exe",
    }
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    trimmed = 0
    for process in psutil.process_iter(["pid", "name"]):
        if str(process.info.get("name") or "").lower() not in target_names:
            continue
        handle = kernel32.OpenProcess(
            process_query_information | process_set_quota,
            False,
            int(process.info["pid"]),
        )
        if not handle:
            continue
        try:
            if psapi.EmptyWorkingSet(handle):
                trimmed += 1
        finally:
            kernel32.CloseHandle(handle)
    return trimmed


def assert_memory_headroom(
    threshold: float,
    stage: str,
    *,
    minimum_available_gb: float = 1.5,
    announce: bool = True,
) -> tuple[float, float]:
    load, available_gb = memory_snapshot()
    if announce or load >= threshold or available_gb <= minimum_available_gb:
        print(
            f"Memory at {stage}: {load:.1f}%, available={available_gb:.2f} GiB "
            f"(limits: {threshold:.1f}% / {minimum_available_gb:.2f} GiB)"
        )
    if load >= threshold or available_gb <= minimum_available_gb:
        raise MemoryGuardStop(
            f"Host memory guard stopped {stage}: {load:.1f}% used, "
            f"{available_gb:.2f} GiB available."
        )
    return load, available_gb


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


def _docker_ready(lab_root: Path) -> bool:
    result = _run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        cwd=lab_root,
        timeout=10,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def _stop_docker_desktop(lab_root: Path) -> None:
    if _docker_ready(lab_root):
        _stop_lab(lab_root)
    try:
        _run(
            ["docker", "desktop", "stop"],
            cwd=lab_root,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        _run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                (
                    "Get-Process -Name 'Docker Desktop','com.docker.backend' "
                    "-ErrorAction SilentlyContinue | Stop-Process -Force"
                ),
            ],
            cwd=lab_root,
            timeout=15,
            check=False,
        )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and _docker_ready(lab_root):
        time.sleep(0.5)
    try:
        _run(["wsl.exe", "--shutdown"], cwd=lab_root, timeout=20, check=False)
    except subprocess.TimeoutExpired:
        pass


def _emergency_release_memory(lab_root: Path) -> None:
    """Release the WSL VM first when host memory has crossed the guard."""
    commands = (
        (["wsl.exe", "--shutdown"], 12),
        (["docker", "desktop", "stop"], 20),
        (["wsl.exe", "--shutdown"], 12),
    )
    for command, timeout in commands:
        try:
            _run(command, cwd=lab_root, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired):
            continue


def _finalize_campaign_outputs(
    campaign_id: str,
    *,
    transition_guard_seconds: float,
    publish_latest: bool = False,
) -> dict[str, object] | None:
    """Align all persisted rows and write a report scoped to one campaign.

    This is intentionally independent of the radio containers. It can therefore
    run after a memory-guard stop and never treats an incomplete interval as a
    labeled sample.
    """
    aligned = align_kpi_files(
        OUTPUT_PATH,
        experiment_path=EXPERIMENT_LOG_PATH,
        output_path=LABELED_KPI_PATH,
        alignment_report_path=ALIGNMENT_QC_PATH,
        transition_guard_seconds=transition_guard_seconds,
    )
    report_path = _campaign_artifact_path(
        PROJECT_ROOT / "reports", campaign_id, ".json"
    )
    prediction_path = _campaign_artifact_path(
        PROJECT_ROOT / "data" / "processed", campaign_id, "_predictions.csv"
    )
    evaluation = evaluate_virtual_lab_file(
        LABELED_KPI_PATH,
        prediction_path=prediction_path,
        report_path=report_path,
        alignment_report_path=ALIGNMENT_QC_PATH,
        campaign_id=campaign_id,
    )
    if publish_latest:
        # The app reads these stable paths; the campaign-specific copies remain
        # the audit trail for reproducibility.
        import shutil

        shutil.copyfile(prediction_path, PREDICTION_PATH)
        shutil.copyfile(report_path, EVALUATION_PATH)
    print(
        f"Finalized campaign {campaign_id}: aligned={len(aligned)}, "
        f"evaluated={evaluation.get('evaluation_scope', {}).get('evaluated_rows', 0)}"
    )
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))
    return evaluation


def _terminate_process(process: subprocess.Popen[object]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _ensure_docker_desktop(
    lab_root: Path,
    *,
    memory_threshold: float,
    minimum_available_gb: float,
    start_memory_threshold: float,
) -> bool:
    if _docker_ready(lab_root):
        stable_deadline = time.monotonic() + 6.0
        while time.monotonic() < stable_deadline:
            assert_memory_headroom(
                memory_threshold,
                "existing Docker engine stabilization",
                minimum_available_gb=minimum_available_gb,
                announce=False,
            )
            if not _docker_ready(lab_root):
                _stop_docker_desktop(lab_root)
                break
            time.sleep(0.5)
        else:
            return False
    assert_memory_headroom(
        start_memory_threshold,
        "Docker Desktop preflight",
        minimum_available_gb=max(3.0, minimum_available_gb),
    )
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = subprocess.Popen(
        ["docker", "desktop", "start"],
        cwd=lab_root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    try:
        while process.poll() is None:
            assert_memory_headroom(
                memory_threshold,
                "Docker Desktop startup",
                minimum_available_gb=minimum_available_gb,
                announce=False,
            )
            time.sleep(0.5)
        if process.returncode:
            raise RuntimeError(f"Docker Desktop start failed with exit code {process.returncode}")

        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            assert_memory_headroom(
                memory_threshold,
                "Docker engine readiness",
                minimum_available_gb=minimum_available_gb,
                announce=False,
            )
            if _docker_ready(lab_root):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("Docker Desktop did not become ready within 60 seconds")

        stabilization_deadline = time.monotonic() + 8.0
        while time.monotonic() < stabilization_deadline:
            assert_memory_headroom(
                memory_threshold,
                "Docker Desktop stabilization",
                minimum_available_gb=minimum_available_gb,
                announce=False,
            )
            if not _docker_ready(lab_root):
                raise RuntimeError(
                    "Docker engine became unavailable during stabilization"
                )
            time.sleep(0.5)
        return True
    except Exception:
        _terminate_process(process)
        _emergency_release_memory(lab_root)
        raise


def _start_lab(
    lab_root: Path,
    *,
    memory_threshold: float,
    minimum_available_gb: float,
) -> None:
    start_script = lab_root / "start-srsran-gnuradio-lowmem.ps1"
    runtime_dir = PROJECT_ROOT / "data" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    log_path = runtime_dir / "virtual_5g_startup.log"
    environment = os.environ.copy()
    environment["AI5G_MEMORY_STOP_THRESHOLD"] = str(memory_threshold)
    environment["AI5G_MINIMUM_AVAILABLE_GB"] = str(minimum_available_gb)
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(start_script),
            ],
            cwd=lab_root,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        try:
            while process.poll() is None:
                assert_memory_headroom(
                    memory_threshold,
                    "Open5GS/srsRAN/GNU Radio startup",
                    minimum_available_gb=minimum_available_gb,
                    announce=False,
                )
                time.sleep(0.5)
        except Exception:
            _terminate_process(process)
            _emergency_release_memory(lab_root)
            raise
    if process.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(
            "Virtual 5G lab startup failed; see "
            f"{log_path}. Tail: {' | '.join(tail)}"
        )


def _activate_scenario(
    lab_root: Path,
    scenario: str,
    parameters: Mapping[str, object],
    *,
    memory_threshold: float,
    minimum_available_gb: float,
) -> dict[str, object]:
    assert_memory_headroom(
        memory_threshold,
        f"before {scenario} activation",
        minimum_available_gb=minimum_available_gb,
    )
    request_id = uuid.uuid4().hex
    control_payload = json.dumps(
        {
            "request_id": request_id,
            "scenario": scenario,
            "parameters": dict(parameters),
            "requested_at": time.time(),
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    encoded_payload = base64.b64encode(control_payload).decode("ascii")
    _run(
        [
            "docker",
            "exec",
            "gnuradio_zmq",
            "python3",
            "-c",
            (
                "import base64,pathlib,sys;"
                "p=pathlib.Path('/run/ai5g/control.json');"
                "t=p.with_suffix('.tmp');"
                "t.write_bytes(base64.b64decode(sys.argv[1]));"
                "t.replace(p)"
            ),
            encoded_payload,
        ],
        cwd=lab_root,
        timeout=10,
    )

    deadline = time.monotonic() + 20.0
    latest: dict[str, object] = {}
    while time.monotonic() < deadline:
        assert_memory_headroom(
            memory_threshold,
            f"{scenario} broker readiness",
            minimum_available_gb=minimum_available_gb,
        )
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
        if (
            latest.get("state") == "running"
            and latest.get("scenario") == scenario
            and latest.get("control_request_id") == request_id
        ):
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
    minimum_available_gb: float,
) -> int:
    collector = Virtual5GKpiCollector(
        command_timeout_seconds=4.0,
        ping_count=1,
        ping_wait_seconds=1,
        collect_internet_ping=False,
    )
    deadline = time.monotonic() + duration_seconds
    next_sample = time.monotonic()
    samples = 0
    while time.monotonic() < deadline:
        assert_memory_headroom(
            memory_threshold,
            "fault campaign sampling",
            minimum_available_gb=minimum_available_gb,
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


def build_run_plan(
    scenarios: Sequence[str],
    severities: Sequence[str],
    repetitions: int,
) -> list[tuple[int, str, str]]:
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    plan: list[tuple[int, str, str]] = []
    for repetition in range(1, repetitions + 1):
        for scenario in scenarios:
            if scenario == "normal":
                plan.append((repetition, scenario, "baseline"))
                continue
            for severity in severities:
                resolve_scenario_parameters(scenario, severity)
                plan.append((repetition, scenario, severity))
    return plan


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
    parser.add_argument(
        "--severities",
        nargs="+",
        choices=("low", "medium", "high"),
        default=["medium"],
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--campaign-id", default=None)
    parser.add_argument("--memory-stop-percent", type=float, default=88.0)
    parser.add_argument("--minimum-available-gb", type=float, default=1.5)
    parser.add_argument("--docker-start-max-memory-percent", type=float, default=78.0)
    parser.add_argument(
        "--lab-root",
        type=Path,
        default=Path(os.getenv("AI5G_5G_LAB_ROOT", DEFAULT_LAB_ROOT)),
    )
    parser.add_argument("--start-lab", action="store_true")
    parser.add_argument(
        "--trim-idle-working-sets",
        action="store_true",
        help=(
            "Before Docker startup, ask Windows to page out idle desktop-app "
            "working sets without closing those applications."
        ),
    )
    parser.add_argument(
        "--keep-lab-running",
        action="store_true",
        help="Opt in to leaving the heavy 5G containers running after the campaign.",
    )
    parser.add_argument(
        "--keep-docker-running",
        action="store_true",
        help="Keep Docker Desktop running only when this script started it.",
    )
    args = parser.parse_args()
    if args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")
    if args.sample_interval_seconds <= 0:
        parser.error("--sample-interval-seconds must be positive")
    if not 1 <= args.repetitions <= 20:
        parser.error("--repetitions must be between 1 and 20")
    if not 50.0 <= args.memory_stop_percent <= 92.0:
        parser.error("--memory-stop-percent must be between 50 and 92")
    if not 0.5 <= args.minimum_available_gb <= 8.0:
        parser.error("--minimum-available-gb must be between 0.5 and 8")
    if not 50.0 <= args.docker_start_max_memory_percent <= 85.0:
        parser.error("--docker-start-max-memory-percent must be between 50 and 85")
    if args.docker_start_max_memory_percent >= args.memory_stop_percent:
        parser.error("Docker start threshold must be below the runtime stop threshold")
    return args


def main() -> int:
    args = parse_args()
    lab_root = args.lab_root.resolve()
    if not (lab_root / "gnuradio_zmq.yaml").exists():
        raise FileNotFoundError(f"Invalid virtual 5G lab root: {lab_root}")

    memory_guard_triggered = False
    docker_started_by_runner = False
    current_experiment: dict[str, object] | None = None
    campaign_id = args.campaign_id or f"campaign-{uuid.uuid4().hex[:12]}"
    try:
        recovered = recover_stale_active_experiment()
        if recovered is not None:
            print(f"Recovered stale experiment state: {recovered.get('experiment_id', 'unknown')}")
        if args.trim_idle_working_sets:
            before_load, before_available = memory_snapshot()
            trimmed = trim_idle_desktop_working_sets()
            time.sleep(1.0)
            after_load, after_available = memory_snapshot()
            print(
                f"Trimmed {trimmed} idle desktop working sets: "
                f"memory {before_load:.1f}%/{before_available:.2f} GiB -> "
                f"{after_load:.1f}%/{after_available:.2f} GiB"
            )
        assert_memory_headroom(
            args.memory_stop_percent,
            "campaign preflight",
            minimum_available_gb=args.minimum_available_gb,
        )
        if args.start_lab:
            docker_started_by_runner = _ensure_docker_desktop(
                lab_root,
                memory_threshold=args.memory_stop_percent,
                minimum_available_gb=args.minimum_available_gb,
                start_memory_threshold=args.docker_start_max_memory_percent,
            )
            _start_lab(
                lab_root,
                memory_threshold=args.memory_stop_percent,
                minimum_available_gb=args.minimum_available_gb,
            )
        running = _running_containers(lab_root)
        missing = sorted(REQUIRED_RADIO_CONTAINERS - running)
        if missing:
            raise RuntimeError(
                "Start the low-memory srsRAN/GNU Radio lab first; missing: "
                + ", ".join(missing)
            )

        run_plan = build_run_plan(args.scenarios, args.severities, args.repetitions)
        print(f"Campaign {campaign_id}: {len(run_plan)} controlled experiment runs")
        for repetition, scenario, severity in run_plan:
            spec = SCENARIO_SPECS[scenario]
            parameters = resolve_scenario_parameters(scenario, severity)
            broker_status = _activate_scenario(
                lab_root,
                scenario,
                parameters,
                memory_threshold=args.memory_stop_percent,
                minimum_available_gb=args.minimum_available_gb,
            )
            current_experiment = create_experiment(
                scenario,
                parameters=broker_status.get("parameters", parameters),
                started_at=str(broker_status.get("started_at") or "") or None,
                campaign_id=campaign_id,
                repetition=repetition,
                severity=severity,
            )
            mark_experiment_active(current_experiment)
            print(
                f"Running {scenario}/{severity} repetition={repetition} "
                f"({spec['label_zh']}) as "
                f"{current_experiment['experiment_id']}"
            )
            _collect_for_duration(
                args.duration_seconds,
                args.sample_interval_seconds,
                memory_threshold=args.memory_stop_percent,
                minimum_available_gb=args.minimum_available_gb,
            )
            finish_experiment(current_experiment, status="completed")
            current_experiment = None

        _activate_scenario(
            lab_root,
            "normal",
            {},
            memory_threshold=args.memory_stop_percent,
            minimum_available_gb=args.minimum_available_gb,
        )
        _finalize_campaign_outputs(
            campaign_id,
            transition_guard_seconds=args.transition_guard_seconds,
            publish_latest=True,
        )
        return 0
    except MemoryGuardStop as error:
        memory_guard_triggered = True
        if current_experiment is not None:
            finish_experiment(current_experiment, status="memory_guard_stop")
            current_experiment = None
        print(str(error), file=sys.stderr)
        try:
            _finalize_campaign_outputs(
                campaign_id,
                transition_guard_seconds=args.transition_guard_seconds,
            )
        except (FileNotFoundError, ValueError, OSError) as finalize_error:
            print(
                f"Partial campaign finalization skipped: {finalize_error}",
                file=sys.stderr,
            )
        return 3
    except Exception:
        if current_experiment is not None:
            finish_experiment(current_experiment, status="failed")
            current_experiment = None
        try:
            _finalize_campaign_outputs(
                campaign_id,
                transition_guard_seconds=args.transition_guard_seconds,
            )
        except (FileNotFoundError, ValueError, OSError):
            pass
        raise
    finally:
        if memory_guard_triggered:
            _emergency_release_memory(lab_root)
        elif not args.keep_lab_running:
            _stop_lab(lab_root)
        if not memory_guard_triggered and (
            docker_started_by_runner
            and not args.keep_docker_running
            and not args.keep_lab_running
        ):
            _stop_docker_desktop(lab_root)


if __name__ == "__main__":
    raise SystemExit(main())
