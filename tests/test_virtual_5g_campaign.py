from types import SimpleNamespace
import base64
import json

import pytest

from scripts import run_virtual_5g_fault_campaign as campaign


def test_run_plan_repeats_normal_once_and_faults_per_severity() -> None:
    plan = campaign.build_run_plan(
        ["normal", "weak_coverage"],
        ["low", "medium", "high"],
        repetitions=2,
    )

    assert plan == [
        (1, "normal", "baseline"),
        (1, "weak_coverage", "low"),
        (1, "weak_coverage", "medium"),
        (1, "weak_coverage", "high"),
        (2, "normal", "baseline"),
        (2, "weak_coverage", "low"),
        (2, "weak_coverage", "medium"),
        (2, "weak_coverage", "high"),
    ]


def test_memory_guard_checks_percent_and_available_memory(monkeypatch) -> None:
    monkeypatch.setattr(
        campaign.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=89.0, available=2.0 * 1024**3),
    )
    assert campaign.assert_memory_headroom(
        90.0,
        "test",
        minimum_available_gb=1.25,
        announce=False,
    ) == (89.0, 2.0)

    monkeypatch.setattr(
        campaign.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=90.0, available=2.0 * 1024**3),
    )
    with pytest.raises(campaign.MemoryGuardStop):
        campaign.assert_memory_headroom(
            90.0,
            "percent guard",
            minimum_available_gb=1.25,
            announce=False,
        )

    monkeypatch.setattr(
        campaign.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=80.0, available=1.0 * 1024**3),
    )
    with pytest.raises(campaign.MemoryGuardStop):
        campaign.assert_memory_headroom(
            90.0,
            "available guard",
            minimum_available_gb=1.25,
            announce=False,
        )


def test_emergency_release_prioritizes_wsl_shutdown(monkeypatch, tmp_path) -> None:
    calls: list[tuple[list[str], float]] = []

    def fake_run(args, *, cwd, timeout, check):
        calls.append((list(args), timeout))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(campaign, "_run", fake_run)

    campaign._emergency_release_memory(tmp_path)

    assert calls == [
        (["wsl.exe", "--shutdown"], 12),
        (["docker", "desktop", "stop"], 20),
        (["wsl.exe", "--shutdown"], 12),
    ]


def test_activate_scenario_hot_switches_without_recreating_container(
    monkeypatch, tmp_path
) -> None:
    calls: list[list[str]] = []
    request_id = "fixed-request"

    def fake_run(args, *, cwd, timeout, check=True, env=None):
        command = list(args)
        calls.append(command)
        if command[:4] == ["docker", "exec", "gnuradio_zmq", "cat"]:
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "state": "running",
                        "scenario": "high_noise",
                        "control_request_id": request_id,
                    }
                ),
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(campaign, "_run", fake_run)
    monkeypatch.setattr(campaign.uuid, "uuid4", lambda: SimpleNamespace(hex=request_id))
    monkeypatch.setattr(
        campaign, "assert_memory_headroom", lambda *args, **kwargs: (70.0, 4.0)
    )

    status = campaign._activate_scenario(
        tmp_path,
        "high_noise",
        {"noise_amplitude": 0.02},
        memory_threshold=90.0,
        minimum_available_gb=1.25,
    )

    control_command = calls[0]
    payload = json.loads(base64.b64decode(control_command[-1]).decode("utf-8"))
    assert payload["scenario"] == "high_noise"
    assert payload["parameters"] == {"noise_amplitude": 0.02}
    assert status["control_request_id"] == request_id
    assert not any("--force-recreate" in command for command in calls)
