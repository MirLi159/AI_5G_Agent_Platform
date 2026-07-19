import csv
import json
import subprocess
from pathlib import Path
from typing import Sequence

from src.virtual_5g_adapter import (
    CORE_CONTAINERS,
    EXPECTED_CONTAINERS,
    PROMETHEUS_QUERIES,
    REQUIRED_PROMETHEUS_JOBS,
    SRSRAN_ACCESS_CONTAINERS,
    Virtual5GKpiCollector,
    persist_snapshot,
)


class FakePrometheus:
    def __init__(
        self,
        *,
        overrides: dict[str, float | None] | None = None,
        healthy_jobs: set[str] | None = None,
    ) -> None:
        self.values = {query: 1.0 for query in PROMETHEUS_QUERIES.values()}
        for field, value in (overrides or {}).items():
            self.values[PROMETHEUS_QUERIES[field]] = value
        self.healthy_jobs = (
            set(REQUIRED_PROMETHEUS_JOBS)
            if healthy_jobs is None
            else healthy_jobs
        )

    def query_scalar(self, query: str) -> float | None:
        return self.values[query]

    def healthy_target_jobs(self) -> set[str]:
        return self.healthy_jobs


def _result(
    args: Sequence[str],
    *,
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        list(args),
        returncode,
        stdout=stdout,
        stderr=stderr,
    )


def healthy_runner(
    args: Sequence[str], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    del timeout_seconds
    command = list(args)
    if command[:3] == ["docker", "ps", "--format"]:
        return _result(command, stdout="\n".join(EXPECTED_CONTAINERS))
    if command[:3] == ["docker", "logs", "--tail"]:
        container = command[-1]
        if container == "nr_gnb":
            return _result(
                command,
                stderr="NG Setup procedure is successful\n",
            )
        return _result(
            command,
            stderr=(
                "Initial Registration is successful\n"
                "PDU Session establishment is successful PSI[1]\n"
            ),
        )
    if command[:4] == ["docker", "exec", "nr_ue", "ip"]:
        return _result(
            command,
            stdout="3: uesimtun0 inet 192.168.100.2/32 scope global uesimtun0\n",
        )
    if command[:4] == ["docker", "exec", "nr_ue", "cat"]:
        return _result(command, stdout="2048\n4096\n20\n30\n")
    if command[:4] == ["docker", "exec", "nr_ue", "ping"]:
        destination = command[-1]
        average = "0.800" if destination == "192.168.100.1" else "20.000"
        return _result(
            command,
            stdout=(
                "3 packets transmitted, 3 received, 0% packet loss\n"
                f"rtt min/avg/max/mdev = 0.500/{average}/21.000/0.100 ms\n"
            ),
        )
    raise AssertionError(f"Unexpected command: {command}")


def test_collector_combines_control_and_user_plane_evidence() -> None:
    collector = Virtual5GKpiCollector(
        runner=healthy_runner,
        prometheus_client=FakePrometheus(
            overrides={
                "n3_in_packet_count": 12.0,
                "n3_out_packet_count": 18.0,
            }
        ),
    )

    snapshot = collector.collect()

    assert snapshot.quality_status == "healthy"
    assert snapshot.quality_score == 100
    assert snapshot.running_container_count == len(EXPECTED_CONTAINERS)
    assert snapshot.gnb_count == 1
    assert snapshot.ran_ue_count == 1
    assert snapshot.ue_ipv4 == "192.168.100.2"
    assert snapshot.ue_tunnel_tx_packets == 30
    assert snapshot.gateway_ping_loss_pct == 0
    assert snapshot.gateway_ping_average_ms == 0.8
    assert snapshot.measurement_type == "runtime_observation"
    assert not snapshot.warnings


def test_zero_exporter_counter_is_reported_as_a_quality_warning() -> None:
    collector = Virtual5GKpiCollector(
        runner=healthy_runner,
        prometheus_client=FakePrometheus(
            overrides={
                "n3_in_packet_count": 0.0,
                "n3_out_packet_count": 0.0,
            }
        ),
    )

    snapshot = collector.collect()

    assert snapshot.quality_score == 100
    assert snapshot.quality_status == "warning"
    assert any("N3 exporter counters are zero" in item for item in snapshot.warnings)
    assert snapshot.upf_session_count == 1
    assert snapshot.ue_log_pdu_session is True


def test_persist_snapshot_appends_csv_and_writes_latest_json(
    tmp_path: Path,
) -> None:
    collector = Virtual5GKpiCollector(
        runner=healthy_runner,
        prometheus_client=FakePrometheus(
            overrides={
                "n3_in_packet_count": 12.0,
                "n3_out_packet_count": 18.0,
            }
        ),
    )
    snapshot = collector.collect()
    csv_path = tmp_path / "virtual_kpi.csv"
    summary_path = tmp_path / "virtual_kpi.json"

    persist_snapshot(snapshot, csv_path=csv_path, summary_path=summary_path)
    persist_snapshot(snapshot, csv_path=csv_path, summary_path=summary_path)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert len(rows) == 2
    assert json.loads(rows[0]["warnings"]) == []
    assert summary["schema_version"] == "1.0"
    assert summary["latest"]["ue_ipv4"] == "192.168.100.2"


def test_stopped_docker_is_a_degraded_snapshot_not_an_exception() -> None:
    def stopped_runner(
        args: Sequence[str], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        return _result(args, stderr="Docker Desktop is paused", returncode=1)

    snapshot = Virtual5GKpiCollector(
        runner=stopped_runner,
        prometheus_client=FakePrometheus(healthy_jobs=set()),
    ).collect()

    assert snapshot.quality_status == "error"
    assert snapshot.running_container_count == 0
    assert snapshot.ue_ipv4 is None
    assert any("Docker container inventory failed" in item for item in snapshot.warnings)


def test_collector_supports_low_memory_srsran_gnuradio_profile() -> None:
    srs_core = tuple(name for name in CORE_CONTAINERS if name != "metrics")

    class PrometheusMustNotBeCalled:
        def query_scalar(self, query: str) -> float | None:
            raise AssertionError(f"Unexpected Prometheus query: {query}")

        def healthy_target_jobs(self) -> set[str]:
            raise AssertionError("Prometheus health must not be queried")

    def srs_runner(
        args: Sequence[str], timeout_seconds: float
    ) -> subprocess.CompletedProcess[str]:
        del timeout_seconds
        command = list(args)
        if command[:3] == ["docker", "ps", "--format"]:
            return _result(
                command,
                stdout="\n".join((*srs_core, *SRSRAN_ACCESS_CONTAINERS)),
            )
        if command[:3] == ["docker", "logs", "--tail"]:
            container = command[-1]
            if container == "srsgnb_zmq_gr":
                return _result(command, stderr="==== gNB started ===\n")
            return _result(
                command,
                stderr="PDU Session Establishment successful\n",
            )
        if command[:4] == ["docker", "exec", "srsue_5g_zmq_gr", "ip"]:
            return _result(
                command,
                stdout="3: tun_srsue inet 192.168.100.2/24 scope global tun_srsue\n",
            )
        if command[:4] == ["docker", "exec", "srsue_5g_zmq_gr", "cat"]:
            return _result(command, stdout="2048\n4096\n20\n30\n")
        if command[:4] == ["docker", "exec", "srsue_5g_zmq_gr", "ping"]:
            return _result(
                command,
                stdout=(
                    "3 packets transmitted, 3 received, 0% packet loss\n"
                    "rtt min/avg/max/mdev = 0.500/0.800/1.000/0.100 ms\n"
                ),
            )
        if command[:4] == ["docker", "exec", "gnuradio_zmq", "cat"]:
            return _result(
                command,
                stdout=json.dumps({"state": "running", "scenario": "normal"}),
            )
        raise AssertionError(f"Unexpected command: {command}")

    snapshot = Virtual5GKpiCollector(
        runner=srs_runner,
        prometheus_client=PrometheusMustNotBeCalled(),
    ).collect()

    assert snapshot.source_system == "Open5GS + srsRAN + GNU Radio"
    assert snapshot.quality_score == 100
    assert snapshot.quality_status == "warning"
    assert snapshot.expected_container_count == len(srs_core) + 3
    assert snapshot.ue_ipv4 == "192.168.100.2"
    assert snapshot.gnb_log_connected is True
    assert snapshot.ue_log_registered is True
    assert snapshot.ue_log_pdu_session is True
    assert any("intentionally disabled" in item for item in snapshot.warnings)
