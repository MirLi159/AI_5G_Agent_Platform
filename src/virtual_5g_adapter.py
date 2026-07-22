from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import requests
from websockets.exceptions import WebSocketException

from src.srsran_metrics import (
    SrsRanMetricsClient,
    SrsRanPhyMetrics,
    merge_phy_metrics,
    read_srsue_metrics_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "virtual_5g_kpi.csv"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "virtual_5g_kpi_summary.json"

CORE_CONTAINERS = (
    "mongo",
    "nrf",
    "scp",
    "udr",
    "ausf",
    "udm",
    "pcf",
    "bsf",
    "amf",
    "smf",
    "upf",
    "metrics",
)
OPTIONAL_CONTAINERS = ("nssf", "webui", "grafana")
ACCESS_CONTAINERS = ("nr_gnb", "nr_ue")
SRSRAN_ACCESS_CONTAINERS = (
    "srsgnb_zmq_gr",
    "srsue_5g_zmq_gr",
    "gnuradio_zmq",
)
EXPECTED_CONTAINERS = CORE_CONTAINERS + ACCESS_CONTAINERS
REQUIRED_PROMETHEUS_JOBS = ("amf", "smf", "pcf", "upf")

PROMETHEUS_QUERIES = {
    "gnb_count": 'sum(gnb{job="amf"})',
    "ran_ue_count": 'sum(ran_ue{job="amf"})',
    "amf_session_count": 'sum(amf_session{job="amf"})',
    "registered_subscriber_count": (
        'sum(fivegs_amffunction_rm_registeredsubnbr{job="amf"})'
    ),
    "smf_session_count": 'sum(fivegs_smffunction_sm_sessionnbr{job="smf"})',
    "upf_session_count": 'sum(fivegs_upffunction_upf_sessionnbr{job="upf"})',
    "qos_flow_count": 'sum(fivegs_upffunction_upf_qosflows{job="upf"})',
    "pfcp_session_count": 'sum(pfcp_sessions_active{job="smf"})',
    "n3_in_packet_count": 'sum(fivegs_ep_n3_gtp_indatapktn3upf{job="upf"})',
    "n3_out_packet_count": 'sum(fivegs_ep_n3_gtp_outdatapktn3upf{job="upf"})',
}

ANSI_ESCAPE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
IPV4_PATTERN = re.compile(r"\binet\s+(\d{1,3}(?:\.\d{1,3}){3})/")
PACKET_LOSS_PATTERN = re.compile(r"(\d+(?:\.\d+)?)%\s+packet loss")
RTT_PATTERN = re.compile(
    r"(?:round-trip|rtt)[^=]*=\s*"
    r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)/"
)

CommandRunner = Callable[
    [Sequence[str], float], subprocess.CompletedProcess[str]
]


@dataclass(frozen=True)
class PingResult:
    loss_pct: float | None
    average_ms: float | None


@dataclass(frozen=True)
class Virtual5GKpiSnapshot:
    timestamp: str
    source_system: str
    environment: str
    measurement_type: str
    scientific_scope: str
    quality_status: str
    quality_score: int
    running_container_count: int
    expected_container_count: int
    core_running_count: int
    core_expected_count: int
    prometheus_targets_up: int
    prometheus_targets_expected: int
    gnb_count: int | None
    ran_ue_count: int | None
    amf_session_count: int | None
    registered_subscriber_count: int | None
    smf_session_count: int | None
    upf_session_count: int | None
    qos_flow_count: int | None
    pfcp_session_count: int | None
    n3_in_packet_count: int | None
    n3_out_packet_count: int | None
    gnb_log_connected: bool
    ue_log_registered: bool
    ue_log_pdu_session: bool
    ue_ipv4: str | None
    ue_tunnel_rx_bytes: int | None
    ue_tunnel_tx_bytes: int | None
    ue_tunnel_rx_packets: int | None
    ue_tunnel_tx_packets: int | None
    gateway_ping_loss_pct: float | None
    gateway_ping_average_ms: float | None
    internet_ping_loss_pct: float | None
    internet_ping_average_ms: float | None
    phy_metrics_available: bool
    phy_metrics_timestamp: str | None
    phy_ue_count: int
    cqi: float | None
    rank_indicator: float | None
    dl_mcs: float | None
    ul_mcs: float | None
    pusch_snr_db: float | None
    pusch_rsrp_db: float | None
    ue_rsrp_raw: float | None
    ue_rsrp_dbm: float | None
    ue_sinr_db: float | None
    dl_bitrate_bps: float | None
    ul_bitrate_bps: float | None
    dl_ok_packets: int | None
    dl_nok_packets: int | None
    ul_ok_packets: int | None
    ul_nok_packets: int | None
    dl_bler: float | None
    ul_bler: float | None
    phy_traffic_observed: bool
    warnings: tuple[str, ...]
    evidence_sources: tuple[str, ...]
    metric_provenance: dict[str, str]

    def model_dump(self) -> dict:
        return asdict(self)


def _default_runner(
    args: Sequence[str], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(
        list(args),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
        creationflags=creation_flags,
    )


def _combined_output(result: subprocess.CompletedProcess[str]) -> str:
    return ANSI_ESCAPE.sub("", "\n".join((result.stdout or "", result.stderr or "")))


def _latest_event_is_success(
    log_text: str,
    success_marker: str,
    failure_markers: Sequence[str],
) -> bool:
    success_position = log_text.rfind(success_marker)
    failure_position = max(
        (log_text.rfind(marker) for marker in failure_markers),
        default=-1,
    )
    return success_position >= 0 and success_position > failure_position


def _latest_any_event_is_success(
    log_text: str,
    success_markers: Sequence[str],
    failure_markers: Sequence[str],
) -> bool:
    success_position = max(
        (log_text.rfind(marker) for marker in success_markers),
        default=-1,
    )
    failure_position = max(
        (log_text.rfind(marker) for marker in failure_markers),
        default=-1,
    )
    return success_position >= 0 and success_position > failure_position


def _parse_ping(output: str) -> PingResult:
    loss_match = PACKET_LOSS_PATTERN.search(output)
    rtt_match = RTT_PATTERN.search(output)
    return PingResult(
        loss_pct=float(loss_match.group(1)) if loss_match else None,
        average_ms=float(rtt_match.group(2)) if rtt_match else None,
    )


def _as_count(value: float | None) -> int | None:
    return int(round(value)) if value is not None else None


class PrometheusClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 5.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = session or requests.Session()

    def query_scalar(self, query: str) -> float | None:
        response = self.session.get(
            f"{self.base_url}/api/v1/query",
            params={"query": query},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise ValueError(f"Prometheus query failed: {payload.get('error', 'unknown')}")
        results = payload.get("data", {}).get("result", [])
        if not results:
            return None
        return float(results[0]["value"][1])

    def healthy_target_jobs(self) -> set[str]:
        response = self.session.get(
            f"{self.base_url}/api/v1/targets",
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "success":
            raise ValueError("Prometheus target query failed")
        targets = payload.get("data", {}).get("activeTargets", [])
        return {
            str(target.get("labels", {}).get("job"))
            for target in targets
            if target.get("health") == "up" and target.get("labels", {}).get("job")
        }


class Virtual5GKpiCollector:
    def __init__(
        self,
        *,
        prometheus_url: str | None = None,
        runner: CommandRunner | None = None,
        prometheus_client: PrometheusClient | None = None,
        command_timeout_seconds: float = 10.0,
        ping_count: int = 3,
        ping_wait_seconds: int = 3,
        collect_internet_ping: bool = True,
        srsran_metrics_client: SrsRanMetricsClient | None = None,
        srsran_metrics_url: str | None = None,
        srsue_metrics_csv: str | Path | None = None,
    ) -> None:
        if ping_count <= 0:
            raise ValueError("ping_count must be positive")
        if ping_wait_seconds <= 0:
            raise ValueError("ping_wait_seconds must be positive")
        selected_url = prometheus_url or os.getenv(
            "AI5G_PROMETHEUS_URL", "http://127.0.0.1:9090"
        )
        self.runner = runner or _default_runner
        self.prometheus = prometheus_client or PrometheusClient(selected_url)
        self.command_timeout_seconds = command_timeout_seconds
        self.ping_count = ping_count
        self.ping_wait_seconds = ping_wait_seconds
        self.collect_internet_ping = collect_internet_ping
        metrics_url = srsran_metrics_url or os.getenv(
            "AI5G_SRSRAN_METRICS_WS", "ws://127.0.0.1:8001"
        )
        self.srsran_metrics = srsran_metrics_client or SrsRanMetricsClient(
            metrics_url,
            timeout_seconds=min(3.0, command_timeout_seconds),
        )
        selected_metrics_csv = srsue_metrics_csv or os.getenv(
            "AI5G_SRSUE_METRICS_CSV",
            r"D:\5G_Lab\open5gs\srslte\ue_metrics.csv",
        )
        self.srsue_metrics_csv = Path(selected_metrics_csv)

    def _run(
        self,
        args: Sequence[str],
        warnings: list[str],
        label: str,
        *,
        warn_on_nonzero: bool = True,
    ) -> subprocess.CompletedProcess[str] | None:
        try:
            result = self.runner(args, self.command_timeout_seconds)
        except (OSError, subprocess.SubprocessError) as error:
            warnings.append(f"{label} unavailable: {error}")
            return None
        if warn_on_nonzero and result.returncode != 0:
            detail = _combined_output(result).strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            warnings.append(f"{label} failed{suffix}")
        return result

    def _running_containers(self, warnings: list[str]) -> set[str]:
        result = self._run(
            ["docker", "ps", "--format", "{{.Names}}"],
            warnings,
            "Docker container inventory",
        )
        if result is None or result.returncode != 0:
            return set()
        return {line.strip() for line in result.stdout.splitlines() if line.strip()}

    def _container_logs(
        self, container: str, warnings: list[str], tail: int = 300
    ) -> str:
        result = self._run(
            ["docker", "logs", "--tail", str(tail), container],
            warnings,
            f"{container} logs",
        )
        return _combined_output(result) if result is not None else ""

    def _ue_ipv4(
        self,
        container: str,
        interface: str,
        warnings: list[str],
    ) -> str | None:
        result = self._run(
            [
                "docker",
                "exec",
                container,
                "ip",
                "-o",
                "-4",
                "addr",
                "show",
                "dev",
                interface,
            ],
            warnings,
            "UE tunnel address",
        )
        if result is None or result.returncode != 0:
            return None
        match = IPV4_PATTERN.search(_combined_output(result))
        return match.group(1) if match else None

    def _ue_tunnel_counters(
        self,
        container: str,
        interface: str,
        warnings: list[str],
    ) -> dict[str, int | None]:
        counter_names = ("rx_bytes", "tx_bytes", "rx_packets", "tx_packets")
        paths = [
            f"/sys/class/net/{interface}/statistics/{name}" for name in counter_names
        ]
        result = self._run(
            ["docker", "exec", container, "cat", *paths],
            warnings,
            "UE tunnel counters",
        )
        if result is None or result.returncode != 0:
            return {name: None for name in counter_names}
        values = [
            int(line.strip())
            for line in result.stdout.splitlines()
            if line.strip().isdigit()
        ]
        if len(values) != len(counter_names):
            warnings.append("UE tunnel counters returned an unexpected format")
            return {name: None for name in counter_names}
        return dict(zip(counter_names, values, strict=True))

    def _ping(
        self,
        container: str,
        interface: str,
        destination: str,
        warnings: list[str],
        label: str,
    ) -> PingResult:
        result = self._run(
            [
                "docker",
                "exec",
                container,
                "ping",
                "-I",
                interface,
                "-c",
                str(self.ping_count),
                "-W",
                str(self.ping_wait_seconds),
                destination,
            ],
            warnings,
            label,
            warn_on_nonzero=False,
        )
        if result is None:
            return PingResult(None, None)
        parsed = _parse_ping(_combined_output(result))
        if parsed.loss_pct is None:
            warnings.append(f"{label} returned no parseable packet-loss value")
        return parsed

    def _gnuradio_status(self, warnings: list[str]) -> dict:
        result = self._run(
            ["docker", "exec", "gnuradio_zmq", "cat", "/run/ai5g/status.json"],
            warnings,
            "GNU Radio status",
        )
        if result is None or result.returncode != 0:
            return {}
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            warnings.append("GNU Radio status returned invalid JSON")
            return {}

    def _phy_metrics(self, warnings: list[str]) -> SrsRanPhyMetrics:
        gnb_metrics = SrsRanPhyMetrics()
        try:
            gnb_metrics = self.srsran_metrics.collect()
        except (OSError, TimeoutError, ValueError, WebSocketException) as error:
            warnings.append(f"srsRAN gNB PHY metrics unavailable: {error}")

        ue_metrics = SrsRanPhyMetrics()
        try:
            ue_metrics = read_srsue_metrics_csv(self.srsue_metrics_csv)
        except (OSError, csv.Error, ValueError) as error:
            warnings.append(f"srsUE PHY metrics unavailable: {error}")

        merged = merge_phy_metrics(gnb_metrics, ue_metrics)
        if not merged.available:
            warnings.append(
                "No measured CQI/MCS/SNR/BLER values were exported by srsRAN or srsUE"
            )
        return merged

    def collect(self) -> Virtual5GKpiSnapshot:
        warnings: list[str] = []
        running = self._running_containers(warnings)
        srsran_active = bool(set(SRSRAN_ACCESS_CONTAINERS) & running)
        if srsran_active:
            access_containers = SRSRAN_ACCESS_CONTAINERS
            gnb_container = "srsgnb_zmq_gr"
            ue_container = "srsue_5g_zmq_gr"
            tunnel_interface = "tun_srsue"
            core_containers = tuple(
                name for name in CORE_CONTAINERS if name != "metrics"
            )
            source_system = "Open5GS + srsRAN + GNU Radio"
        else:
            access_containers = ACCESS_CONTAINERS
            gnb_container = "nr_gnb"
            ue_container = "nr_ue"
            tunnel_interface = "uesimtun0"
            core_containers = CORE_CONTAINERS
            source_system = "Open5GS + UERANSIM"

        expected_containers = core_containers + access_containers
        core_running = len(set(core_containers) & running)
        all_running = len(set(expected_containers) & running)

        if core_running != len(core_containers):
            missing = sorted(set(core_containers) - running)
            warnings.append(f"Open5GS core containers missing: {', '.join(missing)}")
        missing_access = sorted(set(access_containers) - running)
        if missing_access:
            access_name = "srsRAN/GNU Radio" if srsran_active else "UERANSIM"
            warnings.append(f"{access_name} containers missing: {', '.join(missing_access)}")

        metric_values: dict[str, float | None] = {}
        metric_errors: list[str] = []
        metrics_available = "metrics" in running
        if metrics_available:
            for field, query in PROMETHEUS_QUERIES.items():
                try:
                    metric_values[field] = self.prometheus.query_scalar(query)
                except (requests.RequestException, KeyError, TypeError, ValueError) as error:
                    metric_values[field] = None
                    metric_errors.append(f"{field}: {error}")
            if metric_errors:
                warnings.append(
                    f"{len(metric_errors)} Prometheus metric queries failed; "
                    f"first error: {metric_errors[0]}"
                )
            try:
                healthy_jobs = self.prometheus.healthy_target_jobs()
            except (requests.RequestException, KeyError, TypeError, ValueError) as error:
                healthy_jobs = set()
                warnings.append(f"Prometheus target health unavailable: {error}")
        else:
            metric_values = {name: None for name in PROMETHEUS_QUERIES}
            healthy_jobs = set()
            warnings.append(
                "Prometheus metrics container is intentionally disabled in the "
                "low-memory srsRAN profile; log, TUN and ICMP evidence remain available"
            )
        required_jobs_up = len(set(REQUIRED_PROMETHEUS_JOBS) & healthy_jobs)
        if metrics_available and required_jobs_up != len(REQUIRED_PROMETHEUS_JOBS):
            missing_jobs = sorted(set(REQUIRED_PROMETHEUS_JOBS) - healthy_jobs)
            warnings.append(f"Prometheus targets not healthy: {', '.join(missing_jobs)}")

        gnb_log = (
            self._container_logs(gnb_container, warnings)
            if gnb_container in running
            else ""
        )
        ue_log = (
            self._container_logs(ue_container, warnings)
            if ue_container in running
            else ""
        )
        if srsran_active:
            gnb_log_connected = _latest_any_event_is_success(
                gnb_log,
                ("==== gNB started ===", "NG Setup procedure is successful"),
                ("SCTP association setup failure", "NG Setup failure", "Fatal Error"),
            )
            ue_log_pdu_session = _latest_any_event_is_success(
                ue_log,
                (
                    "PDU Session Establishment successful",
                    "PDU Session establishment is successful",
                ),
                ("PDU Session Establishment failed", "PDU Session release"),
            )
            ue_log_registered = ue_log_pdu_session or _latest_any_event_is_success(
                ue_log,
                ("Network attach successful", "RRC Connected"),
                ("Registration reject", "Radio link failure"),
            )
        else:
            gnb_log_connected = _latest_event_is_success(
                gnb_log,
                "NG Setup procedure is successful",
                ("SCTP association setup failure", "NG Setup failure"),
            )
            ue_log_registered = _latest_event_is_success(
                ue_log,
                "Initial Registration is successful",
                ("Registration reject", "PLMN selection failure", "Radio link failure"),
            )
            ue_log_pdu_session = _latest_event_is_success(
                ue_log,
                "PDU Session establishment is successful",
                ("PDU Session establishment reject", "PDU Session release"),
            )

        ue_ipv4 = (
            self._ue_ipv4(ue_container, tunnel_interface, warnings)
            if ue_container in running
            else None
        )
        tunnel = (
            self._ue_tunnel_counters(ue_container, tunnel_interface, warnings)
            if ue_container in running
            else {name: None for name in ("rx_bytes", "tx_bytes", "rx_packets", "tx_packets")}
        )
        gateway_ping = (
            self._ping(
                ue_container,
                tunnel_interface,
                "192.168.100.1",
                warnings,
                "5G gateway ping",
            )
            if ue_ipv4
            else PingResult(None, None)
        )
        internet_ping = (
            self._ping(
                ue_container,
                tunnel_interface,
                "8.8.8.8",
                warnings,
                "Internet ping",
            )
            if ue_ipv4 and self.collect_internet_ping
            else PingResult(None, None)
        )
        phy_metrics = (
            self._phy_metrics(warnings) if srsran_active else SrsRanPhyMetrics()
        )

        counts = {name: _as_count(value) for name, value in metric_values.items()}
        tunnel_packets = (tunnel["rx_packets"] or 0) + (tunnel["tx_packets"] or 0)
        n3_packets = (counts["n3_in_packet_count"] or 0) + (
            counts["n3_out_packet_count"] or 0
        )
        if tunnel_packets > 0 and n3_packets == 0:
            warnings.append(
                "Open5GS N3 exporter counters are zero while the UE TUN interface "
                "contains traffic; use TUN counters and ping as data-plane evidence"
            )

        if srsran_active:
            broker_status = self._gnuradio_status(warnings)
            score = 0
            score += 20 if core_running == len(core_containers) else 0
            score += 10 if not missing_access else 0
            score += 10 if broker_status.get("state") == "running" else 0
            score += 10 if gnb_log_connected else 0
            score += 15 if ue_log_registered else 0
            score += 15 if ue_log_pdu_session else 0
            score += 5 if ue_ipv4 else 0
            score += 15 if gateway_ping.loss_pct == 0 else 0
        else:
            broker_status = {}
            score = 0
            score += 20 if core_running == len(core_containers) else 0
            score += 10 if not missing_access else 0
            score += 10 if required_jobs_up == len(REQUIRED_PROMETHEUS_JOBS) else 0
            score += 10 if (counts["gnb_count"] or 0) >= 1 else 0
            score += 15 if (
                (counts["ran_ue_count"] or 0) >= 1
                and (counts["registered_subscriber_count"] or 0) >= 1
            ) else 0
            score += 15 if (
                (counts["smf_session_count"] or 0) >= 1
                and (counts["upf_session_count"] or 0) >= 1
            ) else 0
            score += 5 if ue_ipv4 else 0
            score += 10 if gateway_ping.loss_pct == 0 else 0
            score += 5 if (
                internet_ping.loss_pct is not None and internet_ping.loss_pct < 100
            ) else 0

        if score < 60:
            quality_status = "error"
        elif score < 100 or warnings:
            quality_status = "warning"
        else:
            quality_status = "healthy"

        provenance = {
            "container_state": "docker ps",
            "control_plane": (
                "Open5GS Prometheus exporters"
                if metrics_available
                else "Open5GS and srsRAN runtime state"
            ),
            "registration_evidence": f"{ue_container}/{gnb_container} runtime logs",
            "data_plane_counters": f"{ue_container} {tunnel_interface} Linux sysfs",
            "data_plane_reachability": f"ICMP probes through {tunnel_interface}",
        }
        if srsran_active:
            provenance["rf_channel"] = "GNU Radio status.json injection manifest"
            if phy_metrics.source:
                provenance["phy_radio_metrics"] = phy_metrics.source
        return Virtual5GKpiSnapshot(
            timestamp=datetime.now().astimezone().isoformat(),
            source_system=source_system,
            environment="virtual_5g_sa",
            measurement_type="runtime_observation",
            scientific_scope=(
                "Observed values from a virtual Open5GS/srsRAN GNU Radio baseband "
                "experiment; injected conditions are not commercial alarms or field "
                "RF measurements."
                if srsran_active
                else "Observed values from a virtual 5G SA protocol lab; not commercial "
                "network PM data and not RF/PHY measurements."
            ),
            quality_status=quality_status,
            quality_score=score,
            running_container_count=all_running,
            expected_container_count=len(expected_containers),
            core_running_count=core_running,
            core_expected_count=len(core_containers),
            prometheus_targets_up=required_jobs_up,
            prometheus_targets_expected=len(REQUIRED_PROMETHEUS_JOBS),
            gnb_count=counts["gnb_count"],
            ran_ue_count=counts["ran_ue_count"],
            amf_session_count=counts["amf_session_count"],
            registered_subscriber_count=counts["registered_subscriber_count"],
            smf_session_count=counts["smf_session_count"],
            upf_session_count=counts["upf_session_count"],
            qos_flow_count=counts["qos_flow_count"],
            pfcp_session_count=counts["pfcp_session_count"],
            n3_in_packet_count=counts["n3_in_packet_count"],
            n3_out_packet_count=counts["n3_out_packet_count"],
            gnb_log_connected=gnb_log_connected,
            ue_log_registered=ue_log_registered,
            ue_log_pdu_session=ue_log_pdu_session,
            ue_ipv4=ue_ipv4,
            ue_tunnel_rx_bytes=tunnel["rx_bytes"],
            ue_tunnel_tx_bytes=tunnel["tx_bytes"],
            ue_tunnel_rx_packets=tunnel["rx_packets"],
            ue_tunnel_tx_packets=tunnel["tx_packets"],
            gateway_ping_loss_pct=gateway_ping.loss_pct,
            gateway_ping_average_ms=gateway_ping.average_ms,
            internet_ping_loss_pct=internet_ping.loss_pct,
            internet_ping_average_ms=internet_ping.average_ms,
            phy_metrics_available=phy_metrics.available,
            phy_metrics_timestamp=phy_metrics.timestamp,
            phy_ue_count=phy_metrics.ue_count,
            cqi=phy_metrics.cqi,
            rank_indicator=phy_metrics.rank_indicator,
            dl_mcs=phy_metrics.dl_mcs,
            ul_mcs=phy_metrics.ul_mcs,
            pusch_snr_db=phy_metrics.pusch_snr_db,
            pusch_rsrp_db=phy_metrics.pusch_rsrp_db,
            ue_rsrp_raw=phy_metrics.ue_rsrp_raw,
            ue_rsrp_dbm=phy_metrics.ue_rsrp_dbm,
            ue_sinr_db=phy_metrics.ue_sinr_db,
            dl_bitrate_bps=phy_metrics.dl_bitrate_bps,
            ul_bitrate_bps=phy_metrics.ul_bitrate_bps,
            dl_ok_packets=phy_metrics.dl_ok_packets,
            dl_nok_packets=phy_metrics.dl_nok_packets,
            ul_ok_packets=phy_metrics.ul_ok_packets,
            ul_nok_packets=phy_metrics.ul_nok_packets,
            dl_bler=phy_metrics.dl_bler,
            ul_bler=phy_metrics.ul_bler,
            phy_traffic_observed=phy_metrics.traffic_observed,
            warnings=tuple(dict.fromkeys(warnings)),
            evidence_sources=tuple(provenance.values()),
            metric_provenance=provenance,
        )


def _csv_record(snapshot: Virtual5GKpiSnapshot) -> dict:
    record = snapshot.model_dump()
    for field in ("warnings", "evidence_sources", "metric_provenance"):
        record[field] = json.dumps(record[field], ensure_ascii=False, sort_keys=True)
    return record


def persist_snapshot(
    snapshot: Virtual5GKpiSnapshot,
    *,
    csv_path: str | Path = OUTPUT_PATH,
    summary_path: str | Path = SUMMARY_PATH,
) -> tuple[Path, Path]:
    csv_target = Path(csv_path)
    summary_target = Path(summary_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    summary_target.parent.mkdir(parents=True, exist_ok=True)

    record = _csv_record(snapshot)
    if csv_target.exists() and csv_target.stat().st_size:
        with csv_target.open("r", encoding="utf-8", newline="") as handle:
            existing_header = next(csv.reader(handle), [])
        current_header = list(record)
        if existing_header != current_header:
            if not existing_header or not set(existing_header).issubset(current_header):
                raise ValueError(
                    "Existing virtual 5G KPI CSV schema is incompatible with the "
                    "current collector"
                )
            migrated = csv_target.with_suffix(f"{csv_target.suffix}.schema.tmp")
            with (
                csv_target.open("r", encoding="utf-8", newline="") as source,
                migrated.open("w", encoding="utf-8", newline="") as target,
            ):
                reader = csv.DictReader(source)
                writer = csv.DictWriter(target, fieldnames=current_header)
                writer.writeheader()
                writer.writerows(reader)
            migrated.replace(csv_target)

    write_header = not csv_target.exists() or csv_target.stat().st_size == 0
    with csv_target.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    summary = {
        "schema_version": "1.1",
        "updated_at": snapshot.timestamp,
        "csv_path": str(csv_target.resolve()),
        "latest": snapshot.model_dump(),
    }
    temporary = summary_target.with_suffix(f"{summary_target.suffix}.tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(summary_target)
    return csv_target, summary_target


def collect_and_persist(
    *,
    collector: Virtual5GKpiCollector | None = None,
    csv_path: str | Path = OUTPUT_PATH,
    summary_path: str | Path = SUMMARY_PATH,
) -> Virtual5GKpiSnapshot:
    snapshot = (collector or Virtual5GKpiCollector()).collect()
    persist_snapshot(snapshot, csv_path=csv_path, summary_path=summary_path)
    return snapshot
