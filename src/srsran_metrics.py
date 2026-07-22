from __future__ import annotations

import csv
import json
import math
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from typing import Callable, Mapping, Sequence

from websockets.sync.client import connect


@dataclass(frozen=True)
class SrsRanPhyMetrics:
    timestamp: str | None = None
    ue_count: int = 0
    cqi: float | None = None
    rank_indicator: float | None = None
    dl_mcs: float | None = None
    ul_mcs: float | None = None
    pusch_snr_db: float | None = None
    pusch_rsrp_db: float | None = None
    ue_rsrp_raw: float | None = None
    ue_rsrp_dbm: float | None = None
    ue_sinr_db: float | None = None
    dl_bitrate_bps: float | None = None
    ul_bitrate_bps: float | None = None
    dl_ok_packets: int | None = None
    dl_nok_packets: int | None = None
    ul_ok_packets: int | None = None
    ul_nok_packets: int | None = None
    dl_bler: float | None = None
    ul_bler: float | None = None
    traffic_observed: bool = False
    source: str = ""

    @property
    def available(self) -> bool:
        return any(
            value is not None
            for value in (
                self.cqi,
                self.dl_mcs,
                self.ul_mcs,
                self.pusch_snr_db,
                self.pusch_rsrp_db,
                self.ue_rsrp_dbm,
                self.ue_sinr_db,
                self.dl_bler,
                self.ul_bler,
            )
        )


def _finite_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nonnegative_int(value: object) -> int | None:
    number = _finite_float(value)
    if number is None or number < 0:
        return None
    return int(round(number))


def _first_float(
    row: Mapping[str, object], names: Sequence[str]
) -> float | None:
    return next(
        (
            value
            for name in names
            if (value := _finite_float(row.get(name))) is not None
        ),
        None,
    )


def _mean(rows: Sequence[Mapping[str, object]], names: Sequence[str]) -> float | None:
    values = [
        value
        for row in rows
        if (value := _first_float(row, names)) is not None
    ]
    return fmean(values) if values else None


def _sum_counts(
    rows: Sequence[Mapping[str, object]], names: Sequence[str]
) -> int | None:
    values = []
    for row in rows:
        value = next(
            (
                parsed
                for name in names
                if (parsed := _nonnegative_int(row.get(name))) is not None
            ),
            None,
        )
        if value is not None:
            values.append(value)
    return sum(values) if values else None


def _sum_values(
    rows: Sequence[Mapping[str, object]], names: Sequence[str]
) -> float | None:
    values = [
        value
        for row in rows
        if (value := _first_float(row, names)) is not None
    ]
    return sum(values) if values else None


def _bler(ok: int | None, nok: int | None) -> float | None:
    if ok is None and nok is None:
        return None
    denominator = (ok or 0) + (nok or 0)
    return (nok or 0) / denominator if denominator else None


def _metrics_payload(payload: object) -> Mapping[str, object] | None:
    if not isinstance(payload, Mapping):
        return None
    if isinstance(payload.get("ue_list"), list) or isinstance(
        payload.get("cells"), list
    ):
        return payload
    for key in ("metrics", "data", "message"):
        nested = payload.get(key)
        resolved = _metrics_payload(nested)
        if resolved is not None:
            return resolved
    return None


def parse_gnb_metrics(payload: object) -> SrsRanPhyMetrics:
    root = _metrics_payload(payload)
    if root is None:
        raise ValueError("srsRAN metrics message has no ue_list")
    raw_ues = root.get("ue_list")
    if not isinstance(raw_ues, list):
        raw_ues = []
        raw_cells = root.get("cells")
        assert isinstance(raw_cells, list)
        for cell in raw_cells:
            if isinstance(cell, Mapping) and isinstance(cell.get("ue_list"), list):
                raw_ues.extend(cell["ue_list"])
    rows: list[Mapping[str, object]] = []
    for item in raw_ues:
        if not isinstance(item, Mapping):
            continue
        container = item.get("ue_container")
        rows.append(container if isinstance(container, Mapping) else item)

    dl_ok = _sum_counts(rows, ("dl_nof_ok", "dl_ok"))
    dl_nok = _sum_counts(rows, ("dl_nof_nok", "dl_nok"))
    ul_ok = _sum_counts(rows, ("ul_nof_ok", "ul_ok"))
    ul_nok = _sum_counts(rows, ("ul_nof_nok", "ul_nok"))
    return SrsRanPhyMetrics(
        timestamp=str(root.get("timestamp")) if root.get("timestamp") is not None else None,
        ue_count=len(rows),
        cqi=_mean(rows, ("cqi",)),
        rank_indicator=_mean(rows, ("ri", "dl_ri", "rank_indicator")),
        dl_mcs=_mean(rows, ("dl_mcs",)),
        ul_mcs=_mean(rows, ("ul_mcs",)),
        pusch_snr_db=_mean(rows, ("pusch_snr_db", "ul_snr_db")),
        pusch_rsrp_db=_mean(rows, ("pusch_rsrp_db",)),
        dl_bitrate_bps=_sum_values(rows, ("dl_brate", "dl_bitrate")),
        ul_bitrate_bps=_sum_values(rows, ("ul_brate", "ul_bitrate")),
        dl_ok_packets=dl_ok,
        dl_nok_packets=dl_nok,
        ul_ok_packets=ul_ok,
        ul_nok_packets=ul_nok,
        dl_bler=_bler(dl_ok, dl_nok),
        ul_bler=_bler(ul_ok, ul_nok),
        traffic_observed=bool(
            (_sum_values(rows, ("dl_brate", "dl_bitrate")) or 0.0) > 0.0
            or (_sum_values(rows, ("ul_brate", "ul_bitrate")) or 0.0) > 0.0
        ),
        source="srsRAN Project gNB JSON WebSocket",
    )


class SrsRanMetricsClient:
    def __init__(
        self,
        url: str = "ws://127.0.0.1:8001",
        *,
        timeout_seconds: float = 1.5,
        connector: Callable[..., object] = connect,
    ) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds
        self.connector = connector

    def collect(self) -> SrsRanPhyMetrics:
        deadline = time.monotonic() + self.timeout_seconds
        with self.connector(
            self.url,
            open_timeout=self.timeout_seconds,
            close_timeout=self.timeout_seconds,
            proxy=None,
        ) as socket:
            socket.send(json.dumps({"cmd": "metrics_subscribe"}))
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                message = socket.recv(timeout=remaining)
                try:
                    payload = json.loads(message)
                    metrics = parse_gnb_metrics(payload)
                    if metrics.ue_count or metrics.available:
                        return metrics
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    last_error = error
            raise TimeoutError(
                "srsRAN WebSocket produced no parseable UE metrics"
            ) from last_error


_NORMALIZE_PATTERN = re.compile(r"[^a-z0-9]+")


def _normalize_header(value: object) -> str:
    return _NORMALIZE_PATTERN.sub("_", str(value).strip().lower()).strip("_")


def _find_value(row: Mapping[str, object], aliases: Sequence[str]) -> float | None:
    normalized = {_normalize_header(key): value for key, value in row.items()}
    for alias in aliases:
        if alias in normalized:
            return _finite_float(normalized[alias])
    for key, value in normalized.items():
        if any(key.endswith(f"_{alias}") or key.startswith(f"{alias}_") for alias in aliases):
            parsed = _finite_float(value)
            if parsed is not None:
                return parsed
    return None


def read_srsue_metrics_csv(path: str | Path) -> SrsRanPhyMetrics:
    source = Path(path)
    if not source.exists() or source.stat().st_size == 0:
        return SrsRanPhyMetrics(source="srsUE metrics CSV unavailable")
    sample = source.read_text(encoding="utf-8", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(sample[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = [
        candidate
        for candidate in csv.DictReader(sample.splitlines(), dialect=dialect)
        if candidate
        and not str(next(iter(candidate.values()), "")).lstrip().startswith("#")
    ]
    row = rows[-1] if rows else None
    if row is None:
        return SrsRanPhyMetrics(source="srsUE metrics CSV had no data rows")

    def has_traffic(candidate: Mapping[str, object]) -> bool:
        return any(
            (_find_value(candidate, aliases) or 0.0) > 0.0
            for aliases in (
                ("dl_brate", "dl_bitrate"),
                ("ul_brate", "ul_bitrate"),
                ("dl_mcs", "downlink_mcs"),
                ("ul_mcs", "uplink_mcs"),
            )
        )

    active_rows = [candidate for candidate in rows if has_traffic(candidate)]
    if active_rows:
        latest_time = _find_value(row, ("time", "timestamp"))
        active_time = _find_value(active_rows[-1], ("time", "timestamp"))
        if (
            latest_time is not None
            and active_time is not None
            and latest_time - active_time <= 5_000
        ):
            row = active_rows[-1]

    traffic_observed = has_traffic(row)
    rsrp_raw = _find_value(row, ("rsrp", "rsrp_dbm"))
    rsrp_dbm = (
        rsrp_raw
        if rsrp_raw is not None and -160.0 <= rsrp_raw <= -20.0
        else None
    )
    dl_bler = _find_value(row, ("dl_bler", "downlink_bler"))
    ul_bler = _find_value(row, ("ul_bler", "uplink_bler"))
    return SrsRanPhyMetrics(
        timestamp=str(row.get("time") or row.get("timestamp") or "") or None,
        ue_count=1,
        cqi=_find_value(row, ("cqi",)),
        dl_mcs=(
            _find_value(row, ("dl_mcs", "downlink_mcs"))
            if traffic_observed
            else None
        ),
        ul_mcs=(
            _find_value(row, ("ul_mcs", "uplink_mcs"))
            if traffic_observed
            else None
        ),
        pusch_snr_db=_find_value(row, ("pusch_snr_db", "ul_snr", "ul_snr_db")),
        ue_rsrp_raw=rsrp_raw,
        ue_rsrp_dbm=rsrp_dbm,
        ue_sinr_db=_find_value(row, ("sinr", "sinr_db", "dl_snr", "dl_snr_db")),
        dl_bitrate_bps=_find_value(row, ("dl_brate", "dl_bitrate", "downlink_bitrate")),
        ul_bitrate_bps=_find_value(row, ("ul_brate", "ul_bitrate", "uplink_bitrate")),
        dl_bler=(
            dl_bler / 100.0 if dl_bler is not None and dl_bler > 1.0 else dl_bler
        )
        if traffic_observed
        else None,
        ul_bler=(
            ul_bler / 100.0 if ul_bler is not None and ul_bler > 1.0 else ul_bler
        )
        if traffic_observed
        else None,
        traffic_observed=traffic_observed,
        source=f"srsUE metrics CSV: {source}",
    )


def merge_phy_metrics(
    primary: SrsRanPhyMetrics,
    secondary: SrsRanPhyMetrics,
) -> SrsRanPhyMetrics:
    merged = primary
    for field in (
        "timestamp",
        "cqi",
        "rank_indicator",
        "dl_mcs",
        "ul_mcs",
        "pusch_snr_db",
        "pusch_rsrp_db",
        "ue_rsrp_raw",
        "ue_rsrp_dbm",
        "ue_sinr_db",
        "dl_bitrate_bps",
        "ul_bitrate_bps",
        "dl_ok_packets",
        "dl_nok_packets",
        "ul_ok_packets",
        "ul_nok_packets",
        "dl_bler",
        "ul_bler",
    ):
        if getattr(merged, field) is None and getattr(secondary, field) is not None:
            merged = replace(merged, **{field: getattr(secondary, field)})
    sources = " + ".join(item for item in (primary.source, secondary.source) if item)
    return replace(
        merged,
        ue_count=max(primary.ue_count, secondary.ue_count),
        traffic_observed=primary.traffic_observed or secondary.traffic_observed,
        source=sources,
    )
