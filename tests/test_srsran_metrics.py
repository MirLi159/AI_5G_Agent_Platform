import json
from pathlib import Path

import pytest

from src.srsran_metrics import (
    SrsRanMetricsClient,
    SrsRanPhyMetrics,
    merge_phy_metrics,
    parse_gnb_metrics,
    read_srsue_metrics_csv,
)


def _official_payload() -> dict:
    return {
        "timestamp": 123.5,
        "ue_list": [
            {
                "ue_container": {
                    "pci": 1,
                    "rnti": 17921,
                    "cqi": 12,
                    "ri": 1,
                    "dl_mcs": 18,
                    "dl_brate": 1_000_000,
                    "dl_nof_ok": 90,
                    "dl_nof_nok": 10,
                    "pusch_snr_db": 14.5,
                    "ul_mcs": 15,
                    "ul_brate": 500_000,
                    "ul_nof_ok": 80,
                    "ul_nof_nok": 20,
                }
            }
        ],
    }


def test_parse_gnb_metrics_calculates_bler_from_real_counters() -> None:
    metrics = parse_gnb_metrics(_official_payload())

    assert metrics.available is True
    assert metrics.ue_count == 1
    assert metrics.cqi == 12
    assert metrics.dl_mcs == 18
    assert metrics.pusch_snr_db == 14.5
    assert metrics.dl_bler == pytest.approx(0.1)
    assert metrics.ul_bler == pytest.approx(0.2)


def test_parse_gnb_metrics_aggregates_multiple_ues_without_label_data() -> None:
    payload = _official_payload()
    payload["ue_list"].append(
        {
            "ue_container": {
                "cqi": 8,
                "dl_nof_ok": 50,
                "dl_nof_nok": 0,
                "ul_nof_ok": 40,
                "ul_nof_nok": 0,
            }
        }
    )

    metrics = parse_gnb_metrics(payload)

    assert metrics.ue_count == 2
    assert metrics.cqi == 10
    assert metrics.dl_bler == pytest.approx(10 / 150)
    assert metrics.ul_bler == pytest.approx(20 / 140)


def test_parse_current_scheduler_cells_payload() -> None:
    payload = {
        "timestamp": "2026-07-19T10:00:00",
        "cells": [
            {
                "cell_metrics": {"pci": 1},
                "ue_list": [
                    {
                        "cqi": 11,
                        "dl_ri": 1,
                        "dl_mcs": 17,
                        "pusch_snr_db": 13,
                        "pusch_rsrp_db": -72,
                        "ul_mcs": 14,
                        "dl_nof_ok": 99,
                        "dl_nof_nok": 1,
                        "ul_nof_ok": 98,
                        "ul_nof_nok": 2,
                    }
                ],
            }
        ],
    }

    metrics = parse_gnb_metrics(payload)

    assert metrics.cqi == 11
    assert metrics.rank_indicator == 1
    assert metrics.pusch_rsrp_db == -72
    assert metrics.dl_bler == pytest.approx(0.01)


class FakeSocket:
    def __init__(self, messages: list[str]) -> None:
        self.messages = iter(messages)
        self.sent: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def send(self, message: str) -> None:
        self.sent.append(message)

    def recv(self, timeout: float | None = None) -> str:
        del timeout
        return next(self.messages)


def test_websocket_client_skips_ack_and_reads_metrics() -> None:
    socket = FakeSocket(
        [json.dumps({"status": "success"}), json.dumps(_official_payload())]
    )
    client = SrsRanMetricsClient(
        connector=lambda *args, **kwargs: socket,
        timeout_seconds=1,
    )

    metrics = client.collect()

    assert metrics.cqi == 12
    assert json.loads(socket.sent[0]) == {"cmd": "metrics_subscribe"}


def test_srsue_csv_parser_reads_latest_row_and_percent_bler(tmp_path: Path) -> None:
    source = tmp_path / "ue_metrics.csv"
    source.write_text(
        "time,rsrp,dl_snr,dl_mcs,ul_mcs,dl_bler,ul_bler\n"
        "1,-80,20,18,15,0,0\n"
        "2,-96,8,10,9,12.5,25\n",
        encoding="utf-8",
    )

    metrics = read_srsue_metrics_csv(source)

    assert metrics.ue_rsrp_dbm == -96
    assert metrics.ue_rsrp_raw == -96
    assert metrics.ue_sinr_db == 8
    assert metrics.dl_bler == pytest.approx(0.125)
    assert metrics.ul_bler == pytest.approx(0.25)
    assert metrics.traffic_observed is True


def test_merge_uses_gnb_values_and_fills_ue_only_measurements() -> None:
    merged = merge_phy_metrics(
        SrsRanPhyMetrics(cqi=10, pusch_snr_db=11, source="gNB", ue_count=1),
        SrsRanPhyMetrics(cqi=5, ue_rsrp_dbm=-90, source="UE", ue_count=1),
    )

    assert merged.cqi == 10
    assert merged.ue_rsrp_dbm == -90
    assert merged.source == "gNB + UE"
