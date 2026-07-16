import numpy as np
import pandas as pd

from src.live_pm_adapter import MODEL_FEATURES
from src.model_a_evidence_review import (
    BASELINE_FEATURES,
    build_evidence_events,
    classify_evidence_frame,
    derive_evidence_features,
)


def _base_rows(count: int = 1) -> pd.DataFrame:
    rows = []
    for index in range(count):
        row = {
            "base_station": "Site 1",
            "sector": 1,
            "timestamp": pd.Timestamp("2025-10-01 10:00")
            + pd.Timedelta(minutes=15 * index),
            "split": "test",
            "radio_unit_energy_consumption": 70.0,
            "baseband_energy_consumption": 80.0,
            "max_active_users_dl": 10.0,
            "max_active_users_ul": 5.0,
            "data_volume_dl": 900.0,
            "data_volume_ul": 100.0,
            "max_rrc_users": 20.0,
            "rb_utilization": 20.0,
            "cqi_rank_1": 10.0,
            "cqi_rank_2": 10.0,
            "cqi_rank_3": 10.0,
            "cqi_rank_4": 10.0,
            "rrc_users": 10.0,
            "active_users_ul": 2.0,
            "active_users_dl": 8.0,
            "mimo_rank_dl": 2.5,
            "isolation_forest_is_anomaly": 1,
            "robust_zscore_is_anomaly": 1,
            "autoencoder_is_anomaly": 0,
            "isolation_forest_score": 0.1,
            "robust_zscore_score": 5.0,
            "autoencoder_score": 0.2,
            "model_vote_count": 2,
            "seasonal_candidate_rate": 0.1,
            "cell_candidate_rate": 0.1,
            "baseline_scope": "cell_daytype_timeslot",
            "seasonal_baseline_rows": 30,
            "cell_baseline_rows": 3000,
        }
        rows.append(row)
    result = derive_evidence_features(pd.DataFrame(rows))
    baseline_columns = {}
    for feature in BASELINE_FEATURES:
        value = pd.to_numeric(result[feature], errors="coerce").fillna(1.0)
        baseline_columns[f"{feature}__q05"] = value * 0.5
        baseline_columns[f"{feature}__q25"] = value * 0.8
        baseline_columns[f"{feature}__q50"] = value
        baseline_columns[f"{feature}__q75"] = value * 1.2
        baseline_columns[f"{feature}__q95"] = value * 1.5
        baseline_columns[f"{feature}__global_q25"] = float(value.iloc[0] * 0.8)
        baseline_columns[f"{feature}__global_q50"] = float(value.iloc[0])
        baseline_columns[f"{feature}__global_q95"] = float(value.iloc[0] * 1.5)
        baseline_columns[f"{feature}__robust_scale"] = 1.0
        baseline_columns[f"{feature}__robust_z"] = 0.0
    return pd.concat([result, pd.DataFrame(baseline_columns, index=result.index)], axis=1)


def test_congestion_requires_load_users_and_service_pressure():
    data = _base_rows()
    data.loc[0, "rb_utilization"] = 85.0
    data.loc[0, "rb_utilization__q95"] = 40.0
    data.loc[0, "rb_utilization__global_q95"] = 35.0
    data.loc[0, "rb_utilization__robust_z"] = 5.0
    data.loc[0, "rrc_users"] = 80.0
    data.loc[0, "rrc_users__q95"] = 40.0
    data.loc[0, "rrc_users__robust_z"] = 4.0
    data.loc[0, "traffic_per_active_user_proxy"] = 10.0
    data.loc[0, "traffic_per_active_user_proxy__q05"] = 20.0
    data.loc[0, "traffic_per_active_user_proxy__robust_z"] = -3.0

    result = classify_evidence_frame(data)

    assert result.loc[0, "proxy_fault_class"] == "resource_congestion_risk_candidate"
    assert not bool(result.loc[0, "confirmed_fault"])
    assert pd.isna(result.loc[0, "ground_truth_label"])


def test_high_load_without_service_pressure_is_a_hotspot():
    data = _base_rows()
    data.loc[0, "rb_utilization"] = 85.0
    data.loc[0, "rb_utilization__q95"] = 40.0
    data.loc[0, "rb_utilization__global_q95"] = 35.0
    data.loc[0, "rb_utilization__robust_z"] = 5.0
    data.loc[0, "total_active_users"] = 60.0
    data.loc[0, "total_active_users__q95"] = 30.0
    data.loc[0, "total_active_users__robust_z"] = 4.0

    result = classify_evidence_frame(data)

    assert result.loc[0, "proxy_fault_class"] == "traffic_hotspot_candidate"


def test_zero_cqi_without_active_traffic_is_not_radio_degradation():
    data = _base_rows()
    data.loc[0, ["cqi_rank_1", "cqi_rank_2", "cqi_rank_3", "cqi_rank_4"]] = 0
    data.loc[0, ["rrc_users", "total_active_users", "total_traffic_mb"]] = 0
    data.loc[0, "valid_cqi_rank_count"] = 0
    data.loc[0, "cqi_composite"] = np.nan
    data.loc[0, "cqi_composite__robust_z"] = np.nan

    result = classify_evidence_frame(data)

    assert result.loc[0, "proxy_fault_class"] != "radio_performance_degradation_candidate"


def test_missing_energy_and_no_operations_is_availability_or_measurement_gap():
    data = _base_rows()
    data.loc[0, ["radio_unit_energy_consumption", "baseband_energy_consumption"]] = np.nan
    data.loc[0, "operational_nonzero_count"] = 0

    result = classify_evidence_frame(data)

    assert (
        result.loc[0, "proxy_fault_class"]
        == "availability_or_measurement_gap_candidate"
    )


def test_physical_range_violation_has_priority():
    data = _base_rows()
    data.loc[0, "rb_utilization"] = 120.0

    result = classify_evidence_frame(data)

    assert result.loc[0, "proxy_fault_class"] == "data_quality_violation_candidate"


def test_consecutive_quarter_hours_are_one_event():
    data = classify_evidence_frame(_base_rows(2))

    rows, events = build_evidence_events(data)

    assert len(events) == 1
    assert int(events.loc[0, "event_windows"]) == 2
    assert int(events.loc[0, "duration_minutes"]) == 30
    assert rows["event_id"].nunique() == 1


def test_model_features_remain_available_in_test_fixture():
    data = _base_rows()
    assert set(MODEL_FEATURES).issubset(data.columns)
