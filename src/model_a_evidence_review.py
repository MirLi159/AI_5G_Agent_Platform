import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.live_pm_adapter import (
    AUDIT_PATH,
    KEY_COLUMNS,
    MODEL_FEATURES,
    normalize_live_pm_frame,
    resolve_source_path,
)
from src.model_a_benchmark import SCORES_PATH as BENCHMARK_SCORES_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROWS_PATH = PROJECT_ROOT / "reports" / "model_a_evidence_labels.csv.gz"
EVIDENCE_EVENTS_PATH = PROJECT_ROOT / "reports" / "model_a_evidence_events.csv"
EVIDENCE_CLASS_PROFILES_PATH = (
    PROJECT_ROOT / "reports" / "model_a_evidence_class_profiles.csv"
)
EVIDENCE_SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_a_evidence_summary.json"
EVIDENCE_REPORT_PATH = PROJECT_ROOT / "reports" / "model_a_evidence_report.md"

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
MIN_SEASONAL_BASELINE_ROWS = 8
ROBUST_Z_TAIL = 2.5
ROBUST_Z_EXTREME = 3.5

SCORE_COLUMNS = [
    *KEY_COLUMNS,
    "split",
    "isolation_forest_score",
    "isolation_forest_is_anomaly",
    "robust_zscore_score",
    "robust_zscore_is_anomaly",
    "autoencoder_score",
    "autoencoder_is_anomaly",
]
MODEL_FLAG_COLUMNS = [
    "isolation_forest_is_anomaly",
    "robust_zscore_is_anomaly",
    "autoencoder_is_anomaly",
]
MODEL_SCORE_COLUMNS = [
    "isolation_forest_score",
    "robust_zscore_score",
    "autoencoder_score",
]
CQI_COLUMNS = [f"cqi_rank_{rank}" for rank in range(1, 5)]
BASELINE_FEATURES = [
    "rb_utilization",
    "rrc_users",
    "max_rrc_users",
    "total_active_users",
    "total_traffic_mb",
    "traffic_per_active_user_proxy",
    "cqi_composite",
    "mimo_rank_effective",
    "radio_unit_energy_consumption",
    "baseband_energy_consumption",
]
SEASONAL_KEYS = ["base_station", "sector", "day_type", "slot_index"]
CELL_KEYS = ["base_station", "sector"]

CLASS_LABELS = {
    "data_quality_violation_candidate": "数据质量/物理范围异常候选",
    "availability_or_measurement_gap_candidate": "不可用或测量中断候选",
    "congestion_with_radio_degradation_candidate": "拥塞并伴随无线性能退化候选",
    "resource_congestion_risk_candidate": "资源拥塞风险候选",
    "radio_performance_degradation_candidate": "无线性能退化候选",
    "service_activity_drop_candidate": "业务活动骤降候选",
    "energy_load_mismatch_candidate": "能耗-负载失配候选",
    "connection_counter_spike_candidate": "连接/计数器突增候选",
    "traffic_hotspot_candidate": "业务热点候选",
    "energy_telemetry_gap_candidate": "能耗遥测缺口候选",
    "global_model_profile_bias_candidate": "全局模型画像偏差候选",
    "multivariate_unresolved_candidate": "多变量未决异常候选",
}

CLASS_BOUNDARIES = {
    "data_quality_violation_candidate": (
        "Published physical ranges are violated. This supports a data-quality "
        "candidate, not a network-fault diagnosis."
    ),
    "availability_or_measurement_gap_candidate": (
        "Energy is unavailable and nearly all operational KPIs are absent or zero. "
        "The data cannot distinguish an outage from a collection failure."
    ),
    "congestion_with_radio_degradation_candidate": (
        "Locally extreme load and users coincide with depressed per-user traffic "
        "and relative CQI/MIMO degradation. Root cause remains unconfirmed."
    ),
    "resource_congestion_risk_candidate": (
        "Locally extreme RB use and user load coincide with depressed per-user "
        "traffic. This is congestion risk, not confirmed congestion."
    ),
    "radio_performance_degradation_candidate": (
        "CQI and another radio/service proxy degrade relative to the same cell's "
        "seasonal baseline. Weak coverage and interference cannot be separated."
    ),
    "service_activity_drop_candidate": (
        "Traffic, users and RB use fall together relative to an active baseline "
        "while energy remains reported. Maintenance, migration and outage remain possible."
    ),
    "energy_load_mismatch_candidate": (
        "Radio-unit energy changes inconsistently with load. Shared scope, telemetry "
        "error and equipment behavior remain alternative explanations."
    ),
    "connection_counter_spike_candidate": (
        "Connection counters rise without matching traffic or RB demand. Signalling "
        "behavior and counter semantics cannot be separated."
    ),
    "traffic_hotspot_candidate": (
        "RB use and users are locally extreme, but the available service-output proxy "
        "does not show pressure. Busy operation is more likely than proven congestion."
    ),
    "energy_telemetry_gap_candidate": (
        "One or both energy measurements are missing while operational KPIs remain."
    ),
    "global_model_profile_bias_candidate": (
        "A single global detector repeatedly flags a locally ordinary seasonal profile."
    ),
    "multivariate_unresolved_candidate": (
        "At least one detector flags the row, but available KPI evidence is insufficient "
        "for a more specific proxy class."
    ),
}

REQUIRED_EXTERNAL_EVIDENCE = {
    "weak_coverage_vs_interference": [
        "RSRP",
        "RSRQ",
        "SINR",
        "BLER or retransmission counters",
        "neighbor-cell measurements",
        "drive-test or UE measurement records",
    ],
    "handover_or_neighbor_fault": [
        "handover attempts and success rate",
        "neighbor relation table",
        "A3/A5 event measurements",
        "mobility traces",
    ],
    "hardware_or_transport_root_cause": [
        "base-station alarms",
        "equipment logs",
        "backhaul delay and loss",
        "maintenance records",
    ],
    "confirmed_fault_metrics": [
        "independent alarm or work-order labels",
        "blind expert review",
        "a documented label time window and cell identifier",
    ],
}

REFERENCES = [
    {
        "id": "live_pm_dataset",
        "title": "Performance Management Counters from Live 5G, 4G and 2G Radio Access Network",
        "url": "https://doi.org/10.1038/s41597-026-07723-0",
        "use": "Dataset provenance, units, missing-value semantics and field limitations",
    },
    {
        "id": "3gpp_28552",
        "title": "3GPP TS 28.552: 5G performance measurements",
        "url": "https://www.etsi.org/deliver/etsi_ts/128500_128599/128552/18.10.00_60/ts_128552v181000p.pdf",
        "use": "RRC connection and radio-resource measurement definitions",
    },
    {
        "id": "3gpp_38214",
        "title": "3GPP TS 38.214: NR physical layer procedures for data",
        "url": "https://www.3gpp.org/ftp/Specs/archive/38_series/38.214/",
        "use": "CQI physical-layer context",
    },
    {
        "id": "congestion",
        "title": "Congestion Analysis of Transport Layer in a Multicell 5G DL Communication System",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10346256/",
        "use": "Joint interpretation of PRB use, users, throughput and delay under congestion",
    },
    {
        "id": "energy",
        "title": "Measurements and Modelling of Base Station Power Consumption under Real Traffic Loads",
        "url": "https://doi.org/10.3390/s120404281",
        "use": "Load-dependent plus static base-station power behavior",
    },
    {
        "id": "fault_diagnosis",
        "title": "A Fault Diagnosis Method for 5G Cellular Networks Based on Knowledge and Data Fusion",
        "url": "https://doi.org/10.3390/s24020401",
        "use": "Required RSRP/RSRQ/SINR evidence and limits of single-KPI rules",
    },
    {
        "id": "oss_faults",
        "title": "Automatic fault detection and diagnosis in cellular networks using operations support systems data",
        "url": "https://doi.org/10.1109/NOMS.2016.7502845",
        "use": "Separation of anomaly detection from root-cause diagnosis",
    },
    {
        "id": "weak_supervision",
        "title": "Snorkel: Rapid Training Data Creation with Weak Supervision",
        "url": "https://arxiv.org/abs/1711.10160",
        "use": "Heuristic labeling functions are weak labels, not ground truth",
    },
    {
        "id": "robust_statistics",
        "title": "Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median",
        "url": "https://doi.org/10.1016/j.jesp.2013.03.013",
        "use": "Robust center and dispersion instead of mean/standard deviation",
    },
]


def _day_type(timestamp: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(timestamp.dt.dayofweek.ge(5), "weekend", "weekday"),
        index=timestamp.index,
        dtype="string",
    )


def _slot_index(timestamp: pd.Series) -> pd.Series:
    return (timestamp.dt.hour * 4 + timestamp.dt.minute // 15).astype("int16")


def derive_evidence_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result["day_type"] = _day_type(result["timestamp"])
    result["slot_index"] = _slot_index(result["timestamp"])

    result["total_traffic_mb"] = result[["data_volume_dl", "data_volume_ul"]].sum(
        axis=1, min_count=1
    )
    result["total_active_users"] = result[
        ["active_users_dl", "active_users_ul"]
    ].sum(axis=1, min_count=1)
    positive_active = result["total_active_users"].where(
        result["total_active_users"].gt(0)
    )
    result["traffic_per_active_user_proxy"] = (
        result["total_traffic_mb"] / positive_active
    )

    cqi = result[CQI_COLUMNS].where(result[CQI_COLUMNS].gt(0))
    result["valid_cqi_rank_count"] = cqi.notna().sum(axis=1).astype("int8")
    result["cqi_composite"] = cqi.mean(axis=1)
    result["mimo_rank_effective"] = result["mimo_rank_dl"].where(
        result["mimo_rank_dl"].gt(0)
    )
    result["energy_total_wh"] = result[
        ["radio_unit_energy_consumption", "baseband_energy_consumption"]
    ].sum(axis=1, min_count=2)

    operational_columns = [
        "rb_utilization",
        "rrc_users",
        "total_active_users",
        "total_traffic_mb",
        "cqi_composite",
        "mimo_rank_effective",
    ]
    result["operational_nonzero_count"] = (
        result[operational_columns].fillna(0).gt(0).sum(axis=1).astype("int8")
    )
    return result


def _load_raw_dataset(path: str | Path | None = None) -> pd.DataFrame:
    source = resolve_source_path(path)
    raw = pd.read_csv(source, low_memory=False)
    data, audit = normalize_live_pm_frame(raw)
    if audit["source_rows"] != len(data):
        raise ValueError(
            "Evidence review requires a one-to-one clean source; rerun the data audit."
        )
    for column in MODEL_FEATURES:
        data[column] = data[column].astype("float32")
    return data


def _load_candidate_scores(
    path: str | Path = BENCHMARK_SCORES_PATH,
    chunksize: int = 200_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Three-model score file not found: {source}. Run the Model A benchmark first."
        )

    candidate_parts: list[pd.DataFrame] = []
    cell_counts: Counter[tuple[str, int]] = Counter()
    cell_candidates: Counter[tuple[str, int]] = Counter()
    seasonal_counts: Counter[tuple[str, int, str, int]] = Counter()
    seasonal_candidates: Counter[tuple[str, int, str, int]] = Counter()
    total_rows = 0
    vote_distribution: Counter[int] = Counter()

    for chunk in pd.read_csv(source, usecols=SCORE_COLUMNS, chunksize=chunksize):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk["sector"] = pd.to_numeric(chunk["sector"], errors="raise").astype(
            "int16"
        )
        chunk["base_station"] = chunk["base_station"].astype("string")
        for column in MODEL_FLAG_COLUMNS:
            chunk[column] = chunk[column].astype("int8")
        for column in MODEL_SCORE_COLUMNS:
            chunk[column] = chunk[column].astype("float32")
        chunk["model_vote_count"] = chunk[MODEL_FLAG_COLUMNS].sum(axis=1).astype(
            "int8"
        )
        chunk["day_type"] = _day_type(chunk["timestamp"])
        chunk["slot_index"] = _slot_index(chunk["timestamp"])

        total_rows += len(chunk)
        vote_distribution.update(
            {int(key): int(value) for key, value in chunk["model_vote_count"].value_counts().items()}
        )
        for key, size in chunk.groupby(CELL_KEYS, observed=True).size().items():
            normalized = (str(key[0]), int(key[1]))
            cell_counts[normalized] += int(size)
        flagged = chunk["model_vote_count"].gt(0)
        for key, size in chunk.loc[flagged].groupby(CELL_KEYS, observed=True).size().items():
            normalized = (str(key[0]), int(key[1]))
            cell_candidates[normalized] += int(size)
        for key, size in chunk.groupby(SEASONAL_KEYS, observed=True).size().items():
            normalized = (str(key[0]), int(key[1]), str(key[2]), int(key[3]))
            seasonal_counts[normalized] += int(size)
        for key, size in (
            chunk.loc[flagged].groupby(SEASONAL_KEYS, observed=True).size().items()
        ):
            normalized = (str(key[0]), int(key[1]), str(key[2]), int(key[3]))
            seasonal_candidates[normalized] += int(size)
        candidate_parts.append(chunk.loc[flagged].copy())

    candidates = pd.concat(candidate_parts, ignore_index=True)
    candidates["cell_candidate_rate"] = [
        cell_candidates[(str(station), int(sector))]
        / cell_counts[(str(station), int(sector))]
        for station, sector in zip(candidates["base_station"], candidates["sector"])
    ]
    candidates["seasonal_candidate_rate"] = [
        seasonal_candidates[
            (str(station), int(sector), str(day_type), int(slot))
        ]
        / seasonal_counts[(str(station), int(sector), str(day_type), int(slot))]
        for station, sector, day_type, slot in zip(
            candidates["base_station"],
            candidates["sector"],
            candidates["day_type"],
            candidates["slot_index"],
        )
    ]
    candidates["cell_candidate_rate"] = candidates["cell_candidate_rate"].astype(
        "float32"
    )
    candidates["seasonal_candidate_rate"] = candidates[
        "seasonal_candidate_rate"
    ].astype("float32")
    return candidates, {
        "rows": total_rows,
        "union_candidates": len(candidates),
        "vote_distribution": {
            str(key): int(value) for key, value in sorted(vote_distribution.items())
        },
    }


def _flatten_quantiles(quantiles: pd.DataFrame, prefix: str) -> pd.DataFrame:
    quantiles = quantiles.copy()
    quantiles.columns = [
        f"{feature}__{prefix}_q{int(level * 100):02d}"
        for feature, level in quantiles.columns
    ]
    return quantiles.reset_index()


def _quantile_table(
    data: pd.DataFrame,
    keys: list[str],
    prefix: str,
) -> pd.DataFrame:
    grouped = data.groupby(keys, observed=True, sort=False)
    quantiles = grouped[BASELINE_FEATURES].quantile(QUANTILES).unstack(level=-1)
    result = _flatten_quantiles(quantiles, prefix)
    sizes = grouped.size().rename(f"{prefix}_baseline_rows").reset_index()
    return result.merge(sizes, on=keys, how="left", validate="one_to_one")


def build_training_baselines(
    training: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    seasonal = _quantile_table(training, SEASONAL_KEYS, "seasonal")
    cell = _quantile_table(training, CELL_KEYS, "cell")
    global_quantiles = training[BASELINE_FEATURES].quantile(QUANTILES)
    global_stats = {
        feature: {
            f"q{int(level * 100):02d}": float(global_quantiles.loc[level, feature])
            for level in QUANTILES
        }
        for feature in BASELINE_FEATURES
    }
    return seasonal, cell, global_stats


def attach_training_baselines(
    candidates: pd.DataFrame,
    seasonal: pd.DataFrame,
    cell: pd.DataFrame,
    global_stats: dict[str, dict[str, float]],
) -> pd.DataFrame:
    result = candidates.merge(
        seasonal, on=SEASONAL_KEYS, how="left", validate="many_to_one"
    )
    result = result.merge(cell, on=CELL_KEYS, how="left", validate="many_to_one")
    seasonal_valid = result["seasonal_baseline_rows"].fillna(0).ge(
        MIN_SEASONAL_BASELINE_ROWS
    )
    result["baseline_scope"] = np.where(
        seasonal_valid, "cell_daytype_timeslot", "cell_fallback"
    )

    derived_columns: dict[str, pd.Series | float] = {}
    for feature in BASELINE_FEATURES:
        local_quantiles: dict[str, pd.Series] = {}
        for level in QUANTILES:
            suffix = f"q{int(level * 100):02d}"
            seasonal_column = f"{feature}__seasonal_{suffix}"
            cell_column = f"{feature}__cell_{suffix}"
            output_column = f"{feature}__{suffix}"
            local = result[seasonal_column].where(
                seasonal_valid & result[seasonal_column].notna(),
                result[cell_column],
            )
            local = local.fillna(global_stats[feature][suffix])
            local_quantiles[suffix] = local
            derived_columns[output_column] = local

        local_scale = (local_quantiles["q75"] - local_quantiles["q25"]) / 1.349
        cell_scale = (
            result[f"{feature}__cell_q75"] - result[f"{feature}__cell_q25"]
        ) / 1.349
        global_scale = (
            global_stats[feature]["q75"] - global_stats[feature]["q25"]
        ) / 1.349
        scale = local_scale.where(local_scale.abs().gt(1e-6), cell_scale)
        scale = scale.where(scale.abs().gt(1e-6), global_scale)
        scale = scale.where(scale.abs().gt(1e-6), 1.0)
        derived_columns[f"{feature}__robust_scale"] = scale.astype("float32")
        derived_columns[f"{feature}__robust_z"] = (
            (result[feature] - local_quantiles["q50"]) / scale
        ).astype("float32")
        derived_columns[f"{feature}__global_q25"] = global_stats[feature]["q25"]
        derived_columns[f"{feature}__global_q50"] = global_stats[feature]["q50"]
        derived_columns[f"{feature}__global_q95"] = global_stats[feature]["q95"]

    drop_columns = [
        column
        for column in result.columns
        if "__seasonal_" in column or "__cell_" in column
    ]
    result = result.drop(columns=drop_columns)
    derived = pd.DataFrame(derived_columns, index=result.index)
    return pd.concat([result, derived], axis=1)


def _high_tail(data: pd.DataFrame, feature: str, z: float = ROBUST_Z_TAIL) -> pd.Series:
    return data[feature].ge(data[f"{feature}__q95"]) & data[
        f"{feature}__robust_z"
    ].ge(z)


def _low_tail(data: pd.DataFrame, feature: str, z: float = ROBUST_Z_TAIL) -> pd.Series:
    return data[feature].le(data[f"{feature}__q05"]) & data[
        f"{feature}__robust_z"
    ].le(-z)


def _physical_range_violation(data: pd.DataFrame) -> pd.Series:
    nonnegative_columns = [
        column for column in MODEL_FEATURES if column not in CQI_COLUMNS
    ]
    violation = data[nonnegative_columns].lt(0).any(axis=1)
    violation |= data["rb_utilization"].gt(100)
    violation |= data[CQI_COLUMNS].lt(0).any(axis=1)
    violation |= data[CQI_COLUMNS].gt(15).any(axis=1)
    mimo = data["mimo_rank_dl"]
    violation |= mimo.notna() & mimo.ne(0) & ~mimo.between(1, 4)
    return violation.fillna(False)


def classify_evidence_frame(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    physical_violation = _physical_range_violation(result)
    ru_gap = result["radio_unit_energy_consumption"].isna() | result[
        "radio_unit_energy_consumption"
    ].le(0)
    bb_gap = result["baseband_energy_consumption"].isna() | result[
        "baseband_energy_consumption"
    ].le(0)
    availability_gap = ru_gap & bb_gap & result["operational_nonzero_count"].le(2)
    energy_telemetry_gap = (ru_gap | bb_gap) & ~availability_gap

    rb_threshold = pd.concat(
        [result["rb_utilization__q95"], result["rb_utilization__global_q95"]],
        axis=1,
    ).max(axis=1)
    high_rb = (
        result["rb_utilization"].ge(rb_threshold)
        & result["rb_utilization__robust_z"].ge(2.0)
    )
    high_users = _high_tail(result, "rrc_users", 2.0) | _high_tail(
        result, "total_active_users", 2.0
    )
    low_per_user = _low_tail(result, "traffic_per_active_user_proxy", 1.5)
    congestion = high_rb & high_users & low_per_user & result[
        "total_traffic_mb"
    ].gt(0)
    hotspot = high_rb & high_users & ~low_per_user

    active_radio = (
        result["rrc_users"].gt(result["rrc_users__q25"].clip(lower=1.0))
        | result["total_active_users"].gt(1.0)
    )
    low_cqi = (
        result["valid_cqi_rank_count"].ge(2)
        & _low_tail(result, "cqi_composite", 2.0)
    )
    low_mimo = _low_tail(result, "mimo_rank_effective", 2.0)
    radio_degradation = active_radio & low_cqi & (low_mimo | low_per_user)

    load_low = (
        result["rb_utilization"].le(result["rb_utilization__q25"])
        & result["total_traffic_mb"].le(result["total_traffic_mb__q25"])
    )
    load_high = high_rb | _high_tail(result, "total_traffic_mb", 2.0)
    ru_high_low_load = (
        _high_tail(result, "radio_unit_energy_consumption", 3.0) & load_low
    )
    ru_low_high_load = (
        _low_tail(result, "radio_unit_energy_consumption", 3.0) & load_high
    )
    energy_load_mismatch = ru_high_low_load | ru_low_high_load
    baseband_energy_outlier = _high_tail(
        result, "baseband_energy_consumption", ROBUST_Z_EXTREME
    ) | _low_tail(result, "baseband_energy_consumption", ROBUST_Z_EXTREME)

    active_baseline = result["total_traffic_mb__q50"].gt(
        result["total_traffic_mb__global_q25"]
    )
    service_activity_drop = (
        active_baseline
        & _low_tail(result, "total_traffic_mb", 2.5)
        & result["rrc_users"].le(result["rrc_users__q25"])
        & result["rb_utilization"].le(result["rb_utilization__q25"])
        & ~ru_gap
    )

    connection_counter_spike = (
        (_high_tail(result, "rrc_users", 3.0) | _high_tail(result, "max_rrc_users", 3.0))
        & result["rb_utilization"].le(result["rb_utilization__q50"])
        & result["total_traffic_mb"].le(result["total_traffic_mb__q50"])
    )

    z_columns = [f"{feature}__robust_z" for feature in BASELINE_FEATURES]
    result["max_abs_local_robust_z"] = (
        result[z_columns].abs().replace([np.inf, -np.inf], np.nan).max(axis=1)
    )
    specific_operational = (
        congestion
        | radio_degradation
        | service_activity_drop
        | energy_load_mismatch
        | connection_counter_spike
        | hotspot
    )
    profile_bias = (
        result["model_vote_count"].eq(1)
        & (
            result["seasonal_candidate_rate"].ge(0.50)
            | result["cell_candidate_rate"].ge(0.50)
        )
        & result["max_abs_local_robust_z"].lt(3.0)
        & ~specific_operational
        & ~physical_violation
        & ~availability_gap
    )

    result["evidence_data_quality"] = physical_violation
    result["evidence_availability_gap"] = availability_gap
    result["evidence_energy_telemetry_gap"] = energy_telemetry_gap
    result["evidence_high_resource_load"] = high_rb & high_users
    result["evidence_service_pressure"] = low_per_user
    result["evidence_radio_degradation"] = radio_degradation
    result["evidence_service_activity_drop"] = service_activity_drop
    result["evidence_energy_load_mismatch"] = energy_load_mismatch
    result["evidence_baseband_energy_outlier"] = baseband_energy_outlier
    result["evidence_connection_counter_spike"] = connection_counter_spike
    result["evidence_traffic_hotspot"] = hotspot
    result["evidence_profile_bias"] = profile_bias

    conditions = [
        physical_violation,
        availability_gap,
        congestion & radio_degradation,
        congestion,
        radio_degradation,
        service_activity_drop,
        energy_load_mismatch,
        connection_counter_spike,
        hotspot,
        energy_telemetry_gap,
        profile_bias,
    ]
    choices = [
        "data_quality_violation_candidate",
        "availability_or_measurement_gap_candidate",
        "congestion_with_radio_degradation_candidate",
        "resource_congestion_risk_candidate",
        "radio_performance_degradation_candidate",
        "service_activity_drop_candidate",
        "energy_load_mismatch_candidate",
        "connection_counter_spike_candidate",
        "traffic_hotspot_candidate",
        "energy_telemetry_gap_candidate",
        "global_model_profile_bias_candidate",
    ]
    result["proxy_fault_class"] = np.select(
        conditions, choices, default="multivariate_unresolved_candidate"
    )
    result["proxy_fault_class_zh"] = result["proxy_fault_class"].map(CLASS_LABELS)

    evidence_columns = [
        column for column in result.columns if column.startswith("evidence_")
    ]
    result["evidence_dimension_count"] = result[evidence_columns].sum(axis=1).astype(
        "int8"
    )
    evidence_names = [column.removeprefix("evidence_") for column in evidence_columns]
    result["secondary_evidence"] = [
        ";".join(
            name for name, present in zip(evidence_names, values) if bool(present)
        )
        or "detector_only"
        for values in result[evidence_columns].itertuples(index=False, name=None)
    ]
    result["classification_boundary"] = result["proxy_fault_class"].map(
        CLASS_BOUNDARIES
    )
    result["label_status"] = "weak_supervision_proxy_not_ground_truth"
    result["ground_truth_label"] = pd.NA
    result["confirmed_fault"] = False
    return result


def build_evidence_events(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = rows.sort_values(
        ["base_station", "sector", "proxy_fault_class", "timestamp"]
    ).reset_index(drop=True)
    group_keys = ["base_station", "sector", "proxy_fault_class"]
    gaps = ordered.groupby(group_keys, observed=True)["timestamp"].diff()
    ordered["_new_event"] = gaps.ne(pd.Timedelta(minutes=15))
    ordered["_event_sequence"] = ordered.groupby(
        group_keys, observed=True
    )["_new_event"].cumsum()

    event_group_keys = [*group_keys, "_event_sequence"]
    evidence_columns = [
        column for column in ordered.columns if column.startswith("evidence_")
    ]
    aggregations: dict[str, Any] = {
        "proxy_fault_class_zh": "first",
        "timestamp": ["min", "max", "size"],
        "split": lambda values: ";".join(sorted(set(map(str, values)))),
        "model_vote_count": ["mean", "max"],
        "evidence_dimension_count": "max",
        "seasonal_candidate_rate": "max",
        "cell_candidate_rate": "max",
        "rb_utilization": "mean",
        "rrc_users": "mean",
        "total_traffic_mb": "mean",
        "traffic_per_active_user_proxy": "mean",
        "cqi_composite": "mean",
        "mimo_rank_effective": "mean",
        "radio_unit_energy_consumption": "mean",
        "classification_boundary": "first",
    }
    for column in MODEL_SCORE_COLUMNS:
        aggregations[column] = "max"
    for column in evidence_columns:
        aggregations[column] = "max"

    events = ordered.groupby(event_group_keys, observed=True).agg(aggregations)
    events.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in events.columns
    ]
    events = events.reset_index()
    events = events.rename(
        columns={
            "proxy_fault_class_zh_first": "proxy_fault_class_zh",
            "timestamp_min": "event_start",
            "timestamp_max": "event_end",
            "timestamp_size": "event_windows",
            "split_<lambda>": "split",
            "model_vote_count_mean": "mean_model_votes",
            "model_vote_count_max": "max_model_votes",
            "evidence_dimension_count_max": "max_evidence_dimensions",
            "seasonal_candidate_rate_max": "seasonal_candidate_rate",
            "cell_candidate_rate_max": "cell_candidate_rate",
            "rb_utilization_mean": "mean_rb_utilization",
            "rrc_users_mean": "mean_rrc_users",
            "total_traffic_mb_mean": "mean_total_traffic_mb",
            "traffic_per_active_user_proxy_mean": "mean_traffic_per_active_user_proxy",
            "cqi_composite_mean": "mean_cqi_composite",
            "mimo_rank_effective_mean": "mean_mimo_rank_effective",
            "radio_unit_energy_consumption_mean": "mean_radio_unit_energy_consumption",
            "classification_boundary_first": "classification_boundary",
        }
    )
    for column in MODEL_SCORE_COLUMNS:
        events = events.rename(columns={f"{column}_max": f"max_{column}"})
    for column in evidence_columns:
        events = events.rename(columns={f"{column}_max": column})

    events = events.sort_values(
        ["event_start", "base_station", "sector", "proxy_fault_class"]
    ).reset_index(drop=True)
    events["event_id"] = [f"A-EV-{index:06d}" for index in range(1, len(events) + 1)]
    events["duration_minutes"] = events["event_windows"].astype(int) * 15

    direct_class = events["proxy_fault_class"].isin(
        [
            "data_quality_violation_candidate",
            "availability_or_measurement_gap_candidate",
            "energy_telemetry_gap_candidate",
            "global_model_profile_bias_candidate",
        ]
    )
    high = (
        events["event_windows"].ge(2)
        & events["max_model_votes"].ge(2)
        & events["max_evidence_dimensions"].ge(3)
    ) | (direct_class & events["event_windows"].ge(2))
    medium = (
        events["max_model_votes"].ge(2)
        | events["event_windows"].ge(2)
        | events["max_evidence_dimensions"].ge(2)
    )
    events["proxy_confidence"] = np.select(
        [high, medium], ["high", "medium"], default="low"
    )
    events["label_status"] = "weak_supervision_proxy_not_ground_truth"
    events["confirmed_fault"] = False

    event_lookup = events[
        [*event_group_keys, "event_id", "duration_minutes", "proxy_confidence"]
    ]
    ordered = ordered.merge(
        event_lookup, on=event_group_keys, how="left", validate="many_to_one"
    )
    ordered = ordered.drop(columns=["_new_event", "_event_sequence"])
    events = events.drop(columns=["_event_sequence"])
    return ordered, events


def _safe_number(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: _safe_number(value) for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def build_class_profiles(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    profile_features = [
        "rb_utilization",
        "rrc_users",
        "total_active_users",
        "total_traffic_mb",
        "traffic_per_active_user_proxy",
        "cqi_composite",
        "mimo_rank_effective",
        "radio_unit_energy_consumption",
        "baseband_energy_consumption",
        "model_vote_count",
    ]
    records = []
    for class_name, class_label in CLASS_LABELS.items():
        subset = rows.loc[rows["proxy_fault_class"].eq(class_name)]
        event_subset = events.loc[events["proxy_fault_class"].eq(class_name)]
        record: dict[str, Any] = {
            "proxy_fault_class": class_name,
            "proxy_fault_class_zh": class_label,
            "rows": len(subset),
            "events": len(event_subset),
            "row_share": len(subset) / len(rows) if len(rows) else 0.0,
            "high_confidence_events": int(
                event_subset["proxy_confidence"].eq("high").sum()
            ),
            "median_event_minutes": (
                float(event_subset["duration_minutes"].median())
                if len(event_subset)
                else np.nan
            ),
            "q95_event_minutes": (
                float(event_subset["duration_minutes"].quantile(0.95))
                if len(event_subset)
                else np.nan
            ),
            "max_event_minutes": (
                int(event_subset["duration_minutes"].max())
                if len(event_subset)
                else 0
            ),
        }
        for feature in profile_features:
            numeric = pd.to_numeric(subset[feature], errors="coerce").dropna()
            record[f"{feature}_q25"] = (
                float(numeric.quantile(0.25)) if len(numeric) else np.nan
            )
            record[f"{feature}_median"] = (
                float(numeric.median()) if len(numeric) else np.nan
            )
            record[f"{feature}_q75"] = (
                float(numeric.quantile(0.75)) if len(numeric) else np.nan
            )
        records.append(record)
    return pd.DataFrame(records)


def _write_report(summary: dict[str, Any]) -> None:
    def format_number(value: Any) -> str:
        return "NA" if value is None else f"{float(value):.2f}"

    class_lines = []
    for item in summary["class_distribution"]:
        class_lines.append(
            f"| {item['proxy_fault_class_zh']} | {item['rows']:,} | "
            f"{item['events']:,} | {item['row_share']:.2%} |"
        )
    reference_lines = [
        f"- [{item['title']}]({item['url']}): {item['use']}" for item in REFERENCES
    ]
    profile_lines = []
    for item in summary["class_profiles"]:
        if not item["rows"]:
            continue
        profile_lines.append(
            f"| {item['proxy_fault_class_zh']} | "
            f"{format_number(item['rb_utilization_median'])} | "
            f"{format_number(item['rrc_users_median'])} | "
            f"{format_number(item['total_traffic_mb_median'])} | "
            f"{format_number(item['cqi_composite_median'])} | "
            f"{format_number(item['mimo_rank_effective_median'])} | "
            f"{format_number(item['radio_unit_energy_consumption_median'])} |"
        )
    report = f"""# Model A 文献约束证据审查报告

## 结论边界

- 本报告分析三种无监督算法的并集候选，共 {summary['candidate_rows']:,} 条。
- 所有分类都是代理标签/故障候选，不是真实告警，不写入人工确认标签表。
- 因缺少独立真实标签，本报告不计算 Accuracy、Precision、Recall、F1 或 ROC-AUC。
- 现有字段不能科学区分弱覆盖与干扰，也不能确认硬件、传输、切换或邻区根因。

## 方法

1. 仅使用时间切分中的训练段建立基线，验证和测试记录不参与阈值估计。
2. 基线按“基站-扇区、工作日/周末、一天内 15 分钟时槽”分组；每组少于 {MIN_SEASONAL_BASELINE_ROWS} 条时回退到同小区基线。
3. 对每个 KPI 计算训练期 Q05、Q25、中位数、Q75、Q95，稳健尺度为 `(Q75-Q25)/1.349`。
4. 稳健分数为 `z=(当前值-训练中位数)/稳健尺度`；规则同时要求局部尾部分位数和多 KPI 一致证据。
5. 三个模型分别投票；连续相邻的 15 分钟同类候选合并为一个事件。

## 分类结果

| 代理分类 | 记录数 | 事件数 | 候选占比 |
|---|---:|---:|---:|
{chr(10).join(class_lines)}

## 各类数值画像（中位数）

| 代理分类 | RB 利用率 % | RRC 用户 | 流量 MB/15min | CQI 组合值 | MIMO Rank | RU 能耗 Wh/15min |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(profile_lines)}

完整 Q25/中位数/Q75、事件时长和算法投票数据见 `model_a_evidence_class_profiles.csv` 与 JSON 摘要。

## 质量控制

- 原始记录：{summary['dataset_rows']:,} 条；三模型并集候选：{summary['candidate_rows']:,} 条。
- 三模型共同候选：{summary['model_vote_counts'].get('3', 0):,} 条。
- 无法进一步分型：{summary['unresolved_rows']:,} 条，占候选 {summary['unresolved_rate']:.2%}。
- 物理范围违规：{summary['physical_range_violation_rows']:,} 条。
- 代理标签确认状态始终为 `weak_supervision_proxy_not_ground_truth`。

## 无法由本数据确认的类别

- 弱覆盖 vs 干扰：需要 RSRP、RSRQ、SINR、BLER/重传及邻区/路测证据。
- 切换、漏配邻区、越区覆盖：需要切换成功率、邻区表、测量事件和位置轨迹。
- 硬件、平台、传输根因：需要基站告警、设备日志、回传时延/丢包和维护工单。
- 真正的模型准确率：需要与模型独立产生的告警、工单或盲审标签。

## 参考依据

{chr(10).join(reference_lines)}
"""
    EVIDENCE_REPORT_PATH.write_text(report, encoding="utf-8")


def run_model_a_evidence_review(
    source_path: str | Path | None = None,
    score_path: str | Path = BENCHMARK_SCORES_PATH,
) -> dict[str, Any]:
    if not AUDIT_PATH.exists():
        raise FileNotFoundError("Model A data audit is missing; train Model A first.")
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    raw = _load_raw_dataset(source_path)
    raw = derive_evidence_features(raw)
    training = raw.loc[raw["timestamp"].le(pd.Timestamp(audit["train_end"]))].copy()
    seasonal, cell, global_stats = build_training_baselines(training)

    score_candidates, score_summary = _load_candidate_scores(score_path)
    score_candidates = score_candidates.drop(columns=["day_type", "slot_index"])
    candidates = score_candidates.merge(
        raw, on=KEY_COLUMNS, how="left", validate="one_to_one"
    )
    if candidates[MODEL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Some model candidates could not be matched to source KPI rows.")

    candidates = attach_training_baselines(
        candidates, seasonal, cell, global_stats
    )
    candidates = classify_evidence_frame(candidates)
    rows, events = build_evidence_events(candidates)
    class_profiles = build_class_profiles(rows, events)

    class_rows = rows["proxy_fault_class"].value_counts()
    class_events = events["proxy_fault_class"].value_counts()
    distribution = []
    for class_name in CLASS_LABELS:
        row_count = int(class_rows.get(class_name, 0))
        distribution.append(
            {
                "proxy_fault_class": str(class_name),
                "proxy_fault_class_zh": CLASS_LABELS[str(class_name)],
                "rows": row_count,
                "events": int(class_events.get(class_name, 0)),
                "row_share": float(row_count / len(rows)) if len(rows) else 0.0,
                "boundary": CLASS_BOUNDARIES[str(class_name)],
            }
        )

    top_events = events.sort_values(
        ["max_model_votes", "event_windows", "max_evidence_dimensions"],
        ascending=False,
    ).head(30)
    unresolved_rows = int(
        rows["proxy_fault_class"].eq("multivariate_unresolved_candidate").sum()
    )
    summary: dict[str, Any] = {
        "analysis": "Model A literature-constrained weak-supervision evidence review",
        "dataset": audit["dataset"],
        "source_file": audit["source_file"],
        "dataset_rows": int(score_summary["rows"]),
        "training_baseline_rows": len(training),
        "candidate_scope": "union of Isolation Forest, robust Z-score and autoencoder",
        "candidate_rows": len(rows),
        "candidate_events": len(events),
        "model_vote_counts": {
            str(key): int(value)
            for key, value in rows["model_vote_count"].value_counts().sort_index().items()
        },
        "score_file_vote_distribution_all_rows": score_summary["vote_distribution"],
        "class_distribution": distribution,
        "class_profiles": _records(class_profiles),
        "confidence_distribution": {
            str(key): int(value)
            for key, value in events["proxy_confidence"].value_counts().items()
        },
        "split_distribution": {
            str(key): int(value) for key, value in rows["split"].value_counts().items()
        },
        "baseline_scope_distribution": {
            str(key): int(value)
            for key, value in rows["baseline_scope"].value_counts().items()
        },
        "evidence_flag_counts": {
            column.removeprefix("evidence_"): int(rows[column].sum())
            for column in rows.columns
            if column.startswith("evidence_")
        },
        "algorithm_vote_by_class": _records(
            rows.pivot_table(
                index="proxy_fault_class",
                columns="model_vote_count",
                values="timestamp",
                aggfunc="size",
                fill_value=0,
            )
            .rename(columns=lambda value: f"vote_{int(value)}")
            .reset_index()
        ),
        "unresolved_rows": unresolved_rows,
        "unresolved_rate": float(unresolved_rows / len(rows)),
        "physical_range_violation_rows": int(
            rows["evidence_data_quality"].sum()
        ),
        "baseline": {
            "policy": "chronological training period only",
            "seasonal_group": SEASONAL_KEYS,
            "minimum_seasonal_rows": MIN_SEASONAL_BASELINE_ROWS,
            "quantiles": list(QUANTILES),
            "robust_scale_formula": "(Q75 - Q25) / 1.349",
            "robust_z_formula": "(x - Q50) / robust_scale",
            "threshold_note": (
                "Tail thresholds are transparent engineering rules constrained by "
                "training-only local quantiles; they are not universal 5G fault thresholds."
            ),
            "global_training_quantiles": global_stats,
        },
        "classification_catalog": [
            {
                "proxy_fault_class": key,
                "proxy_fault_class_zh": CLASS_LABELS[key],
                "boundary": CLASS_BOUNDARIES[key],
            }
            for key in CLASS_LABELS
        ],
        "unidentifiable_without_external_evidence": REQUIRED_EXTERNAL_EVIDENCE,
        "references": REFERENCES,
        "top_events": _records(
            top_events[
                [
                    "event_id",
                    "base_station",
                    "sector",
                    "event_start",
                    "event_end",
                    "duration_minutes",
                    "proxy_fault_class",
                    "proxy_fault_class_zh",
                    "proxy_confidence",
                    "max_model_votes",
                    "max_evidence_dimensions",
                ]
            ]
        ),
        "label_status": "weak_supervision_proxy_not_ground_truth",
        "has_ground_truth_labels": False,
        "metrics_locked": ["accuracy", "precision", "recall", "f1", "roc_auc"],
        "scientific_boundary": (
            "The automated review replaces manual triage, not independent ground truth. "
            "No row is a confirmed fault until matched to external alarms, work orders, "
            "equipment logs or an independent blind review."
        ),
        "outputs": {
            "row_labels": str(EVIDENCE_ROWS_PATH),
            "events": str(EVIDENCE_EVENTS_PATH),
            "class_profiles": str(EVIDENCE_CLASS_PROFILES_PATH),
            "summary": str(EVIDENCE_SUMMARY_PATH),
            "report": str(EVIDENCE_REPORT_PATH),
        },
    }

    EVIDENCE_ROWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_columns = [
        *KEY_COLUMNS,
        "split",
        *MODEL_FLAG_COLUMNS,
        *MODEL_SCORE_COLUMNS,
        "model_vote_count",
        "event_id",
        "duration_minutes",
        "proxy_fault_class",
        "proxy_fault_class_zh",
        "proxy_confidence",
        "secondary_evidence",
        "evidence_dimension_count",
        "baseline_scope",
        "seasonal_candidate_rate",
        "cell_candidate_rate",
        "max_abs_local_robust_z",
        *MODEL_FEATURES,
        "total_traffic_mb",
        "total_active_users",
        "traffic_per_active_user_proxy",
        "cqi_composite",
        "valid_cqi_rank_count",
        "mimo_rank_effective",
        "energy_total_wh",
        *[column for column in rows.columns if column.startswith("evidence_")],
        *[f"{feature}__robust_z" for feature in BASELINE_FEATURES],
        "classification_boundary",
        "label_status",
        "confirmed_fault",
        "ground_truth_label",
    ]
    rows[output_columns].to_csv(
        EVIDENCE_ROWS_PATH, index=False, encoding="utf-8", compression="gzip"
    )
    events.to_csv(EVIDENCE_EVENTS_PATH, index=False, encoding="utf-8-sig")
    class_profiles.to_csv(
        EVIDENCE_CLASS_PROFILES_PATH, index=False, encoding="utf-8-sig"
    )
    EVIDENCE_SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    _write_report(summary)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_model_a_evidence_review(), ensure_ascii=False, indent=2))
