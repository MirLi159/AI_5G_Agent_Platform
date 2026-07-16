from __future__ import annotations

import numpy as np
import pandas as pd


def apply_k_of_n(
    flags: np.ndarray | pd.Series,
    groups: np.ndarray | pd.Series,
    window: int,
    required: int,
) -> np.ndarray:
    if window < 1 or required < 1 or required > window:
        raise ValueError("Persistence requires 1 <= required <= window")
    frame = pd.DataFrame(
        {
            "flag": np.asarray(flags, dtype=np.int8),
            "group": np.asarray(groups, dtype=object),
        }
    )
    counts = frame.groupby("group", sort=False)["flag"].transform(
        lambda values: values.rolling(window, min_periods=1).sum()
    )
    return counts.ge(required).to_numpy(dtype=np.int8)


def _event_ranges(flags: np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(flags, dtype=np.int8)
    if not len(values):
        return []
    starts = np.flatnonzero((values == 1) & np.r_[True, values[:-1] == 0])
    ends = np.flatnonzero((values == 1) & np.r_[values[1:] == 0, True])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def event_metrics(
    data: pd.DataFrame,
    label_column: str = "label",
    prediction_column: str = "ml_is_anomaly",
    group_column: str = "run_id",
    timestamp_column: str = "timestamp",
) -> dict:
    required = {label_column, prediction_column, timestamp_column}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Event evaluation is missing: " + ", ".join(sorted(missing)))

    frame = data.copy()
    if group_column not in frame:
        frame[group_column] = "input"
    frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
    frame = frame.dropna(subset=[timestamp_column]).sort_values(
        [group_column, timestamp_column]
    )

    true_events = 0
    predicted_events = 0
    matched_true_events = 0
    matched_predicted_events = 0
    delays = []
    observed_seconds = 0.0
    for _, run in frame.groupby(group_column, sort=False):
        labels = run[label_column].to_numpy(dtype=np.int8)
        predictions = run[prediction_column].to_numpy(dtype=np.int8)
        timestamps = run[timestamp_column].reset_index(drop=True)
        truth = _event_ranges(labels)
        predicted = _event_ranges(predictions)
        true_events += len(truth)
        predicted_events += len(predicted)
        if len(timestamps) > 1:
            observed_seconds += max(
                0.0,
                float((timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds()),
            )

        matched_predictions: set[int] = set()
        for true_start, true_end in truth:
            overlaps = [
                index
                for index, (pred_start, pred_end) in enumerate(predicted)
                if pred_start <= true_end and pred_end >= true_start
            ]
            if not overlaps:
                continue
            matched_true_events += 1
            matched_predictions.update(overlaps)
            first_detection = min(
                max(predicted[index][0], true_start) for index in overlaps
            )
            delays.append(
                max(
                    0.0,
                    float(
                        (
                            timestamps.iloc[first_detection]
                            - timestamps.iloc[true_start]
                        ).total_seconds()
                    ),
                )
            )
        matched_predicted_events += len(matched_predictions)

    precision = matched_predicted_events / predicted_events if predicted_events else 0.0
    recall = matched_true_events / true_events if true_events else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    false_alarm_events = predicted_events - matched_predicted_events
    observed_hours = observed_seconds / 3600.0
    return {
        "true_events": int(true_events),
        "predicted_events": int(predicted_events),
        "matched_true_events": int(matched_true_events),
        "matched_predicted_events": int(matched_predicted_events),
        "false_alarm_events": int(false_alarm_events),
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "false_alarms_per_hour": (
            float(false_alarm_events / observed_hours) if observed_hours > 0 else None
        ),
        "median_detection_delay_seconds": (
            float(np.median(delays)) if delays else None
        ),
        "observed_hours": float(observed_hours),
    }


def event_summary(
    data: pd.DataFrame,
    flag_column: str = "ml_is_anomaly",
    group_column: str = "run_id",
    timestamp_column: str = "timestamp",
) -> dict:
    frame = data.copy()
    if group_column not in frame:
        frame[group_column] = "input"
    frame[timestamp_column] = pd.to_datetime(frame[timestamp_column], errors="coerce")
    frame = frame.dropna(subset=[timestamp_column]).sort_values(
        [group_column, timestamp_column]
    )
    event_count = 0
    durations = []
    for _, run in frame.groupby(group_column, sort=False):
        timestamps = run[timestamp_column].reset_index(drop=True)
        for start, end in _event_ranges(run[flag_column].to_numpy(dtype=np.int8)):
            event_count += 1
            durations.append(
                max(0.0, float((timestamps.iloc[end] - timestamps.iloc[start]).total_seconds()))
            )
    return {
        "event_count": int(event_count),
        "median_event_duration_seconds": float(np.median(durations)) if durations else 0.0,
        "maximum_event_duration_seconds": float(np.max(durations)) if durations else 0.0,
    }
