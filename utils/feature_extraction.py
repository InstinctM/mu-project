"""Sliding-window ML feature extraction, event-to-window labeling, and dataset assembly."""

from __future__ import annotations

import numpy as np
import pandas as pd


def extract_window_features(
    dataframe,
    time_values,
    window_seconds=2.0,
    stride_seconds=1.0,
    speed_column=None,
    gps_yaw_rate_column=None,
    ax_col="Acc X Linear (m/s^2) LPF",
    ay_col="Acc Y Linear (m/s^2) LPF",
    az_col="Acc Z Linear (m/s^2)",
    jx_col="Jerk X LPF (m/s^3)",
    jy_col="Jerk Y LPF (m/s^3)",
    yaw_col="Ang Rate Z Bias-Corrected (deg/s) LPF",
    yaw_acc_col="Yaw Ang Acc LPF (deg/s^2)",
):
    """Extract fixed-time sliding-window statistical & kinematic features for ML pipelines."""
    t = np.asarray(time_values, dtype=float)
    median_dt = float(np.median(np.diff(t)))
    win_len = max(2, int(round(window_seconds / median_dt)))
    step = max(1, int(round(stride_seconds / median_dt)))

    ax = dataframe[ax_col].to_numpy(dtype=float)
    ay = dataframe[ay_col].to_numpy(dtype=float)
    az = dataframe[az_col].to_numpy(dtype=float)
    jx = dataframe[jx_col].to_numpy(dtype=float)
    jy = dataframe[jy_col].to_numpy(dtype=float)
    yaw = dataframe[yaw_col].to_numpy(dtype=float)
    yaw_acc = dataframe[yaw_acc_col].to_numpy(dtype=float)

    speed = pd.to_numeric(dataframe[speed_column], errors="coerce").to_numpy(float) if (speed_column and speed_column in dataframe.columns) else None
    gps_yaw = pd.to_numeric(dataframe[gps_yaw_rate_column], errors="coerce").to_numpy(float) if (gps_yaw_rate_column and gps_yaw_rate_column in dataframe.columns) else None

    rows = []
    for start in range(0, len(t) - win_len + 1, step):
        end = start + win_len
        row = {
            "window_start_time": float(t[start]),
            "window_end_time": float(t[end - 1]),
            "ax_min": float(np.nanmin(ax[start:end])),
            "ax_max": float(np.nanmax(ax[start:end])),
            "ax_mean": float(np.nanmean(ax[start:end])),
            "ax_std": float(np.nanstd(ax[start:end])),
            "ay_abs_max": float(np.nanmax(np.abs(ay[start:end]))),
            "ay_rms": float(np.sqrt(np.nanmean(ay[start:end] ** 2))),
            "az_lin_rms": float(np.sqrt(np.nanmean(az[start:end] ** 2))),
            "jerk_x_rms": float(np.sqrt(np.nanmean(jx[start:end] ** 2))),
            "jerk_x_abs_max": float(np.nanmax(np.abs(jx[start:end]))),
            "jerk_y_rms": float(np.sqrt(np.nanmean(jy[start:end] ** 2))),
            "yaw_rate_abs_max": float(np.nanmax(np.abs(yaw[start:end]))),
            "yaw_acc_rms": float(np.sqrt(np.nanmean(yaw_acc[start:end] ** 2))),
        }
        if speed is not None:
            seg_spd = speed[start:end]
            row["speed_mean_mps"] = float(np.nanmean(seg_spd)) if np.any(np.isfinite(seg_spd)) else np.nan
            row["speed_max_mps"] = float(np.nanmax(seg_spd)) if np.any(np.isfinite(seg_spd)) else np.nan
            if gps_yaw is not None:
                centripetal = seg_spd * np.deg2rad(gps_yaw[start:end])
                row["gps_centripetal_abs_max"] = float(np.nanmax(np.abs(centripetal))) if np.any(np.isfinite(centripetal)) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def label_windows_from_events(
    windows_df,
    events_df,
    min_overlap_seconds=0.10,
    default_label="normal",
):
    """Attach binary event indicators and primary target label to sliding windows."""
    labeled = windows_df.copy()
    if events_df is None or events_df.empty:
        labeled["label"] = default_label
        return labeled

    event_types = sorted(events_df["event_type"].unique())
    w_start = labeled["window_start_time"].to_numpy(float)
    w_end = labeled["window_end_time"].to_numpy(float)

    for etype in event_types:
        sub = events_df[events_df["event_type"] == etype]
        flags = np.zeros(len(labeled), dtype=int)
        for _, ev in sub.iterrows():
            overlap = np.minimum(w_end, float(ev["end_time"])) - np.maximum(w_start, float(ev["start_time"]))
            flags |= (overlap >= min_overlap_seconds).astype(int)
        labeled[f"has_{etype}"] = flags

    primary = np.full(len(labeled), default_label, dtype=object)
    for i in range(len(labeled)):
        active = [etype for etype in event_types if labeled.at[labeled.index[i], f"has_{etype}"] == 1]
        if active:
            primary[i] = active[0]
    labeled["label"] = primary
    return labeled


def build_ml_dataset(
    runs,
    window_seconds=2.0,
    stride_seconds=1.0,
    time_column="Continuous GPS Time (s)",
    min_overlap_seconds=0.10,
    **feature_kwargs,
):
    """Assemble a multi-trip ML feature table preserving run_id for grouped CV splits.

    Parameters
    ----------
    runs : iterable of (run_id, cleaned_df, events_df_or_None)
    """
    all_windows = []
    for run_id, cleaned_df, events_df in runs:
        t = cleaned_df[time_column].to_numpy(dtype=float)
        feats = extract_window_features(
            cleaned_df,
            t,
            window_seconds=window_seconds,
            stride_seconds=stride_seconds,
            **feature_kwargs,
        )
        feats = label_windows_from_events(feats, events_df, min_overlap_seconds=min_overlap_seconds)
        feats.insert(0, "run_id", run_id)
        all_windows.append(feats)
    return pd.concat(all_windows, ignore_index=True) if all_windows else pd.DataFrame()
