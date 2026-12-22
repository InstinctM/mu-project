"""Dataset loading, continuous GPS time construction, and quality-audit helpers."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Weeks in seconds: 60*60*24*7
GPS_WEEK_SECONDS = 604800.0

DEFAULT_IMU_COLUMNS = [
    "Acc X (m/s^2)",
    "Acc Y (m/s^2)",
    "Acc Z (m/s^2)",
    "Ang Rate X (deg/s)",
    "Ang Rate Y (deg/s)",
    "Ang Rate Z (deg/s)",
]

DEFAULT_TIME_COLUMN = "GPS TOW (s)"
DEFAULT_WEEK_COLUMN = "GPS Week"

def build_continuous_gps_time(dataframe, time_column=DEFAULT_TIME_COLUMN, week_column=DEFAULT_WEEK_COLUMN):
    """
    Build a continuous time array (seconds) handling GPS Week rollovers.
    """
    tow = pd.to_numeric(dataframe[time_column], errors="coerce").to_numpy(dtype=float)
    if week_column and week_column in dataframe.columns:
        weeks = pd.to_numeric(dataframe[week_column], errors="coerce").to_numpy(dtype=float)
        if np.all(np.isfinite(weeks)):
            base_week = float(weeks[0])
            return (weeks - base_week) * GPS_WEEK_SECONDS + tow
    return tow

def load_imu_csv(path, time_column=DEFAULT_TIME_COLUMN, week_column=DEFAULT_WEEK_COLUMN, imu_columns=None, continuous_time_column="Continuous GPS Time (s)"):
    """
    Load an IMU CSV file, validate schema, and construct a continuous GPS time axis.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"IMU dataset not found: {csv_path.resolve()}")

    columns = list(DEFAULT_IMU_COLUMNS if imu_columns is None else imu_columns)
    dataframe = pd.read_csv(csv_path)
    dataframe.columns = dataframe.columns.str.strip()

    missing = [c for c in [time_column, *columns] if c not in dataframe.columns]
    if missing:
        raise KeyError(f"Missing expected IMU columns in {csv_path.name}: {missing}")

    time_values = build_continuous_gps_time(dataframe, time_column=time_column, week_column=week_column)
    if not np.all(np.isfinite(time_values)):
        raise ValueError("Timestamp column contains missing or non-finite values.")
    if np.any(np.diff(time_values) <= 0):
        raise ValueError("Timestamps are not strictly increasing even after GPS Week unwrapping.")

    dataframe[continuous_time_column] = time_values
    return dataframe, time_values

def load_reference_csv(path, time_column=DEFAULT_TIME_COLUMN, week_column=DEFAULT_WEEK_COLUMN, required_columns=None):
    """
    Load an Applanix reference CSV file for development-time validation only.
    Only used for PPC Dataset.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Reference dataset not found: {csv_path.resolve()}")

    req = required_columns or [time_column, "East Velocity (m/s)", "North Velocity (m/s)", "Roll (deg)", "Pitch (deg)", "Heading (deg)"]
    ref_df = pd.read_csv(csv_path)
    ref_df.columns = ref_df.columns.str.strip()
    missing = [c for c in req if c not in ref_df.columns]
    if missing:
        raise KeyError(f"Missing expected reference columns in {csv_path.name}: {missing}")

    ref_time = build_continuous_gps_time(ref_df, time_column=time_column, week_column=week_column)
    return ref_df, ref_time

def inspect_timestamps(timestamps, gap_factor=1.5):
    """
    Summarise timestamp validity and observed sampling intervals.
    """
    if gap_factor <= 1:
        raise ValueError("gap_factor must be greater than 1.")
    t = np.asarray(timestamps, dtype=float)
    finite_t = np.isfinite(t)
    dt = np.diff(t)
    finite_dt = dt[np.isfinite(dt)]
    positive_dt = finite_dt[finite_dt > 0]
    if positive_dt.size == 0:
        raise ValueError("No positive timestamp intervals were found.")

    median_dt = float(np.median(positive_dt))
    return {
        "Rows": int(len(t)),
        "Invalid timestamps": int(np.sum(~finite_t)),
        "Non-increasing intervals": int(np.sum(np.isfinite(dt) & (dt <= 0))),
        "Median interval (s)": median_dt,
        "Estimated median sampling rate (Hz)": 1.0 / median_dt,
        "Minimum positive interval (s)": float(np.min(positive_dt)),
        "Maximum positive interval (s)": float(np.max(positive_dt)),
        f"Intervals > {gap_factor:g} x median": int(np.sum(positive_dt > gap_factor * median_dt)),
    }

def inspect_imu_channels(dataframe, imu_columns):
    """
    Report missing values, summary statistics, and stuck-value runs per IMU channel.
    """
    rows = []
    for col in imu_columns:
        vals = pd.to_numeric(dataframe[col], errors="coerce").to_numpy(dtype=float)
        finite_mask = np.isfinite(vals)
        finite_vals = vals[finite_mask]
        zero_diff_count = int(np.sum(np.diff(finite_vals) == 0.0)) if finite_vals.size > 1 else 0
        rows.append({
            "Channel": col,
            "Missing (NaN)": int(np.sum(~finite_mask)),
            "Finite (%)": 100.0 * float(np.mean(finite_mask)),
            "Min": float(np.min(finite_vals)) if finite_vals.size else np.nan,
            "Max": float(np.max(finite_vals)) if finite_vals.size else np.nan,
            "Mean": float(np.mean(finite_vals)) if finite_vals.size else np.nan,
            "Std": float(np.std(finite_vals, ddof=1)) if finite_vals.size > 1 else np.nan,
            "Consecutive identical samples": zero_diff_count,
        })
    return pd.DataFrame(rows)

def plot_imu_channels(dataframe, time_values, columns, stationary_range=None):
    """
    Plot raw IMU channels with an optional shaded stationary calibration window.
    """
    t = np.asarray(time_values, dtype=float)
    for column in columns:
        values = pd.to_numeric(dataframe[column], errors="coerce").to_numpy(dtype=float)
        plt.figure(figsize=(14, 3.0))
        plt.plot(t, values, linewidth=0.7)
        if stationary_range is not None:
            s_idx, e_idx = stationary_range
            plt.axvspan(t[s_idx], t[e_idx - 1], color="green", alpha=0.15, label="Stationary segment")
            plt.legend(loc="upper right")
        plt.xlabel("Time (s)")
        plt.ylabel(column)
        plt.title(f"Raw IMU signal: {column}")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()
