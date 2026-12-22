"""Candidate driving-maneuver detection, context enrichment, and diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .imu_preprocessing import calculate_signal_derivative, scalar_kalman_filter

DEFAULT_EVENT_SPECS = [
    ("harsh_acceleration", "Acc X Linear (m/s^2) LPF", False, 1.5, 1.1, "above", 0.35, 0.05, True),
    ("heavy_braking", "Acc X Linear (m/s^2) LPF", False, -1.5, -1.1, "below", 0.35, 0.05, True),
    ("cornering_lat_pos", "Acc Y Linear (m/s^2) LPF", False, 1.5, 1.1, "above", 0.40, 0.05, True),
    ("cornering_lat_neg", "Acc Y Linear (m/s^2) LPF", False, -1.5, -1.1, "below", 0.40, 0.05, True),
    ("aggressive_yaw", "Ang Rate Z Bias-Corrected (deg/s) LPF", True, 15.0, 12.0, "above", 0.50, 0.05, False),
    ("high_longitudinal_jerk", "Jerk X LPF (m/s^3)", True, 3.0, 2.2, "above", 0.15, 0.03, False),
]


def detect_events_hysteresis(
    signal,
    timestamps,
    enter_threshold,
    exit_threshold,
    direction="above",
    minimum_duration_seconds=0.35,
    maximum_gap_seconds=0.05,
    sign_lock=True,
):
    """Detect threshold events with sign-consistent hysteresis and consistent duration."""
    values = np.asarray(signal, dtype=float)
    time_values = np.asarray(timestamps, dtype=float)
    event_columns = [
        "start_index", "end_index", "peak_index", "start_time", "end_time",
        "duration_s", "minimum", "maximum", "absolute_peak", "mean", "area",
    ]
    if values.ndim != 1 or time_values.ndim != 1 or values.size != time_values.size:
        raise ValueError("signal and timestamps must be 1D arrays of equal length.")
    if values.size == 0:
        return pd.DataFrame(columns=event_columns)
    if not np.all(np.isfinite(time_values)) or np.any(np.diff(time_values) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing.")
    if minimum_duration_seconds < 0 or maximum_gap_seconds < 0:
        raise ValueError("Duration and gap parameters must be non-negative.")

    if direction == "above":
        if exit_threshold > enter_threshold:
            raise ValueError("For direction='above', exit_threshold must be <= enter_threshold.")
        enters = lambda v: v >= enter_threshold
        remains = lambda v: v >= exit_threshold
        breaks_sign = lambda v: sign_lock and (v <= 0.0)
    elif direction == "below":
        if exit_threshold < enter_threshold:
            raise ValueError("For direction='below', exit_threshold must be >= enter_threshold.")
        enters = lambda v: v <= enter_threshold
        remains = lambda v: v <= exit_threshold
        breaks_sign = lambda v: sign_lock and (v >= 0.0)
    else:
        raise ValueError("direction must be 'above' or 'below'.")

    events = []
    start_index = None
    last_active_index = None

    def append_event(start, end):
        if start is None or end is None or end < start:
            return
        segment = values[start:end + 1]
        finite_mask = np.isfinite(segment)
        finite_segment = segment[finite_mask]
        if finite_segment.size == 0:
            return
        duration = float(time_values[end] - time_values[start])
        if duration < minimum_duration_seconds:
            return
        finite_indices = np.flatnonzero(finite_mask)
        peak_local = int(finite_indices[np.argmax(np.abs(finite_segment))])
        area = float(np.trapezoid(finite_segment, x=time_values[start:end + 1][finite_mask])) if finite_segment.size > 1 else 0.0
        events.append({
            "start_index": int(start),
            "end_index": int(end),
            "peak_index": int(start + peak_local),
            "start_time": float(time_values[start]),
            "end_time": float(time_values[end]),
            "duration_s": duration,
            "minimum": float(np.min(finite_segment)),
            "maximum": float(np.max(finite_segment)),
            "absolute_peak": float(np.max(np.abs(finite_segment))),
            "mean": float(np.mean(finite_segment)),
            "area": area,
        })

    for index, value in enumerate(values):
        is_finite = np.isfinite(value)
        if start_index is None:
            if is_finite and enters(value):
                start_index = index
                last_active_index = index
            continue

        if is_finite and remains(value):
            last_active_index = index
        else:
            elapsed = time_values[index] - time_values[last_active_index]
            if (is_finite and breaks_sign(value)) or (elapsed > maximum_gap_seconds):
                append_event(start_index, last_active_index)
                start_index = None
                last_active_index = None
                if is_finite and enters(value):
                    start_index = index
                    last_active_index = index

    if start_index is not None:
        append_event(start_index, last_active_index)

    return pd.DataFrame(events, columns=event_columns)


def enrich_events_with_context(
    events_df,
    cleaned_dataframe,
    event_label,
    acc_z_col="Acc Z Linear (m/s^2)",
    jerk_x_col="Jerk X LPF (m/s^3)",
    yaw_rate_col="Ang Rate Z Bias-Corrected (deg/s) LPF",
):
    """Attach synchronized jerk, yaw rate, and vertical shock context to detected events."""
    if events_df.empty:
        out = events_df.copy()
        out["event_type"] = pd.Series(dtype=str)
        out["max_abs_jerk_x"] = pd.Series(dtype=float)
        out["max_abs_yaw_rate_dps"] = pd.Series(dtype=float)
        out["max_abs_acc_z_linear"] = pd.Series(dtype=float)
        return out

    az_lin = np.abs(cleaned_dataframe[acc_z_col].to_numpy(dtype=float))
    jx = np.abs(cleaned_dataframe[jerk_x_col].to_numpy(dtype=float))
    yaw = np.abs(cleaned_dataframe[yaw_rate_col].to_numpy(dtype=float))

    rows = []
    for _, ev in events_df.iterrows():
        s, e = int(ev["start_index"]), int(ev["end_index"])
        rows.append({
            "event_type": event_label,
            **ev.to_dict(),
            "max_abs_jerk_x": float(np.nanmax(jx[s:e + 1])),
            "max_abs_yaw_rate_dps": float(np.nanmax(yaw[s:e + 1])),
            "max_abs_acc_z_linear": float(np.nanmax(az_lin[s:e + 1])),
        })
    return pd.DataFrame(rows)


def detect_driving_events(
    cleaned_dataframe,
    timestamps,
    event_specs=None,
    acc_z_col="Acc Z Linear (m/s^2)",
    jerk_x_col="Jerk X LPF (m/s^3)",
    yaw_rate_col="Ang Rate Z Bias-Corrected (deg/s) LPF",
):
    """Run multi-axis driving event detection and return a unified enriched DataFrame."""
    specs = DEFAULT_EVENT_SPECS if event_specs is None else event_specs
    frames = []
    for label, col, use_abs, enter_t, exit_t, direction, min_dur, max_gap, sign_lock in specs:
        sig = cleaned_dataframe[col].to_numpy(dtype=float)
        if use_abs:
            sig = np.abs(sig)
        ev_df = detect_events_hysteresis(
            sig, timestamps, enter_t, exit_t, direction, min_dur, max_gap, sign_lock
        )
        enriched = enrich_events_with_context(
            ev_df,
            cleaned_dataframe,
            label,
            acc_z_col=acc_z_col,
            jerk_x_col=jerk_x_col,
            yaw_rate_col=yaw_rate_col,
        )
        if not enriched.empty:
            frames.append(enriched)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def diagnose_kalman_ratios(
    raw_linear_signal,
    timestamps,
    calibrated_r,
    ratios,
    savgol_window_seconds=0.21,
    savgol_polyorder=3,
):
    """Evaluate unique q*dt/R ratios anchored to calibrated stationary variance R."""
    raw = np.asarray(raw_linear_signal, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    median_dt = float(np.median(np.diff(t)))
    valid_raw = np.isfinite(raw)
    raw_rms = float(np.sqrt(np.mean(raw[valid_raw] ** 2)))
    raw_p99 = float(np.percentile(np.abs(raw[valid_raw]), 99))

    rows = []
    for ratio in ratios:
        q_val = float(ratio * calibrated_r / median_dt)
        filt, gains = scalar_kalman_filter(raw, t, q_val, calibrated_r)
        jerk = calculate_signal_derivative(
            filt, t, method="savgol", window_seconds=savgol_window_seconds, polyorder=savgol_polyorder
        )
        mask = valid_raw & np.isfinite(filt)
        filt_rms = float(np.sqrt(np.mean(filt[mask] ** 2)))
        filt_p99 = float(np.percentile(np.abs(filt[mask]), 99))
        valid_gains = gains[np.isfinite(gains)]
        pos_ev = detect_events_hysteresis(filt, t, 1.5, 1.1, "above", minimum_duration_seconds=0.35)
        neg_ev = detect_events_hysteresis(filt, t, -1.5, -1.1, "below", minimum_duration_seconds=0.35)
        rows.append({
            "q_dt_over_R": float(ratio),
            "q_per_second": q_val,
            "calibrated_R": float(calibrated_r),
            "mean_gain": float(np.mean(valid_gains)) if valid_gains.size else np.nan,
            "RMS_retention_pct": 100.0 * filt_rms / raw_rms if raw_rms > 0 else np.nan,
            "P99_retention_pct": 100.0 * filt_p99 / raw_p99 if raw_p99 > 0 else np.nan,
            "jerk_P99_mps3": float(np.nanpercentile(np.abs(jerk), 99)),
            "accel_events": len(pos_ev),
            "braking_events": len(neg_ev),
        })
    return pd.DataFrame(rows)


def plot_event_comparison(timestamps, signal_dict, event_row, title_prefix="", padding_seconds=1.5, ylabel="Signal"):
    """Plot raw linear, Kalman, and LPF signals around a detected event."""
    t = np.asarray(timestamps, dtype=float)
    s_idx = int(event_row["start_index"])
    e_idx = int(event_row["end_index"])
    median_dt = float(np.median(np.diff(t)))
    pad = int(np.ceil(padding_seconds / median_dt))
    p0, p1 = max(0, s_idx - pad), min(len(t), e_idx + pad + 1)

    plt.figure(figsize=(14, 3.8))
    for name, sig in signal_dict.items():
        alpha = 0.30 if "Raw" in name else 1.0
        lw = 0.8 if "Raw" in name else 1.8
        plt.plot(t[p0:p1], np.asarray(sig)[p0:p1], label=name, alpha=alpha, linewidth=lw)
    plt.axvspan(t[s_idx], t[e_idx], color="grey", alpha=0.18, label="Detected event")
    plt.xlabel("Time (s)")
    plt.ylabel(ylabel)
    plt.title(
        f"{title_prefix} | start={event_row['start_time']:.2f} s, "
        f"dur={event_row['duration_s']:.2f} s, peak={event_row['absolute_peak']:.2f}"
    )
    plt.legend(loc="upper right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
