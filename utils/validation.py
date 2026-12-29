"""Development-time ground-truth validation helpers (isolated from runtime inputs)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from .imu_preprocessing import zero_phase_butterworth_filter

def find_stationary_intervals(
    reference_dataframe,
    reference_timestamps,
    speed_threshold_mps=0.05,
    minimum_duration_seconds=10.0,
    east_vel_col="East Velocity (m/s)",
    north_vel_col="North Velocity (m/s)",
):
    """
    Find contiguous low-horizontal-speed intervals in reference navigation data.
    """
    t = np.asarray(reference_timestamps, dtype=float)
    ve = pd.to_numeric(reference_dataframe[east_vel_col], errors="coerce").to_numpy(float)
    vn = pd.to_numeric(reference_dataframe[north_vel_col], errors="coerce").to_numpy(float)
    if t.ndim != 1 or len(t) != len(reference_dataframe) or not np.all(np.isfinite(t)):
        raise ValueError("Reference timestamps must be finite and match reference rows.")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Reference timestamps must be strictly increasing.")
    if speed_threshold_mps <= 0 or minimum_duration_seconds < 0:
        raise ValueError("Stationary speed threshold must be positive and minimum duration non-negative.")

    speed = np.hypot(ve, vn)
    stationary = np.isfinite(speed) & (speed < speed_threshold_mps)
    intervals = []
    start = None
    for i, is_stationary in enumerate(stationary):
        if is_stationary and start is None:
            start = i
        is_last = i == len(stationary) - 1
        if start is not None and (not is_stationary or is_last):
            end = i if (is_stationary and is_last) else i - 1
            duration = float(t[end] - t[start])
            if duration >= minimum_duration_seconds:
                segment_speed = speed[start:end + 1]
                intervals.append({
                    "start_ref_index": int(start),
                    "end_ref_index": int(end),
                    "start_time_s": float(t[start]),
                    "end_time_s": float(t[end]),
                    "duration_s": duration,
                    "mean_horizontal_speed_mps": float(np.nanmean(segment_speed)),
                    "max_horizontal_speed_mps": float(np.nanmax(segment_speed)),
                    "n_reference_samples": int(end - start + 1),
                })
            start = None
    return pd.DataFrame(intervals)

def exact_reference_to_imu_indices(imu_timestamps, reference_timestamps, tolerance_seconds=1e-6):
    """
    Map reference timestamps to exact/near-exact IMU row indices without interpolation.
    """
    imu_t = np.asarray(imu_timestamps, dtype=float)
    ref_t = np.asarray(reference_timestamps, dtype=float)
    if np.any(np.diff(imu_t) <= 0) or np.any(np.diff(ref_t) <= 0):
        raise ValueError("Both timestamp arrays must be strictly increasing.")
    indices = np.searchsorted(imu_t, ref_t)
    valid = indices < len(imu_t)
    matched = np.zeros(len(ref_t), dtype=bool)
    matched[valid] = np.isclose(imu_t[indices[valid]], ref_t[valid], atol=tolerance_seconds, rtol=0.0)
    if not np.all(matched):
        raise ValueError(f"Only {matched.sum()}/{len(ref_t)} reference timestamps match IMU timestamps within {tolerance_seconds:g} s.")
    return indices

def wrapped_angle_difference_deg(angle_deg, reference_deg):
    """
    Return the signed shortest angular difference in degrees, in [-180, 180).
    """
    difference = np.asarray(angle_deg, dtype=float) - np.asarray(reference_deg, dtype=float)
    return (difference + 180.0) % 360.0 - 180.0

def evaluate_attitude_against_reference(
    est_roll_deg,
    est_pitch_deg,
    ref_df,
    ref_to_imu_idx,
    eval_mask=None,
    roll_col="Roll (deg)",
    pitch_col="Pitch (deg)",
):
    """
    Compute wrapped Roll/Pitch RMSE and bias against Applanix reference attitude.
    """
    est_r = np.asarray(est_roll_deg, dtype=float)[ref_to_imu_idx]
    est_p = np.asarray(est_pitch_deg, dtype=float)[ref_to_imu_idx]

    ref_r = pd.to_numeric(ref_df[roll_col], errors="coerce").to_numpy(float)
    ref_p = pd.to_numeric(ref_df[pitch_col], errors="coerce").to_numpy(float)

    roll_err = wrapped_angle_difference_deg(est_r, ref_r)
    pitch_err = wrapped_angle_difference_deg(est_p, ref_p)
    mask = np.ones(len(ref_df), dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)

    return {
        "n_eval_samples": int(mask.sum()),
        "roll_rmse_deg": float(np.sqrt(np.nanmean(roll_err[mask] ** 2))),
        "pitch_rmse_deg": float(np.sqrt(np.nanmean(pitch_err[mask] ** 2))),
        "roll_bias_deg": float(np.nanmean(roll_err[mask])),
        "pitch_bias_deg": float(np.nanmean(pitch_err[mask])),
        "roll_rmse_all_deg": float(np.sqrt(np.nanmean(roll_err ** 2))),
        "pitch_rmse_all_deg": float(np.sqrt(np.nanmean(pitch_err ** 2))),
    }

def compute_reference_longitudinal_accel(
    ref_df,
    ref_time,
    savgol_window=9,
    savgol_polyorder=2,
    east_vel_col="East Velocity (m/s)",
    north_vel_col="North Velocity (m/s)",
    heading_col="Heading (deg)",
):
    """
    Derive low-rate longitudinal acceleration from smoothed reference ENU velocities.
    """
    ve = pd.to_numeric(ref_df[east_vel_col], errors="coerce").to_numpy(float)
    vn = pd.to_numeric(ref_df[north_vel_col], errors="coerce").to_numpy(float)
    heading_rad = np.deg2rad(pd.to_numeric(ref_df[heading_col], errors="coerce").to_numpy(float))
    win = min(savgol_window, len(ref_df) if len(ref_df) % 2 == 1 else len(ref_df) - 1)
    if win < 5:
        raise ValueError("Not enough reference samples for smoothed velocity differentiation.")
    ve_smooth = savgol_filter(ve, window_length=win, polyorder=savgol_polyorder)
    vn_smooth = savgol_filter(vn, window_length=win, polyorder=savgol_polyorder)
    ae = np.gradient(ve_smooth, ref_time)
    an = np.gradient(vn_smooth, ref_time)
    return ae * np.sin(heading_rad) + an * np.cos(heading_rad), win

def evaluate_linear_accel_against_reference(
    acc_x_linear,
    imu_time,
    ref_df,
    ref_time,
    ref_to_imu_idx,
    eval_mask=None,
    compare_cutoff_hz=1.0,
    plot=True,
    east_vel_col="East Velocity (m/s)",
    north_vel_col="North Velocity (m/s)",
    heading_col="Heading (deg)",
):
    """
    Compare bandwidth-matched linear Acc X against smoothed reference ENU acceleration.
    """
    ref_ax_long, win = compute_reference_longitudinal_accel(
        ref_df,
        ref_time,
        east_vel_col=east_vel_col,
        north_vel_col=north_vel_col,
        heading_col=heading_col,
    )
    imu_ax_at_ref = zero_phase_butterworth_filter(acc_x_linear, imu_time, cutoff_hz=compare_cutoff_hz, order=4)[ref_to_imu_idx]

    mask = np.ones(len(ref_df), dtype=bool) if eval_mask is None else np.asarray(eval_mask, dtype=bool)
    valid = np.isfinite(ref_ax_long) & np.isfinite(imu_ax_at_ref) & mask
    edge = min(win // 2, max(1, len(ref_df) // 10))
    valid[:edge] = False
    valid[-edge:] = False

    corr = float(np.corrcoef(imu_ax_at_ref[valid], ref_ax_long[valid])[0, 1]) if valid.sum() > 10 else np.nan
    rmse = float(np.sqrt(np.mean((imu_ax_at_ref[valid] - ref_ax_long[valid]) ** 2))) if valid.sum() > 10 else np.nan

    if plot:
        plt.figure(figsize=(14, 4))
        plt.plot(ref_time, ref_ax_long, label="Reference longitudinal acceleration (smoothed ENU)", linewidth=1.0)
        plt.plot(ref_time, imu_ax_at_ref, label=f"IMU Acc X Linear ({compare_cutoff_hz:g} Hz LPF)", linewidth=1.0, alpha=0.85)
        plt.xlabel("Continuous GPS time (s)")
        plt.ylabel("Longitudinal acceleration (m/sÃ‚Â²)")
        plt.title("Low-rate longitudinal acceleration validation diagnostic")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()

    return {"ax_correlation": corr, "ax_rmse_mps2": rmse, "n_compare_samples": int(valid.sum())}


def evaluate_kinematic_cross_validation(
    imu_ax_linear,
    imu_ay_linear,
    imu_gyro_z_dps,
    imu_time,
    ref_time,
    ref_ax_mps2,
    ref_ay_flu_mps2,
    ref_yaw_rate_ccw_dps,
    eval_mask=None,
    compare_cutoff_hz=1.0,
):
    """Compare 1 Hz filtered IMU kinematics at valid reference epochs.

    Reference smoothing is the caller's responsibility. Counts are per channel.
    """
    imu_t = np.asarray(imu_time, dtype=float)
    r_t = np.asarray(ref_time, dtype=float)
    base_mask = (r_t >= imu_t[0]) & (r_t <= imu_t[-1])
    if eval_mask is not None:
        base_mask &= np.asarray(eval_mask, dtype=bool)

    channels = (
        ("Longitudinal Acc (X vs dV/dt)", "m/s^2", imu_ax_linear, ref_ax_mps2),
        ("Lateral FLU Acc (Y vs -v*w)", "m/s^2", imu_ay_linear, ref_ay_flu_mps2),
        ("Yaw Rate ENU (Gyro Z vs -dHeading/dt)", "deg/s", imu_gyro_z_dps, ref_yaw_rate_ccw_dps),
    )

    rows = []
    for label, units, imu_sig, ref_sig in channels:
        imu_lpf = zero_phase_butterworth_filter(imu_sig, imu_t, cutoff_hz=compare_cutoff_hz, order=4)
        imu_at_ref = np.interp(r_t, imu_t, imu_lpf)
        ref_vals = np.asarray(ref_sig, dtype=float)
        valid = base_mask & np.isfinite(imu_at_ref) & np.isfinite(ref_vals)
        if valid.sum() > 10:
            r_val = float(np.corrcoef(imu_at_ref[valid], ref_vals[valid])[0, 1])
            rmse_val = float(np.sqrt(np.mean((imu_at_ref[valid] - ref_vals[valid]) ** 2)))
        else:
            r_val, rmse_val = np.nan, np.nan
        rows.append({
            "metric": label,
            "units": units,
            "r": r_val,
            "rmse": rmse_val,
            "bias": float(np.mean(imu_at_ref[valid] - ref_vals[valid])) if valid.any() else np.nan,
            "p95_abs": float(np.percentile(abs(imu_at_ref[valid] - ref_vals[valid]), 95)) if valid.any() else np.nan,
            "n_samples": int(valid.sum()),
            "n_in_overlap": int(base_mask.sum()),
        })
    return pd.DataFrame(rows)
def gps_quality_summary(gps_df, time_column):
    """Summarize fix availability and gaps between valid fixes."""
    t = pd.to_numeric(gps_df[time_column], errors="coerce").to_numpy(float)
    valid = gps_df["GPS Valid"].fillna(False).to_numpy(bool) & np.isfinite(t)
    gaps = np.diff(t[valid])
    return pd.Series({
        "epochs": len(t), "valid_epochs": int(valid.sum()),
        "valid_fraction": float(valid.mean()) if len(t) else np.nan,
        "median_valid_interval_s": float(np.median(gaps)) if len(gaps) else np.nan,
        "max_valid_gap_s": float(np.max(gaps)) if len(gaps) else np.nan,
    })


def evaluate_gps_against_reference(gps_df, gps_time_column, reference_df, reference_time,
                                   max_gap_seconds=1.0, min_heading_speed_mps=1.0):
    """Compare common ENU columns at reference epochs; origins and clocks must match.

    Optional velocity and course columns are compared only when present.
    Reference independence must be established separately.
    """
    from .gps_preprocessing import align_gps_to_imu_timeline

    ref_t = np.asarray(reference_time, dtype=float)
    pairs = [(c, c) for c in ("East (m)", "North (m)", "Up (m)",
                              "GPS East Vel (m/s)", "GPS North Vel (m/s)",
                              "GPS Up Vel (m/s)") if c in gps_df and c in reference_df]
    if "GPS Course Heading (deg)" in gps_df and "GPS Course Heading (deg)" in reference_df:
        pairs.append(("GPS Course Heading (deg)", "GPS Course Heading (deg)"))
    if not pairs:
        raise ValueError("No common ENU position, velocity or course columns.")
    # Interpolate course on the unit circle to avoid a false 180-degree value
    # when the course crosses north.
    source = gps_df.copy()
    columns = [p[0] for p in pairs if "Heading" not in p[0]]
    if any("Heading" in p[0] for p in pairs):
        angle = np.deg2rad(pd.to_numeric(source["GPS Course Heading (deg)"], errors="coerce"))
        source["_course_sin"], source["_course_cos"] = np.sin(angle), np.cos(angle)
        columns += ["_course_sin", "_course_cos"]
    aligned = align_gps_to_imu_timeline(source, gps_time_column, ref_t, columns, max_gap_seconds)
    if "_course_sin" in aligned:
        aligned["GPS Course Heading (deg)"] = np.rad2deg(
            np.arctan2(aligned["_course_sin"], aligned["_course_cos"])) % 360
    rows = []
    errors = {}
    for col, ref_col in pairs:
        err = aligned[col].to_numpy(float) - pd.to_numeric(reference_df[ref_col], errors="coerce").to_numpy(float)
        if "Heading" in col:
            err = (err + 180) % 360 - 180
            if "GPS Speed (m/s)" in reference_df and "GPS Speed (m/s)" in gps_df:
                speed_aligned = align_gps_to_imu_timeline(
                    gps_df, gps_time_column, ref_t, ["GPS Speed (m/s)"], max_gap_seconds)
                ref_speed = pd.to_numeric(reference_df["GPS Speed (m/s)"], errors="coerce").to_numpy(float)
                gps_speed = speed_aligned["GPS Speed (m/s)"].to_numpy(float)
                err[~np.isfinite(ref_speed) | ~np.isfinite(gps_speed)
                    | (ref_speed < min_heading_speed_mps) | (gps_speed < min_heading_speed_mps)] = np.nan
            else:
                err[:] = np.nan  # course is undefined without a speed check
        errors[col] = err
        finite = err[np.isfinite(err)]
        rows.append({"metric": col, "n": len(finite),
                     "bias": float(np.mean(finite)) if len(finite) else np.nan,
                     "rmse": float(np.sqrt(np.mean(finite ** 2))) if len(finite) else np.nan,
                     "p95_abs": float(np.percentile(abs(finite), 95)) if len(finite) else np.nan})
    if "East (m)" in errors and "North (m)" in errors:
        horizontal = np.hypot(errors["East (m)"], errors["North (m)"])
        h = horizontal[np.isfinite(horizontal)]
        rows.append({"metric": "Horizontal position (m)", "n": len(h), "bias": np.nan,
                     "rmse": float(np.sqrt(np.mean(h ** 2))) if len(h) else np.nan,
                     "p95_abs": float(np.percentile(h, 95)) if len(h) else np.nan})
    return pd.DataFrame(rows)
