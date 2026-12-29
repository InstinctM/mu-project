"""Stationary calibration, coordinate alignment, and gravity sign-model diagnostics."""

import numpy as np
import pandas as pd

GRAVITY_MPS2 = 9.80665

# Map native sensor frame to right-handed FLU (X: Forward, Y: Left, Z: Up)
FRAME_TO_FLU = {
    "FLU": None,
    "FRD": np.diag([1.0, -1.0, -1.0]), # Front, Right, Up
    "BRU": np.diag([-1.0, -1.0, 1.0]), # Backwards, Right, Up
}

def estimate_stationary_statistics(signal, start_index, end_index):
    """
    Estimate stationary mean, sample variance, and std from a stationary segment.
    """
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional.")
    if not (0 <= start_index < end_index <= len(values)):
        raise ValueError("Require 0 <= start_index < end_index <= len(signal).")

    segment = values[start_index:end_index]
    segment = segment[np.isfinite(segment)]
    if segment.size < 2:
        raise ValueError("The selected segment must contain at least two finite samples.")

    return {
        "n_samples": int(segment.size),
        "mean": float(np.mean(segment)),
        "variance": float(np.var(segment, ddof=1)),
        "std": float(np.std(segment, ddof=1)),
    }

def calibrate_from_stationary_window(dataframe, imu_columns, start_index, end_index):
    """
    Calibrate per-channel stationary means and variances from a single stationary window.

    Suitable for standalone vehicle recordings where no external reference is available.
    """
    means = {}
    variances = {}
    rows = []
    for col in imu_columns:
        stats = estimate_stationary_statistics(
            pd.to_numeric(dataframe[col], errors="coerce").to_numpy(dtype=float),
            start_index,
            end_index,
        )
        means[col] = stats["mean"]
        variances[col] = stats["variance"]
        rows.append({"Channel": col, **stats})
    return means, variances, pd.DataFrame(rows)

def summarize_imu_over_stops(imu_dataframe, imu_timestamps, intervals_dataframe, channels):
    """
    Summarise each IMU channel within each stationary interval.
    """
    t = np.asarray(imu_timestamps, dtype=float)
    rows = []
    for _, interval in intervals_dataframe.iterrows():
        mask = (t >= interval["start_time_s"]) & (t <= interval["end_time_s"])
        row = interval.to_dict()
        row["n_imu_samples"] = int(mask.sum())
        for channel in channels:
            values = pd.to_numeric(imu_dataframe.loc[mask, channel], errors="coerce").to_numpy(float)
            values = values[np.isfinite(values)]
            row[f"{channel} mean"] = float(np.mean(values)) if values.size else np.nan
            row[f"{channel} variance"] = float(np.var(values, ddof=1)) if values.size > 1 else np.nan
            row[f"{channel} std"] = float(np.std(values, ddof=1)) if values.size > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

def estimate_robust_calibration_from_stops(interval_stats_df, acc_columns, gyro_columns):
    """
    Aggregate per-stop gyro biases and channel variances using robust medians.
    """
    gyro_bias = {c: float(np.nanmedian(interval_stats_df[f"{c} mean"])) for c in gyro_columns}
    gyro_spread = {c: float(np.nanstd(interval_stats_df[f"{c} mean"], ddof=1)) for c in gyro_columns}
    
    variances = {}
    for c in [*acc_columns, *gyro_columns]:
        vals = interval_stats_df[f"{c} variance"].to_numpy(float)
        valid = vals[np.isfinite(vals) & (vals > 0)]
        if valid.size:
            variances[c] = float(np.median(valid))
    return gyro_bias, gyro_spread, variances

def rotate_sensor_vectors(vectors, rotation_target_from_source):
    """
    Rotate an N x 3 vector array from a source frame into a target frame.
    """
    values = np.asarray(vectors, dtype=float)
    rotation = np.asarray(rotation_target_from_source, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("vectors must have shape (N, 3).")
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("rotation_target_from_source must be a finite 3 x 3 matrix.")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError("Rotation matrix must be orthonormal.")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError("Rotation matrix must have determinant +1 (proper rotation).")
    return values @ rotation.T

def reference_gravity_projection(roll_deg, pitch_deg, model="FLU", gravity=GRAVITY_MPS2):
    """
    Predict stationary accelerometer gravity components under a candidate sign model.
    """
    roll = np.deg2rad(np.asarray(roll_deg, dtype=float))
    pitch = np.deg2rad(np.asarray(pitch_deg, dtype=float))
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    if model == "FLU":
        return np.column_stack([gravity * sp, gravity * cp * sr, gravity * cp * cr])
    if model == "FRD":
        return np.column_stack([gravity * sp, -gravity * cp * sr, -gravity * cp * cr])
    raise ValueError("model must be 'FLU' or 'FRD'.")

def compare_stationary_accel_sign_models(measured_acceleration, reference_roll_deg, reference_pitch_deg, stationary_mask):
    """
    Compare candidate gravity equations using stationary reference-attitude samples.
    """
    measured = np.asarray(measured_acceleration, dtype=float)
    mask = np.asarray(stationary_mask, dtype=bool)
    if measured.ndim != 2 or measured.shape[1] != 3 or len(mask) != len(measured):
        raise ValueError("measured_acceleration must be N x 3 and stationary_mask length N.")

    rows = []
    bias_by_model = {}
    for model in ["FLU", "FRD"]:
        predicted = reference_gravity_projection(reference_roll_deg, reference_pitch_deg, model)
        valid = mask & np.all(np.isfinite(measured), axis=1) & np.all(np.isfinite(predicted), axis=1)
        if valid.sum() < 10:
            raise ValueError("Too few stationary reference samples for gravity-model comparison.")
        residual = measured[valid] - predicted[valid]
        bias = np.nanmedian(residual, axis=0)
        centered = residual - bias
        component_rms = np.sqrt(np.nanmean(centered ** 2, axis=0))
        rows.append({
            "gravity_model": model,
            "n_stationary_samples": int(valid.sum()),
            "bias_x_mps2": float(bias[0]),
            "bias_y_mps2": float(bias[1]),
            "bias_z_mps2": float(bias[2]),
            "bias_vector_norm_mps2": float(np.linalg.norm(bias)),
            "raw_residual_rms_mps2": float(np.sqrt(np.nanmean(residual ** 2))),
            "centered_residual_rms_mps2": float(np.sqrt(np.nanmean(centered ** 2))),
            "residual_rms_x_mps2": float(component_rms[0]),
            "residual_rms_y_mps2": float(component_rms[1]),
            "residual_rms_z_mps2": float(component_rms[2]),
        })
        bias_by_model[model] = bias
    return pd.DataFrame(rows).sort_values("raw_residual_rms_mps2"), bias_by_model

def get_frame_to_flu(frame="FLU"):
    """
    Return rotation matrix mapping native sensor axes to FLU, or None if already FLU.
    """
    key = str(frame).upper()
    if key not in FRAME_TO_FLU:
        raise ValueError(f"Unsupported IMU frame '{frame}'.")
    rot = FRAME_TO_FLU[key]
    return None if rot is None else rot.copy()

def calibration_metadata(acc_columns, gyro_columns, accel_bias, gyro_bias, variances, accel_to_flu, gyro_to_flu, settings):
    """
    Record native calibration and its FLU representation (gyro in deg/s).
    """
    result = {
        "body_frame": "FLU", "navigation_frame": "ENU", "time_unit": "s",
        "accel_unit": "m/s^2", "gyro_unit": "deg/s",
        "fusion_acceleration": "calibrated specific force, gravity retained",
        "settings": settings,
    }

    for name, columns, bias, rotation in (("accelerometer", acc_columns, accel_bias, accel_to_flu), ("gyroscope", gyro_columns, gyro_bias, gyro_to_flu)):
        native_bias = np.array([bias.get(c, 0.0) for c in columns])
        covariance = np.diag([variances[c] for c in columns])

        if rotation is None:
            rot_list = np.eye(3).tolist()
            flu_bias = native_bias
            flu_cov = covariance
        else:
            rot_arr = np.asarray(rotation, dtype=float)
            rot_list = rot_arr.tolist()
            flu_bias = rot_arr @ native_bias
            flu_cov = rot_arr @ covariance @ rot_arr.T

        result[name] = {
            "native_columns": list(columns),
            "native_to_flu": rot_list,
            "native_bias": native_bias.tolist(),
            "flu_bias": flu_bias.tolist(),
            "flu_stationary_covariance_proxy": flu_cov.tolist(),
        }
    return result

def find_imu_stationary_intervals(dataframe, timestamps, acc_columns, gyro_columns, window_seconds=2.0, accel_std_limit=0.25, gyro_std_limit=0.5, gyro_mean_limit=3.0, gravity_tolerance=0.5):
    """
    Score non-overlapping IMU windows. Indices use an exclusive end.

    Low motion is only a candidate stop. Constant-speed travel can look identical.
    Thresholds use m/s^2 and deg/s and should be reviewed per sensor.
    """
    t = np.asarray(timestamps, dtype=float)
    if len(t) != len(dataframe) or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Require finite increasing timestamps matching the IMU rows.")
    if min(window_seconds, accel_std_limit, gyro_std_limit, gyro_mean_limit, gravity_tolerance) <= 0:
        raise ValueError("Window and thresholds must be positive.")
    
    acc = dataframe[list(acc_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    gyro = dataframe[list(gyro_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    dt = np.median(np.diff(t))
    breaks = np.r_[0, np.flatnonzero(np.diff(t) > 3 * dt) + 1, len(t)]
    rows = []

    for left, right in zip(breaks[:-1], breaks[1:]):
        start = int(left)
        while start < right:
            end = min(int(np.searchsorted(t, t[start] + window_seconds)), int(right))
            if end - start < 2 or t[end - 1] - t[start] + dt < window_seconds * 0.9:
                break
            a, g = acc[start:end], gyro[start:end]
            if np.all(np.isfinite(a)) and np.all(np.isfinite(g)):
                a_std = float(np.linalg.norm(a.std(axis=0, ddof=1)))
                g_std = float(np.linalg.norm(g.std(axis=0, ddof=1)))
                g_mean = float(np.linalg.norm(g.mean(axis=0)))
                gravity_error = abs(float(np.linalg.norm(a.mean(axis=0))) - GRAVITY_MPS2)
                ratios = [a_std / accel_std_limit, g_std / gyro_std_limit, g_mean / gyro_mean_limit, gravity_error / gravity_tolerance]
                rows.append({"start_index": start, "end_index": end,
                             "start_time_s": float(t[start]), "end_time_s": float(t[end - 1]),
                             "duration_s": float(t[end - 1] - t[start]),
                             "accel_std_mps2": a_std, "gyro_std_dps": g_std,
                             "gyro_mean_norm_dps": g_mean, "gravity_error_mps2": gravity_error,
                             "quality_score": max(ratios), "candidate": max(ratios) <= 1})
            start = end
    return pd.DataFrame(rows, columns=["start_index", "end_index", "start_time_s", "end_time_s", "duration_s", "accel_std_mps2", "gyro_std_dps", "gyro_mean_norm_dps", "gravity_error_mps2", "quality_score", "candidate"])
