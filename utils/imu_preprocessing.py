"""IMU bias/gravity compensation, filtering (Kalman & Butterworth), and derivatives."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, savgol_filter, sosfiltfilt

from .imu_calibration import GRAVITY_MPS2

def roll_pitch_from_accel(ax, ay, az, accel_model="FLU"):
    """
    Estimate roll and pitch (radians) from a stationary accelerometer vector.
    """
    if accel_model == "FLU":
        # [+g*sin(theta), +g*cos(theta)*sin(phi), +g*cos(theta)*cos(phi)]
        roll = np.arctan2(ay, az)
        pitch = np.arctan2(ax, np.hypot(ay, az))
        return roll, pitch
    if accel_model == "FRD":
        # [+g*sin(theta), -g*cos(theta)*sin(phi), -g*cos(theta)*cos(phi)]
        roll = np.arctan2(-ay, -az)
        pitch = np.arctan2(ax, np.hypot(ay, az))
        return roll, pitch
    raise ValueError("Unsupported accel_model.")

def gravity_projection_body(roll_rad, pitch_rad, gravity=GRAVITY_MPS2, accel_model="FLU"):
    """
    Return the stationary gravity/specific-force projection [gx, gy, gz] in the model.
    """
    sin_r, cos_r = np.sin(roll_rad), np.cos(roll_rad)
    sin_p, cos_p = np.sin(pitch_rad), np.cos(pitch_rad)
    if accel_model == "FLU":
        return gravity * sin_p, gravity * cos_p * sin_r, gravity * cos_p * cos_r
    if accel_model == "FRD":
        return gravity * sin_p, -gravity * cos_p * sin_r, -gravity * cos_p * cos_r
    raise ValueError("Unsupported accel_model.")

def estimate_attitude_complementary(acc_x, acc_y, acc_z, gyro_x_dps, gyro_y_dps, gyro_z_dps, timestamps, alpha=0.0005, accel_gate_mps2=0.20, gravity=GRAVITY_MPS2, accel_model="FLU", gyro_signs=(1.0, -1.0, -1.0), init_slice=None, time_constant_s=20.0):
    """
    Estimate roll and pitch (radians) with a gated 6-axis complementary filter.
    """
    ax = np.asarray(acc_x, dtype=float)
    ay = np.asarray(acc_y, dtype=float)
    az = np.asarray(acc_z, dtype=float)
    gx = np.asarray(gyro_x_dps, dtype=float)
    gy = np.asarray(gyro_y_dps, dtype=float)
    gz = np.asarray(gyro_z_dps, dtype=float)
    t = np.asarray(timestamps, dtype=float)

    if not (ax.shape == ay.shape == az.shape == gx.shape == gy.shape == gz.shape == t.shape):
        raise ValueError("All IMU channels and timestamps must have identical 1D shapes.")
    if t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing.")
    if not (0.0 <= alpha <= 1.0) or accel_gate_mps2 <= 0:
        raise ValueError("alpha must be in [0, 1] and accel_gate_mps2 must be positive.")
    if time_constant_s is not None and time_constant_s <= 0:
        raise ValueError("time_constant_s must be positive when provided.")
    if len(gyro_signs) != 3:
        raise ValueError("gyro_signs must contain three axis signs.")

    n = len(t)
    roll = np.full(n, np.nan, dtype=float)
    pitch = np.full(n, np.nan, dtype=float)
    acc_valid = np.isfinite(ax) & np.isfinite(ay) & np.isfinite(az)
    if not np.any(acc_valid):
        raise ValueError("No finite accelerometer samples available to initialize attitude.")

    if init_slice is not None:
        s_idx, e_idx = init_slice
        if not (0 <= s_idx < e_idx <= n):
            raise ValueError("init_slice is outside the data range.")
        r0, p0 = roll_pitch_from_accel(np.nanmean(ax[s_idx:e_idx]), np.nanmean(ay[s_idx:e_idx]), np.nanmean(az[s_idx:e_idx]), accel_model=accel_model)
        first_idx = int(s_idx)
    else:
        first_idx = int(np.flatnonzero(acc_valid)[0])
        r0, p0 = roll_pitch_from_accel(ax[first_idx], ay[first_idx], az[first_idx], accel_model=accel_model)

    curr_roll, curr_pitch = float(r0), float(p0)
    roll[first_idx], pitch[first_idx] = curr_roll, curr_pitch
    sign_p, sign_q, sign_r = [float(v) for v in gyro_signs]

    for k in range(first_idx + 1, n):
        dt = t[k] - t[k - 1]
        if np.isfinite(gx[k]) and np.isfinite(gy[k]) and np.isfinite(gz[k]):
            p_rate = sign_p * np.deg2rad(gx[k])
            q_rate = sign_q * np.deg2rad(gy[k])
            r_rate = sign_r * np.deg2rad(gz[k])

            sin_r, cos_r = np.sin(curr_roll), np.cos(curr_roll)
            cos_p = np.cos(curr_pitch)
            tan_p = np.sin(curr_pitch) / (np.sign(cos_p) * max(abs(cos_p), 1e-4) if cos_p != 0 else 1e-4)
            
            roll_dot = p_rate + (q_rate * sin_r + r_rate * cos_r) * tan_p
            pitch_dot = q_rate * cos_r - r_rate * sin_r

            # Complementary Filter to proprogate orientation into gyro
            pred_roll = curr_roll + roll_dot * dt
            pred_pitch = curr_pitch + pitch_dot * dt
        else:
            pred_roll, pred_pitch = curr_roll, curr_pitch

        if acc_valid[k]:
            acc_norm = np.sqrt(ax[k] ** 2 + ay[k] ** 2 + az[k] ** 2)
            if abs(acc_norm - gravity) <= accel_gate_mps2:
                acc_roll, acc_pitch = roll_pitch_from_accel(ax[k], ay[k], az[k], accel_model=accel_model)
                alpha_k = dt / (time_constant_s + dt) if time_constant_s is not None else alpha
                # Accelerometer Gating: Only trust the derived acc if the magnitude is close to gravity
                curr_roll = (1.0 - alpha_k) * pred_roll + alpha_k * acc_roll
                curr_pitch = (1.0 - alpha_k) * pred_pitch + alpha_k * acc_pitch
            else:
                curr_roll, curr_pitch = pred_roll, pred_pitch
        else:
            curr_roll, curr_pitch = pred_roll, pred_pitch

        roll[k], pitch[k] = curr_roll, curr_pitch

    return roll, pitch

def apply_bias_and_gravity_compensation(
    dataframe,
    timestamps,
    acc_columns,
    gyro_columns,
    gyro_bias=None,
    accel_bias=None,
    accel_model="FLU",
    gyro_signs=(1.0, -1.0, -1.0),
    alpha=0.0005,
    time_constant_s=20.0,
    accel_gate_mps2=0.20,
    init_slice=None,
    linear_acc_columns=("Acc X Linear (m/s^2)", "Acc Y Linear (m/s^2)", "Acc Z Linear (m/s^2)"),
    bias_corrected_acc_columns=None,
    bias_corrected_gyro_columns=None,
):
    """
    Subtract sensor biases, estimate roll/pitch, and remove gravity projection.
    """
    if len(acc_columns) != 3 or len(gyro_columns) != 3:
        raise ValueError("acc_columns and gyro_columns must each contain 3 axis columns (X, Y, Z).")
    if len(linear_acc_columns) != 3:
        raise ValueError("linear_acc_columns must contain 3 axis column names (X, Y, Z).")

    work_df = dataframe.copy()
    gyro_bias = gyro_bias or {c: 0.0 for c in gyro_columns}
    accel_bias = accel_bias or {c: 0.0 for c in acc_columns}

    acc_bc_cols = (
        list(bias_corrected_acc_columns)
        if bias_corrected_acc_columns is not None
        else [f"{c.replace(' (m/s^2)', '')} Bias-Corrected (m/s^2)" for c in acc_columns]
    )
    gyro_bc_cols = (
        list(bias_corrected_gyro_columns)
        if bias_corrected_gyro_columns is not None
        else [f"{c.replace(' (deg/s)', '')} Bias-Corrected (deg/s)" for c in gyro_columns]
    )
    if len(acc_bc_cols) != 3 or len(gyro_bc_cols) != 3:
        raise ValueError("bias_corrected_acc_columns and bias_corrected_gyro_columns must each contain 3 column names.")

    for col, bc_col in zip(acc_columns, acc_bc_cols):
        work_df[bc_col] = pd.to_numeric(work_df[col], errors="coerce") - accel_bias.get(col, 0.0)
    for col, bc_col in zip(gyro_columns, gyro_bc_cols):
        work_df[bc_col] = pd.to_numeric(work_df[col], errors="coerce") - gyro_bias.get(col, 0.0)

    roll_rad, pitch_rad = estimate_attitude_complementary(
        acc_x=work_df[acc_bc_cols[0]],
        acc_y=work_df[acc_bc_cols[1]],
        acc_z=work_df[acc_bc_cols[2]],
        gyro_x_dps=work_df[gyro_bc_cols[0]],
        gyro_y_dps=work_df[gyro_bc_cols[1]],
        gyro_z_dps=work_df[gyro_bc_cols[2]],
        timestamps=timestamps,
        alpha=alpha,
        accel_gate_mps2=accel_gate_mps2,
        accel_model=accel_model,
        gyro_signs=gyro_signs,
        init_slice=init_slice,
        time_constant_s=time_constant_s,
    )

    gx_proj, gy_proj, gz_proj = gravity_projection_body(roll_rad, pitch_rad, accel_model=accel_model)
    work_df["Estimated Roll (deg)"] = np.rad2deg(roll_rad)
    work_df["Estimated Pitch (deg)"] = np.rad2deg(pitch_rad)
    work_df[linear_acc_columns[0]] = work_df[acc_bc_cols[0]].to_numpy(float) - gx_proj
    work_df[linear_acc_columns[1]] = work_df[acc_bc_cols[1]].to_numpy(float) - gy_proj
    work_df[linear_acc_columns[2]] = work_df[acc_bc_cols[2]].to_numpy(float) - gz_proj
    work_df["Linear Acc Horizontal Mag (m/s^2)"] = np.hypot(
        work_df[linear_acc_columns[0]], work_df[linear_acc_columns[1]]
    )
    return work_df

def scalar_kalman_filter(measurements, timestamps, process_noise_intensity, measurement_variance, initial_estimate=None, initial_variance=None):
    """
    Apply a causal time-aware scalar random-walk Kalman filter to one channel."""
    z = np.asarray(measurements, dtype=float)
    t = np.asarray(timestamps, dtype=float)

    if z.ndim != 1 or t.ndim != 1 or z.size != t.size:
        raise ValueError("measurements and timestamps must be 1D arrays of equal length.")
    if z.size == 0:
        raise ValueError("At least one measurement is required.")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing.")
    if process_noise_intensity < 0 or not np.isfinite(process_noise_intensity):
        raise ValueError("process_noise_intensity must be finite and non-negative.")
    if measurement_variance <= 0 or not np.isfinite(measurement_variance):
        raise ValueError("measurement_variance must be finite and positive.")

    valid_indices = np.flatnonzero(np.isfinite(z))
    if valid_indices.size == 0:
        raise ValueError("No finite measurements are available to initialise the filter.")

    estimates = np.full(z.size, np.nan, dtype=float)
    gains = np.full(z.size, np.nan, dtype=float)

    first_index = int(valid_indices[0])
    estimate = float(z[first_index] if initial_estimate is None else initial_estimate)
    variance = float(measurement_variance if initial_variance is None else initial_variance)
    if variance < 0 or not np.isfinite(variance):
        raise ValueError("initial_variance must be finite and non-negative.")

    estimates[first_index] = estimate

    # Estimate: The best guess of the true value at time k.
    # Variance: The uncertainty associated with that estimate at time k.
    # Predicted Estimate: The predicted value at time k+1 before seeing the new measurement.
    for index in range(first_index + 1, z.size):
        dt = t[index] - t[index - 1]
        predicted_estimate = estimate
        # As time passes, the variance gets bigger (More uncertain)
        predicted_variance = variance + process_noise_intensity * dt

        if not np.isfinite(z[index]):
            estimate = predicted_estimate
            variance = predicted_variance
        else:
            # Innovation = The difference between the new measurement and what was predicted
            # Gain: The weighting factor that determines how much of the innovation should be applied to update the prediction.         
            innovation_variance = predicted_variance + measurement_variance
            gain = predicted_variance / innovation_variance
            estimate = predicted_estimate + gain * (z[index] - predicted_estimate)
            variance = (1.0 - gain) * predicted_variance
            gains[index] = gain

        estimates[index] = estimate

    return estimates, gains

def zero_phase_butterworth_filter(measurements, timestamps, cutoff_hz=5.0, order=4):
    """
    Apply an offline zero-phase Butterworth low-pass filter, preserving NaN flags.
    """
    z = np.asarray(measurements, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    if z.ndim != 1 or t.ndim != 1 or z.size != t.size:
        raise ValueError("measurements and timestamps must be 1D arrays of equal length.")

    dt = np.diff(t)
    median_dt = float(np.median(dt))
    fs = 1.0 / median_dt
    if not (0 < cutoff_hz < 0.5 * fs):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) must lie in (0, Nyquist={0.5 * fs:.2f} Hz).")

    valid = np.isfinite(z)
    if not np.any(valid):
        raise ValueError("No finite measurements available.")

    # sosfiltfilt requires finite values; bridge missing samples temporarily, then restore NaNs.
    if np.all(valid):
        z_filled = z
    else:
        idx = np.arange(z.size)
        z_filled = np.interp(idx, idx[valid], z[valid])

    sos = butter(N=order, Wn=cutoff_hz, btype="low", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, z_filled)
    filtered[~valid] = np.nan
    return filtered


def apply_filters_to_imu(dataframe, timestamps, channels, process_noise_intensity, measurement_variance, butter_cutoff_hz=5.0, butter_order=4, time_column=None):
    """
    Apply calibrated scalar Kalman and zero-phase Butterworth filters to IMU channels.
    """
    output = dataframe.copy()
    time_values = np.asarray(timestamps, dtype=float)

    if len(time_values) != len(output):
        raise ValueError("timestamps length must match dataframe length.")
    if not channels:
        raise ValueError("channels must contain at least one measurement column.")
    if time_column is not None and time_column in channels:
        raise ValueError("The timestamp column must never be included in channels.")

    missing = [c for c in channels if c not in output.columns]
    if missing:
        raise KeyError(f"Channels not found: {missing}")

    for column in channels:
        q_val = process_noise_intensity[column] if isinstance(process_noise_intensity, dict) else process_noise_intensity
        r_val = measurement_variance[column] if isinstance(measurement_variance, dict) else measurement_variance

        raw_values = pd.to_numeric(output[column], errors="coerce").to_numpy(dtype=float)

        kalman_est, gains = scalar_kalman_filter(measurements=raw_values, timestamps=time_values, process_noise_intensity=q_val, measurement_variance=r_val)

        lpf_est = zero_phase_butterworth_filter(measurements=raw_values, timestamps=time_values, cutoff_hz=butter_cutoff_hz, order=butter_order)

        output[f"{column} Kalman"] = kalman_est
        output[f"{column} Kalman Gain"] = gains
        output[f"{column} LPF"] = lpf_est
        output[f"{column} Missing"] = ~np.isfinite(raw_values)

    return output

def calculate_signal_derivative(signal, timestamps, method="savgol", window_seconds=0.21, polyorder=3):
    """
    Calculate a clean numerical time derivative using actual sampling timestamps.
    """
    values = np.asarray(signal, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    if values.ndim != 1 or t.ndim != 1 or values.size != t.size:
        raise ValueError("signal and timestamps must be 1D arrays of equal length.")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing.")
    if values.size < 2:
        raise ValueError("At least two samples are required.")

    valid = np.isfinite(values)
    if not np.any(valid):
        return np.full(values.size, np.nan, dtype=float)

    if np.all(valid):
        filled = values
    else:
        idx = np.arange(values.size)
        filled = np.interp(idx, idx[valid], values[valid])

    if method == "gradient":
        deriv = np.gradient(filled, t)
    elif method == "savgol":
        median_dt = float(np.median(np.diff(t)))
        win = int(round(window_seconds / median_dt))
        if win % 2 == 0:
            win += 1
        win = max(win, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
        # Odd window length so sample can sit in the middle
        # Instead of taking the derivative of a sample that might yield extreme values
        # Fit a polynomial curve to the window using least squares and take the derivative of that
        # This reduces noise sensitivity while preserving trends and changes
        if win > values.size:
            deriv = np.gradient(filled, t)
        else:
            deriv = savgol_filter(filled, window_length=win, polyorder=polyorder, deriv=1, delta=median_dt)
    else:
        raise ValueError("method must be 'savgol' or 'gradient'.")

    deriv[~valid] = np.nan
    return deriv

def preprocess_imu_dataframe(
    dataframe,
    timestamps,
    acc_columns,
    gyro_columns,
    measurement_variance_by_channel,
    process_noise_intensity_by_channel=None,
    gyro_bias=None,
    accel_bias=None,
    accel_model="FLU",
    gyro_signs=(1.0, -1.0, -1.0),
    time_constant_s=20.0,
    accel_gate_mps2=0.20,
    butter_cutoff_hz=5.0,
    butter_order=4,
    savgol_window_seconds=0.21,
    savgol_polyorder=3,
    init_slice=None,
    linear_acc_columns=("Acc X Linear (m/s^2)", "Acc Y Linear (m/s^2)", "Acc Z Linear (m/s^2)"),
    bias_corrected_acc_columns=None,
    bias_corrected_gyro_columns=None,
):
    """
    End-to-end reusable IMU preprocessing pipeline for ML and downstream fusion.
    """
    gyro_bc_cols = (
        list(bias_corrected_gyro_columns)
        if bias_corrected_gyro_columns is not None
        else [f"{c.replace(' (deg/s)', '')} Bias-Corrected (deg/s)" for c in gyro_columns]
    )

    work_df = apply_bias_and_gravity_compensation(
        dataframe=dataframe,
        timestamps=timestamps,
        acc_columns=acc_columns,
        gyro_columns=gyro_columns,
        gyro_bias=gyro_bias,
        accel_bias=accel_bias,
        accel_model=accel_model,
        gyro_signs=gyro_signs,
        time_constant_s=time_constant_s,
        accel_gate_mps2=accel_gate_mps2,
        init_slice=init_slice,
        linear_acc_columns=linear_acc_columns,
        bias_corrected_acc_columns=bias_corrected_acc_columns,
        bias_corrected_gyro_columns=gyro_bc_cols,
    )

    compensated_channels = [*linear_acc_columns, *gyro_bc_cols]
    variance_map = {
        **{lin_col: measurement_variance_by_channel[acc_col] for lin_col, acc_col in zip(linear_acc_columns, acc_columns)},
        **{bc_col: measurement_variance_by_channel[gyro_col] for bc_col, gyro_col in zip(gyro_bc_cols, gyro_columns)},
    }
    if process_noise_intensity_by_channel is None:
        q_map = {
            **{c: 5.0 for c in linear_acc_columns},
            **{c: 50.0 for c in gyro_bc_cols},
        }
    else:
        q_map = {
            **{
                lin_col: process_noise_intensity_by_channel.get(
                    lin_col, process_noise_intensity_by_channel.get(acc_col, 5.0)
                )
                for lin_col, acc_col in zip(linear_acc_columns, acc_columns)
            },
            **{
                bc_col: process_noise_intensity_by_channel.get(
                    bc_col, process_noise_intensity_by_channel.get(gyro_col, 50.0)
                )
                for bc_col, gyro_col in zip(gyro_bc_cols, gyro_columns)
            },
        }

    cleaned_df = apply_filters_to_imu(
        dataframe=work_df,
        timestamps=timestamps,
        channels=compensated_channels,
        process_noise_intensity=q_map,
        measurement_variance=variance_map,
        butter_cutoff_hz=butter_cutoff_hz,
        butter_order=butter_order,
    )

    for suffix in ["LPF", "Kalman"]:
        cleaned_df[f"Jerk X {suffix} (m/s^3)"] = calculate_signal_derivative(
            cleaned_df[f"{linear_acc_columns[0]} {suffix}"],
            timestamps,
            method="savgol",
            window_seconds=savgol_window_seconds,
            polyorder=savgol_polyorder,
        )
        cleaned_df[f"Jerk Y {suffix} (m/s^3)"] = calculate_signal_derivative(
            cleaned_df[f"{linear_acc_columns[1]} {suffix}"],
            timestamps,
            method="savgol",
            window_seconds=savgol_window_seconds,
            polyorder=savgol_polyorder,
        )
        cleaned_df[f"Yaw Ang Acc {suffix} (deg/s^2)"] = calculate_signal_derivative(
            cleaned_df[f"{gyro_bc_cols[2]} {suffix}"],
            timestamps,
            method="savgol",
            window_seconds=savgol_window_seconds,
            polyorder=savgol_polyorder,
        )

    return cleaned_df
