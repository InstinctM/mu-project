"""IMU/GNSS sensor fusion utilities (loosely coupled 15-state ESKF in local ENU)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .imu_calibration import GRAVITY_MPS2


def _skew(v):
    """
    Return 3x3 skew-symmetric matrix [v]_x.
    """
    x, y, z = v
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=float)

def _rotvec_to_matrix(rotvec):
    """
    Exponential map SO(3) from small rotation vector (3,) to 3x3 rotation matrix.
    """
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.eye(3) + _skew(rotvec)
    axis = rotvec / angle
    k = _skew(axis)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)

def _euler_to_r_nb_enu(roll_rad, pitch_rad, heading_cw_north_rad):
    """
    Build body-to-ENU rotation matrix R_nb for a right-handed FLU body frame.

    At heading=0 (North), body +X points North ([0, 1, 0]) and +Y points West ([-1, 0, 0]).
    """
    psi_enu = (0.5 * np.pi) - heading_cw_north_rad
    cz, sz = np.cos(psi_enu), np.sin(psi_enu)
    cy, sy = np.cos(-pitch_rad), np.sin(-pitch_rad)
    cx, sx = np.cos(roll_rad), np.sin(roll_rad)

    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return rz @ ry @ rx

def _r_nb_enu_to_euler_deg(r_nb):
    """
    Extract (roll_deg, pitch_deg, heading_cw_north_deg) from FLU-to-ENU matrix R_nb.
    """
    pitch = np.arcsin(np.clip(r_nb[2, 0], -1.0, 1.0))
    roll = np.arctan2(r_nb[2, 1], r_nb[2, 2])
    psi_enu = np.arctan2(r_nb[1, 0], r_nb[0, 0])
    heading = (np.rad2deg(0.5 * np.pi - psi_enu)) % 360.0
    return float(np.rad2deg(roll)), float(np.rad2deg(pitch)), float(heading)


def yaw_from_gyro_integration(yaw_rate_dps, timestamps, initial_heading_deg=0.0, gyro_sign=-1.0):
    """
    Integrate bias-corrected yaw rate into wrapped CW-from-North heading [0, 360).
    """
    wz = np.asarray(yaw_rate_dps, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    heading = np.full_like(t, np.nan, dtype=float)
    curr = float(initial_heading_deg)
    heading[0] = curr % 360.0
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        if np.isfinite(wz[k]):
            curr += gyro_sign * wz[k] * dt
        heading[k] = curr % 360.0
    return heading


def run_loosely_coupled_eskf(
    imu_timestamps,
    acc_body_mps2,
    gyro_body_dps,
    gps_pos_enu=None,
    gps_vel_enu=None,
    gps_update_mask=None,
    zupt_mask=None,
    init_pos_enu=(0.0, 0.0, 0.0),
    init_vel_enu=(0.0, 0.0, 0.0),
    init_euler_deg=(0.0, 0.0, 0.0),
    accel_noise_std=0.15,
    gyro_noise_std_dps=0.30,
    accel_bias_rw_std=0.002,
    gyro_bias_rw_std_dps=0.005,
    gps_pos_std_m=2.0,
    gps_vel_std_mps=0.25,
    zupt_vel_std_mps=0.03,
    gravity=GRAVITY_MPS2,
    gps_pos_cov_enu=None,
    gps_vel_cov_enu=None,
    accel_noise_density=None,
    gyro_noise_density_dps=None,
):
    """
    Run a 15-state loosely-coupled IMU/GNSS Error-State Kalman Filter in local ENU.

    Error state: [dp(3), dv(3), dtheta(3), dba(3), dbg(3)].
    Assumes right-handed FLU specific-force/gyro body axes (matching PPC FLU).
    Noise densities are continuous-time amplitudes per sqrt(Hz); legacy
    accel_noise_std and gyro_noise_std_dps have the same continuous-time
    interpretation. Optional GNSS covariances are (N, 3, 3) in ENU.
    Never pass reference.csv as gps_pos_enu/gps_vel_enu when evaluating against reference.csv.
    """
    t = np.asarray(imu_timestamps, dtype=float)
    acc = np.asarray(acc_body_mps2, dtype=float)
    gyro = np.deg2rad(np.asarray(gyro_body_dps, dtype=float))
    n = len(t)
    if acc.shape != (n, 3) or gyro.shape != (n, 3):
        raise ValueError("acc_body_mps2 and gyro_body_dps must have shape (N, 3).")

    if n < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("IMU timestamps must be finite and strictly increasing.")
    if not np.all(np.isfinite(acc)) or not np.all(np.isfinite(gyro)):
        raise ValueError("Missing IMU samples require a new fusion segment.")
    for cov in (gps_pos_cov_enu, gps_vel_cov_enu):
        if cov is not None and np.shape(cov) != (n, 3, 3):
            raise ValueError("GNSS covariance must have shape (N, 3, 3).")

    g_enu = np.array([0.0, 0.0, -gravity], dtype=float)
    p = np.asarray(init_pos_enu, dtype=float).copy()
    v = np.asarray(init_vel_enu, dtype=float).copy()
    r_nb = _euler_to_r_nb_enu(*np.deg2rad(init_euler_deg))
    ba = np.zeros(3, dtype=float)
    bg = np.zeros(3, dtype=float)

    P = np.diag([
        4.0, 4.0, 4.0,
        1.0, 1.0, 1.0,
        0.05, 0.05, 0.25,
        0.04, 0.04, 0.04,
        1e-4, 1e-4, 1e-4,
    ])

    sigma_a = float(accel_noise_std if accel_noise_density is None else accel_noise_density)
    sigma_g = float(np.deg2rad(gyro_noise_std_dps if gyro_noise_density_dps is None else gyro_noise_density_dps))
    sigma_ba = float(accel_bias_rw_std)
    sigma_bg = float(np.deg2rad(gyro_bias_rw_std_dps))

    Qc = np.zeros((12, 12), dtype=float)
    Qc[0:3, 0:3] = (sigma_a ** 2) * np.eye(3)
    Qc[3:6, 3:6] = (sigma_g ** 2) * np.eye(3)
    Qc[6:9, 6:9] = (sigma_ba ** 2) * np.eye(3)
    Qc[9:12, 9:12] = (sigma_bg ** 2) * np.eye(3)

    G = np.zeros((15, 12), dtype=float)
    G[6:9, 3:6] = -np.eye(3)
    G[9:12, 6:9] = np.eye(3)
    G[12:15, 9:12] = np.eye(3)

    pos_out = np.zeros((n, 3), dtype=float)
    vel_out = np.zeros((n, 3), dtype=float)
    euler_out = np.zeros((n, 3), dtype=float)
    lin_acc_body_out = np.zeros((n, 3), dtype=float)
    ba_out = np.zeros((n, 3), dtype=float)
    bg_out = np.zeros((n, 3), dtype=float)

    pos_nis = np.full(n, np.nan)
    vel_nis = np.full(n, np.nan)

    def _apply_measurement(z_err, H, R_meas):
        nonlocal p, v, r_nb, ba, bg, P
        S = H @ P @ H.T + R_meas
        K = np.linalg.solve(S.T, (P @ H.T).T).T
        nis = float(z_err @ np.linalg.solve(S, z_err))
        dx = K @ z_err
        I_KH = np.eye(15) - K @ H
        P = I_KH @ P @ I_KH.T + K @ R_meas @ K.T
        P = 0.5 * (P + P.T)

        p += dx[0:3]
        v += dx[3:6]
        r_nb = r_nb @ _rotvec_to_matrix(dx[6:9])
        ba += dx[9:12]
        bg += dx[12:15]
        return nis

    def _update_gps(measurement, estimate, state_start, covariance, default_std):
        axes = np.flatnonzero(np.isfinite(measurement))
        if not len(axes):
            return np.nan
        R = np.eye(3) * default_std ** 2 if covariance is None else np.asarray(covariance, dtype=float)
        R = R[np.ix_(axes, axes)]
        if not np.all(np.isfinite(R)) or not np.allclose(R, R.T) or np.min(np.linalg.eigvalsh(R)) <= 0:
            R = np.eye(len(axes)) * default_std ** 2
        H = np.zeros((len(axes), 15))
        H[np.arange(len(axes)), state_start + axes] = 1.0
        return _apply_measurement(np.asarray(measurement)[axes] - estimate[axes], H, R)

    for k in range(n):
        if k > 0 and np.all(np.isfinite(acc[k])) and np.all(np.isfinite(gyro[k])):
            dt = t[k] - t[k - 1]
            f_b = acc[k] - ba
            w_b = gyro[k] - bg

            # Nominal propagation
            a_enu = r_nb @ f_b + g_enu
            p = p + v * dt + 0.5 * a_enu * (dt ** 2)
            v = v + a_enu * dt
            r_nb = r_nb @ _rotvec_to_matrix(w_b * dt)

            # Error-state transition F = I + Fc * dt
            F = np.eye(15, dtype=float)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9] = -r_nb @ _skew(f_b) * dt
            F[3:6, 9:12] = -r_nb * dt
            F[6:9, 6:9] = _rotvec_to_matrix(-w_b * dt)
            F[6:9, 12:15] = -np.eye(3) * dt

            G_k = G.copy()
            G_k[3:6, 0:3] = -r_nb
            Qd = (G_k @ Qc @ G_k.T) * dt
            P = F @ P @ F.T + Qd

        # Measurement updates
        if gps_update_mask is not None and gps_update_mask[k]:
            if gps_pos_enu is not None:
                cov = gps_pos_cov_enu[k] if gps_pos_cov_enu is not None else None
                pos_nis[k] = _update_gps(gps_pos_enu[k], p, 0, cov, gps_pos_std_m)
            if gps_vel_enu is not None:
                cov = gps_vel_cov_enu[k] if gps_vel_cov_enu is not None else None
                vel_nis[k] = _update_gps(gps_vel_enu[k], v, 3, cov, gps_vel_std_mps)

        if zupt_mask is not None and zupt_mask[k]:
            H_z = np.zeros((3, 15), dtype=float)
            H_z[:, 3:6] = np.eye(3)
            _apply_measurement(-v, H_z, (zupt_vel_std_mps ** 2) * np.eye(3))

        pos_out[k] = p
        vel_out[k] = v
        euler_out[k] = _r_nb_enu_to_euler_deg(r_nb)
        ba_out[k] = ba
        bg_out[k] = np.rad2deg(bg)
        if np.all(np.isfinite(acc[k])):
            # Remove bias and gravity projection from specific force: f_b + R_nb^T g_enu
            lin_acc_body_out[k] = (acc[k] - ba) + r_nb.T @ g_enu
        else:
            lin_acc_body_out[k] = np.nan

    return pd.DataFrame({
        "Continuous GPS Time (s)": t,
        "GPS Position NIS": pos_nis,
        "GPS Velocity NIS": vel_nis,
        "Fused East (m)": pos_out[:, 0],
        "Fused North (m)": pos_out[:, 1],
        "Fused Up (m)": pos_out[:, 2],
        "Fused East Vel (m/s)": vel_out[:, 0],
        "Fused North Vel (m/s)": vel_out[:, 1],
        "Fused Up Vel (m/s)": vel_out[:, 2],
        "Fused Speed (m/s)": np.hypot(vel_out[:, 0], vel_out[:, 1]),
        "Fused Roll (deg)": euler_out[:, 0],
        "Fused Pitch (deg)": euler_out[:, 1],
        "Fused Heading (deg)": euler_out[:, 2],
        "Fused Acc X Linear (m/s^2)": lin_acc_body_out[:, 0],
        "Fused Acc Y Linear (m/s^2)": lin_acc_body_out[:, 1],
        "Fused Acc Z Linear (m/s^2)": lin_acc_body_out[:, 2],
        "Est Accel Bias X (m/s^2)": ba_out[:, 0],
        "Est Accel Bias Y (m/s^2)": ba_out[:, 1],
        "Est Accel Bias Z (m/s^2)": ba_out[:, 2],
        "Est Gyro Bias X (deg/s)": bg_out[:, 0],
        "Est Gyro Bias Y (deg/s)": bg_out[:, 1],
        "Est Gyro Bias Z (deg/s)": bg_out[:, 2],
    })
