"""GPS/NMEA parsing, coordinate projection, outlier cleaning, and IMU time-alignment."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
KNOTS_TO_MPS = 0.5144444444444445

def _nmea_checksum_valid(sentence: str) -> bool:
    """
    Validate NMEA-0183 XOR checksum if '*' is present.
    Perform XOR operation on every digit and compare against digits after * in demical.
    """
    s = sentence.strip()
    if not s.startswith("$"):
        return False
    if "*" not in s:
        return True
    body, _, tail = s[1:].partition("*")
    if len(tail) < 2:
        return False
    try:
        expected = int(tail[:2], 16)
    except ValueError:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    return calc == expected

def _nmea_coord_to_deg(value: str, hemi: str) -> float:
    """
    Convert NMEA ddmm.mmmm / dddmm.mmmm coordinate to signed decimal degrees.
    """
    if not value or not hemi or "." not in value:
        return np.nan
    dot_idx = value.index(".")
    # Degrees are represented by the first 2 or 3 digits (i.e. 2 digits before the .)
    deg_digits = dot_idx - 2
    if deg_digits <= 0:
        return np.nan
    degrees = float(value[:deg_digits])
    minutes = float(value[deg_digits:])
    decimal = degrees + minutes / 60.0
    if hemi in ("S", "W"):
        decimal = -decimal
    elif hemi not in ("N", "E"):
        return np.nan
    return decimal

def parse_nmea_sentences(source) -> pd.DataFrame:
    """
    Parse NMEA-0183 GGA and RMC sentences from a file path or iterable of strings.
    e.g. $GPGGA,172814.0,3723.46587704,N,12202.26957864,W,2,6,1.2,18.893,M,-25.669,M,2.0 0031*4F
    Returns a DataFrame sorted by UTC seconds of day (or Unix timestamp when RMC date is available).
    """
    if isinstance(source, (str, Path)):
        lines = Path(source).read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        lines = list(source)

    gga_rows = {}
    rmc_rows = {}

    for raw in lines:
        line = raw.strip()
        # Ignore corrupted NMEA sentences
        if not line.startswith("$") or not _nmea_checksum_valid(line):
            continue
        body = line[1:].split("*", 1)[0]
        parts = body.split(",")
        talker_type = parts[0][-3:] if len(parts[0]) >= 3 else ""

        if talker_type == "GGA" and len(parts) >= 10:
            utc_str = parts[1]
            if not utc_str:
                continue
            lat = _nmea_coord_to_deg(parts[2], parts[3])
            lon = _nmea_coord_to_deg(parts[4], parts[5])
            fix_q = int(parts[6]) if parts[6].isdigit() else 0
            sats = int(parts[7]) if parts[7].isdigit() else 0
            hdop = float(parts[8]) if parts[8] else np.nan
            alt = float(parts[9]) if parts[9] else np.nan
            gga_rows[utc_str] = {
                "utc_str": utc_str,
                "Latitude (deg)": lat,
                "Longitude (deg)": lon,
                "Fix Quality": fix_q,
                "Satellites": sats,
                "HDOP": hdop,
                "Altitude (m)": alt,
            }
        elif talker_type == "RMC" and len(parts) >= 10:
            utc_str = parts[1]
            if not utc_str:
                continue
            status = parts[2]
            lat = _nmea_coord_to_deg(parts[3], parts[4])
            lon = _nmea_coord_to_deg(parts[5], parts[6])
            speed_mps = float(parts[7]) * KNOTS_TO_MPS if parts[7] else np.nan
            course = float(parts[8]) if parts[8] else np.nan
            date_str = parts[9]
            rmc_rows[utc_str] = {
                "utc_str": utc_str,
                "Status": status,
                "Latitude (deg)": lat,
                "Longitude (deg)": lon,
                "Speed (m/s)": speed_mps,
                "Heading (deg)": course,
                "date_str": date_str,
            }

    all_keys = sorted(set(gga_rows) | set(rmc_rows))
    merged = []
    for key in all_keys:
        g = gga_rows.get(key, {})
        r = rmc_rows.get(key, {})
        hh = int(key[0:2])
        mm = int(key[2:4])
        ss = float(key[4:])
        utc_tod = hh * 3600.0 + mm * 60.0 + ss
        unix_time = np.nan
        date_str = r.get("date_str", "")
        if len(date_str) == 6 and date_str.isdigit():
            dt = datetime(2000 + int(date_str[4:6]), int(date_str[2:4]), int(date_str[0:2]), hh, mm, int(ss), int(round((ss % 1.0) * 1e6)), tzinfo=timezone.utc)
            unix_time = dt.timestamp()
        merged.append({
            "UTC Time (s)": utc_tod,
            "Unix Time (s)": unix_time,
            "Latitude (deg)": g.get("Latitude (deg)", r.get("Latitude (deg)", np.nan)),
            "Longitude (deg)": g.get("Longitude (deg)", r.get("Longitude (deg)", np.nan)),
            "Altitude (m)": g.get("Altitude (m)", np.nan),
            "Speed (m/s)": r.get("Speed (m/s)", np.nan),
            "Heading (deg)": r.get("Heading (deg)", np.nan),
            "Fix Quality": g.get("Fix Quality", 1 if r.get("Status") == "A" else 0),
            "Satellites": g.get("Satellites", np.nan),
            "HDOP": g.get("HDOP", np.nan),
            "RMC Status": r.get("Status", ""),
        })

    df = pd.DataFrame(merged)
    if not df.empty:
        sort_col = "Unix Time (s)" if df["Unix Time (s)"].notna().all() else "UTC Time (s)"
        df = df.sort_values(sort_col).reset_index(drop=True)
    return df

def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    """
    Convert WGS84 geodetic coordinates (deg, deg, m) to ECEF (m).
    """
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    alt = np.asarray(alt_m, dtype=float)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    n_rad = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat ** 2)
    x = (n_rad + alt) * cos_lat * cos_lon
    y = (n_rad + alt) * cos_lat * sin_lon
    z = (n_rad * (1.0 - WGS84_E2) + alt) * sin_lat
    return np.column_stack([x, y, z])

def geodetic_to_enu(lat_deg, lon_deg, alt_m, ref_lat_deg, ref_lon_deg, ref_alt_m=0.0):
    """
    Project WGS84 geodetic coordinates into a local East-North-Up (m) frame.
    """
    ecef = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
    ref_ecef = geodetic_to_ecef(ref_lat_deg, ref_lon_deg, ref_alt_m)[0]
    diff = ecef - ref_ecef

    lat0 = np.deg2rad(float(ref_lat_deg))
    lon0 = np.deg2rad(float(ref_lon_deg))
    slat, clat = np.sin(lat0), np.cos(lat0)
    slon, clon = np.sin(lon0), np.cos(lon0)

    rot = np.array([[-slon, clon, 0.0], [-slat * clon, -slat * slon, clat], [clat * clon, clat * slon, slat]])
    return diff @ rot.T

def clean_gps_dataframe(gps_df, time_column, lat_col="Latitude (deg)", lon_col="Longitude (deg)", alt_col="Altitude (m)", fix_quality_col="Fix Quality", min_fix_quality=1, hdop_col="HDOP", satellites_col="Satellites", max_hdop=5.0, min_satellites=4, max_speed_mps=60.0, ref_origin=None):
    """
    Flag invalid fixes, HDOP/satellite failures, non-increasing times, and position jumps.
    """
    out = gps_df.copy()
    t = pd.to_numeric(out[time_column], errors="coerce").to_numpy(float)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    alt = pd.to_numeric(out[alt_col], errors="coerce").to_numpy(float) if alt_col in out.columns else np.zeros_like(lat)

    valid = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
    if fix_quality_col and fix_quality_col in out.columns:
        valid &= pd.to_numeric(out[fix_quality_col], errors="coerce").to_numpy(float) >= min_fix_quality
    if hdop_col and hdop_col in out.columns:
        hdop = pd.to_numeric(out[hdop_col], errors="coerce").to_numpy(float)
        valid &= ~np.isfinite(hdop) | (hdop <= max_hdop)
    if satellites_col and satellites_col in out.columns:
        sats = pd.to_numeric(out[satellites_col], errors="coerce").to_numpy(float)
        valid &= ~np.isfinite(sats) | (sats >= min_satellites)

    # Check implied horizontal speed for gross coordinate jumps
    if np.any(valid):
        first_valid = int(np.flatnonzero(valid)[0])
        if ref_origin is None:
            ref_lat = lat[first_valid]
            ref_lon = lon[first_valid]
            ref_alt = alt[first_valid] if np.isfinite(alt[first_valid]) else 0.0
        else:
            ref_lat, ref_lon, ref_alt = [float(v) for v in ref_origin]
        enu = geodetic_to_enu(np.where(valid, lat, ref_lat), np.where(valid, lon, ref_lon), np.where(np.isfinite(alt), alt, 0.0), ref_lat, ref_lon, ref_alt)
        out["East (m)"] = np.where(valid, enu[:, 0], np.nan)
        out["North (m)"] = np.where(valid, enu[:, 1], np.nan)
        out["Up (m)"] = np.where(valid & np.isfinite(alt), enu[:, 2], np.nan)

        prev_idx = first_valid
        for k in range(first_valid + 1, len(out)):
            if not valid[k]:
                continue
            dt = t[k] - t[prev_idx]
            if dt <= 0:
                valid[k] = False
                continue
            dist = np.hypot(enu[k, 0] - enu[prev_idx, 0], enu[k, 1] - enu[prev_idx, 1])
            if dist / dt > max_speed_mps:
                valid[k] = False
            else:
                prev_idx = k

    out["GPS Valid"] = valid
    return out

def _segment_gradient(values, times, valid, max_gap_seconds, unwrap=False):
    """
    Differentiate contiguous valid runs without crossing outages.
    """
    result = np.full(len(times), np.nan)
    indices = np.flatnonzero(valid & np.isfinite(values) & np.isfinite(times))
    if not len(indices):
        return result
    breaks = np.flatnonzero((np.diff(indices) != 1) | (np.diff(times[indices]) > max_gap_seconds)
                            | (np.diff(times[indices]) <= 0)) + 1
    for run in np.split(indices, breaks):
        if len(run) >= 2:
            x = np.unwrap(values[run]) if unwrap else values[run]
            result[run] = np.gradient(x, times[run])
    return result


def derive_gps_kinematics(gps_df, time_column, speed_col="Speed (m/s)", heading_col="Heading (deg)", east_col="East (m)", north_col="North (m)", valid_col="GPS Valid", ve_col=None, vn_col=None, min_heading_speed_mps=1.0, max_gap_seconds=2.5):
    """
    Compute GPS horizontal speed, longitudinal accel, yaw rate, and centripetal accel.
    """
    out = gps_df.copy()
    t = pd.to_numeric(out[time_column], errors="coerce").to_numpy(float)
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")
    valid = out[valid_col].fillna(False).to_numpy(bool).copy() if (valid_col and valid_col in out.columns) else np.isfinite(t)
    valid &= np.isfinite(t)
    if np.any(np.diff(t[valid]) <= 0):
        raise ValueError("Valid GPS timestamps must be strictly increasing.")

    has_vel_vec = bool(ve_col and vn_col and ve_col in out.columns and vn_col in out.columns)
    if has_vel_vec:
        ve_vec = pd.to_numeric(out[ve_col], errors="coerce").to_numpy(float)
        vn_vec = pd.to_numeric(out[vn_col], errors="coerce").to_numpy(float)

    if speed_col and speed_col in out.columns and out[speed_col].notna().any():
        speed = pd.to_numeric(out[speed_col], errors="coerce").to_numpy(float)
    elif has_vel_vec and np.any(np.isfinite(ve_vec) & np.isfinite(vn_vec)):
        speed = np.hypot(ve_vec, vn_vec)
    elif east_col in out.columns and north_col in out.columns:
        east = pd.to_numeric(out[east_col], errors="coerce").to_numpy(float)
        north = pd.to_numeric(out[north_col], errors="coerce").to_numpy(float)
        valid_pos = valid & np.isfinite(east) & np.isfinite(north)
        speed = np.full_like(t, np.nan)
        ve_vec = _segment_gradient(east, t, valid_pos, max_gap_seconds)
        vn_vec = _segment_gradient(north, t, valid_pos, max_gap_seconds)
        speed[valid_pos] = np.hypot(ve_vec[valid_pos], vn_vec[valid_pos])
        has_vel_vec = True
    else:
        raise KeyError("Provide Speed column, EN velocity columns, or East/North ENU columns to derive GPS kinematics.")

    if has_vel_vec:
        out["GPS East Vel (m/s)"] = np.where(valid, ve_vec, np.nan)
        out["GPS North Vel (m/s)"] = np.where(valid, vn_vec, np.nan)
    if has_vel_vec:
        out["GPS East Vel (m/s)"] = np.where(valid, ve_vec, np.nan)
        out["GPS North Vel (m/s)"] = np.where(valid, vn_vec, np.nan)
    if "vz" in out.columns:
        out["GPS Up Vel (m/s)"] = np.where(valid, pd.to_numeric(out["vz"], errors="coerce"), np.nan)
    speed = np.where(valid, speed, np.nan)
    out["GPS Speed (m/s)"] = speed
    valid_spd = valid & np.isfinite(speed)
    gps_acc = _segment_gradient(speed, t, valid_spd, max_gap_seconds)
    out["GPS Longitudinal Acc (m/s^2)"] = gps_acc

    if heading_col and heading_col in out.columns and out[heading_col].notna().any():
        heading_deg = pd.to_numeric(out[heading_col], errors="coerce").to_numpy(float)
    elif has_vel_vec:
        heading_deg = np.where(
            valid & np.isfinite(ve_vec) & np.isfinite(vn_vec) & (speed >= min_heading_speed_mps),
            np.rad2deg(np.arctan2(ve_vec, vn_vec)) % 360.0,
            np.nan,
        )
        out["GPS Course Heading (deg)"] = heading_deg
    else:
        heading_deg = None

    if heading_deg is not None:
        heading_rad = np.deg2rad(heading_deg)
        valid_h = valid & np.isfinite(heading_rad)
        valid_h &= speed >= min_heading_speed_mps
        yaw_rate_rad = _segment_gradient(heading_rad, t, valid_h, max_gap_seconds, unwrap=True)
        out["GPS Yaw Rate (deg/s)"] = np.rad2deg(yaw_rate_rad)
        out["GPS Centripetal Acc (m/s^2)"] = speed * yaw_rate_rad
    return out

def align_gps_to_imu_timeline(gps_df, gps_time_column, imu_timestamps, columns, max_gap_seconds=1.0, output_time_column="Continuous GPS Time (s)", valid_col="GPS Valid"):
    """
    Interpolate for analysis only, without bridging outages.

    A gap exceeding twice max_gap_seconds is never interpolated. The limit
    also bounds distance to the nearest sample. Each column uses its own
    finite observations. Use match_gps_epochs_to_imu for fusion updates.
    """
    imu_t = np.asarray(imu_timestamps, dtype=float)
    gps_t = pd.to_numeric(gps_df[gps_time_column], errors="coerce").to_numpy(float)
    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive.")
    if not np.all(np.isfinite(imu_t)) or np.any(np.diff(imu_t) <= 0):
        raise ValueError("IMU timestamps must be finite and strictly increasing.")
    valid = np.isfinite(gps_t)
    if valid_col and valid_col in gps_df.columns:
        valid &= gps_df[valid_col].fillna(False).to_numpy(bool)
    if np.any(np.diff(gps_t[valid]) <= 0):
        raise ValueError("Valid GPS timestamps must be strictly increasing.")

    aligned = pd.DataFrame({output_time_column: imu_t})

    def coverage(times):
        if not len(times):
            return np.zeros(len(imu_t), dtype=bool)
        right = np.searchsorted(times, imu_t)
        left = np.clip(right - 1, 0, len(times) - 1)
        right = np.clip(right, 0, len(times) - 1)
        exact = times[right] == imu_t
        inside = (imu_t >= times[0]) & (imu_t <= times[-1])
        bracket = (times[right] - times[left]) <= 2 * max_gap_seconds
        nearest = np.minimum(abs(imu_t - times[left]), abs(times[right] - imu_t))
        return inside & (exact | bracket) & (nearest <= max_gap_seconds)

    aligned["GPS Available"] = coverage(gps_t[valid])
    for col in columns:
        vals = pd.to_numeric(gps_df[col], errors="coerce").to_numpy(float)
        mask = valid & np.isfinite(vals)
        if not np.any(mask):
            aligned[col] = np.nan
            continue
        supported = coverage(gps_t[mask])
        interp = np.interp(imu_t, gps_t[mask], vals[mask])
        aligned[col] = np.where(supported, interp, np.nan)
    return aligned


def match_gps_epochs_to_imu(imu_timestamps, gps_df, gps_time_column, columns, max_tolerance_seconds=0.05, valid_col="GPS Valid"):
    """
    Map discrete GPS epochs to nearest IMU sample indices for ESKF measurement updates.
    """
    imu_t = np.asarray(imu_timestamps, dtype=float)
    gps_t = pd.to_numeric(gps_df[gps_time_column], errors="coerce").to_numpy(float)
    valid = np.isfinite(gps_t)
    if valid_col and valid_col in gps_df.columns:
        valid &= gps_df[valid_col].to_numpy(bool)

    update_mask = np.zeros(len(imu_t), dtype=bool)
    aligned = np.full((len(imu_t), len(columns)), np.nan, dtype=float)
    if not np.any(valid) or len(imu_t) == 0:
        return update_mask, aligned

    values = gps_df[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    best_dt = np.full(len(imu_t), np.inf, dtype=float)
    for row_idx in np.flatnonzero(valid):
        t_g = gps_t[row_idx]
        pos = int(np.searchsorted(imu_t, t_g))
        candidates = [c for c in (pos - 1, pos) if 0 <= c < len(imu_t)]
        nearest = min(candidates, key=lambda idx: abs(imu_t[idx] - t_g))
        err = abs(imu_t[nearest] - t_g)
        if err <= max_tolerance_seconds and err < best_dt[nearest]:
            best_dt[nearest] = err
            update_mask[nearest] = True
            aligned[nearest] = values[row_idx]

    return update_mask, aligned

def prepare_gps_fusion(imu_timestamps, gps_df, time_column, velocity_columns, position_cov_columns=None, velocity_cov_columns=None, min_heading_speed_mps=1.0):
    """
    Prepare discrete updates and a common-epoch position/velocity/heading start.
    """
    pos_cols = ["East (m)", "North (m)", "Up (m)"]
    mask, pos = match_gps_epochs_to_imu(imu_timestamps, gps_df, time_column, pos_cols)
    _, vel = match_gps_epochs_to_imu(imu_timestamps, gps_df, time_column, velocity_columns)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    usable = mask & np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(vel), axis=1) & (speed >= min_heading_speed_mps)
    if not np.any(usable):
        raise ValueError("Fusion needs a common valid position/velocity epoch with sufficient heading speed.")
    start = int(np.flatnonzero(usable)[0])

    def covariance(columns):
        if columns is None:
            return None
        _, diag = match_gps_epochs_to_imu(imu_timestamps, gps_df, time_column, columns)
        return diag[:, :, None] * np.eye(3)[None, :, :]

    return {
        "start": start, "mask": mask, "position": pos, "velocity": vel,
        "heading_deg": float(np.rad2deg(np.arctan2(vel[start, 0], vel[start, 1])) % 360),
        "position_cov": covariance(position_cov_columns),
        "velocity_cov": covariance(velocity_cov_columns),
    }


def confirmed_zupt_mask(imu_timestamps, interval_quality, gps_df, time_column, max_speed_mps=0.15, min_epochs=2):
    """
    Confirm each IMU candidate using discrete, aligned low-speed GPS epochs.
    """
    t = np.asarray(imu_timestamps, dtype=float)
    gt = pd.to_numeric(gps_df[time_column], errors="coerce").to_numpy(float)
    speed = pd.to_numeric(gps_df["GPS Speed (m/s)"], errors="coerce").to_numpy(float)
    valid = gps_df["GPS Valid"].fillna(False).to_numpy(bool) & np.isfinite(gt) & np.isfinite(speed)
    mask = np.zeros(len(t), dtype=bool)
    for _, row in interval_quality[interval_quality["candidate"]].iterrows():
        a, b = int(row.start_index), int(row.end_index)
        support = valid & (gt >= t[a]) & (gt <= t[b - 1])
        if support.sum() >= min_epochs and np.all(speed[support] <= max_speed_mps):
            mask[a:b] = True
    return mask
