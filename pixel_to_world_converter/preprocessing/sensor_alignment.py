"""
Sensor data preprocessing: frame-to-sensor alignment and conversion of the log to ENU.

The world frame is East-North-Up (ENU), origin at the first log row's latitude and
longitude at altitude 0 (sea level).

Key functions:
- enu_origin: The ENU origin of a log
- align_frames_to_sensors: Map each video frame to the nearest sensor measurement
- log_positions_enu: GPS positions as ENU metres
- log_velocities_enu: Logged NED velocities as ENU metres per second
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymap3d as pm
from numpy.typing import NDArray


@dataclass(frozen=True)
class EnuOrigin:
    """Geodetic origin of the ENU frame (degrees, metres above the WGS84 ellipsoid)."""

    latitude: float
    longitude: float
    altitude: float = 0.0


@dataclass(frozen=True)
class FrameAlignment:
    """Per-frame sensor alignment."""

    sensor_index: NDArray[np.intp]  # nearest sensor row per frame
    has_measurement: NDArray[np.bool_]  # True where that row is within one frame time of the frame


def enu_origin(sensor_df: pd.DataFrame) -> EnuOrigin:
    """ENU origin: the first log row's latitude/longitude at altitude 0 (sea level)."""
    return EnuOrigin(latitude=float(sensor_df['latitude'].iloc[0]), longitude=float(sensor_df['longitude'].iloc[0]))


def align_frames_to_sensors(
    video_fps: float, video_num_frames: int, sensor_data_df: pd.DataFrame
) -> FrameAlignment:
    """
    Map each video frame to its nearest sensor measurement timestamp.

    Frame times are k / fps; sensor times are relative to the first log row, so row 0
    corresponds to frame 0. The nearest sensor row is found by binary search (ties go
    to the earlier row).

    Args:
        video_fps: Video frame rate (frames per second)
        video_num_frames: Total number of frames in video
        sensor_data_df: DataFrame with 'time(millisecond)' column

    Returns:
        FrameAlignment: the sensor row index for each frame (n_frames,) and whether
        that row lies within one frame time of the frame
    """
    frame_duration = 1.0 / video_fps
    frame_times = np.arange(video_num_frames) * frame_duration

    times_ms = sensor_data_df['time(millisecond)'].to_numpy(dtype=np.float64)
    sensor_times = (times_ms - times_ms[0]) / 1000

    # Index of the first sensor time >= frame time
    insert_idx = np.searchsorted(sensor_times, frame_times, side='left')

    left_idx = np.clip(insert_idx - 1, 0, len(sensor_times) - 1)
    right_idx = np.clip(insert_idx, 0, len(sensor_times) - 1)

    left_dist = np.abs(sensor_times[left_idx] - frame_times)
    right_dist = np.abs(sensor_times[right_idx] - frame_times)

    frame_to_sensor_idx = np.where(left_dist <= right_dist, left_idx, right_idx)

    has_measurement = np.abs(sensor_times[frame_to_sensor_idx] - frame_times) < frame_duration
    return FrameAlignment(sensor_index=frame_to_sensor_idx, has_measurement=has_measurement)


def log_positions_enu(sensor_df: pd.DataFrame) -> NDArray[np.float64]:
    """
    Convert the log's GPS positions to ENU metres (WGS84, via pymap3d).

    Origin: `enu_origin`, so z is the height above the sea (`altitude(m)` is treated
    as height above the sea).

    Args:
        sensor_df: DataFrame with columns [latitude, longitude, altitude(m)]

    Returns:
        ndarray (n_rows, 3) of [east, north, up] in metres
    """
    origin = enu_origin(sensor_df)
    lats = sensor_df['latitude'].to_numpy(dtype=np.float64)
    lons = sensor_df['longitude'].to_numpy(dtype=np.float64)
    alts = sensor_df['altitude(m)'].to_numpy(dtype=np.float64)

    east, north, up = pm.geodetic2enu(
        lats, lons, alts,
        origin.latitude, origin.longitude, origin.altitude,
        ell=pm.Ellipsoid.from_name("wgs84"),
        deg=True,
    )
    return np.column_stack([east, north, up])


def log_velocities_enu(sensor_df: pd.DataFrame) -> NDArray[np.float64]:
    """
    Convert the log's NED velocities to ENU: [velocityY, velocityX, -velocityZ].

    The log's velocityX is +North, velocityY +East and velocityZ +Down.

    Args:
        sensor_df: DataFrame with columns [velocityX(mps), velocityY(mps), velocityZ(mps)]

    Returns:
        ndarray (n_rows, 3) of [v_east, v_north, v_up] in metres per second
    """
    return np.column_stack([
        sensor_df['velocityY(mps)'].to_numpy(dtype=np.float64),
        sensor_df['velocityX(mps)'].to_numpy(dtype=np.float64),
        -sensor_df['velocityZ(mps)'].to_numpy(dtype=np.float64),
    ])
