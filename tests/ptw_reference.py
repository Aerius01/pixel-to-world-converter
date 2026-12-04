"""Independent reference camera model and synthetic drone logs, used only by the tests.

Built from the roadmap decisions (D1-D4, G1), not from the package code:
DJI gimbal angles as intrinsic Z-Y-X (yaw, pitch, roll) into NED, the optical frame
(x right, y down, z forward) mapped onto the gimbal body, then NED to ENU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pymap3d as pm
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from pixel_to_world_converter.config import CONVERSION_FACTOR, FOCAL_LENGTH, SENSOR_WIDTH

FloatArray = NDArray[np.float64]

# Columns: optical x (image right), y (image down), z (optical axis) in gimbal body axes (forward, right, down).
GIMBAL_FROM_OPTICAL: FloatArray = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
)
ENU_FROM_NED: FloatArray = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ]
)

ORIGIN_LATITUDE = 47.3769
ORIGIN_LONGITUDE = 8.5417
LOG_START_MS = 1_700_000_000_000.0


@dataclass(frozen=True)
class Gimbal:
    """DJI gimbal angles in degrees: yaw clockwise from North, pitch 0 = horizon, -90 = down."""

    roll: float
    pitch: float
    yaw: float


def reference_rotation(gimbal: Gimbal) -> FloatArray:
    """Rotation mapping camera optical-frame vectors to ENU."""
    ned_from_gimbal = Rotation.from_euler("ZYX", [gimbal.yaw, gimbal.pitch, gimbal.roll], degrees=True).as_matrix()
    return ENU_FROM_NED @ ned_from_gimbal @ GIMBAL_FROM_OPTICAL


def reference_intrinsics(width: int, height: int) -> FloatArray:
    """K per G1: square pixels, focal length in pixels from the sensor width, principal point at the centre."""
    f_px = FOCAL_LENGTH * width / SENSOR_WIDTH
    return np.array([[f_px, 0.0, width / 2.0], [0.0, f_px, height / 2.0], [0.0, 0.0, 1.0]])


def project_to_pixel(point_enu: FloatArray, camera_enu: FloatArray, rotation: FloatArray, k: FloatArray) -> FloatArray:
    """Pixel (u, v) of an ENU point; raises ValueError if the point is behind the camera."""
    in_camera = rotation.T @ (np.asarray(point_enu, dtype=float) - np.asarray(camera_enu, dtype=float))
    if in_camera[2] <= 0.0:
        raise ValueError(f"point {point_enu} is behind the camera at {camera_enu}")
    pixel = k @ (in_camera / in_camera[2])
    return pixel[:2]


def ray_to_ground(
    pixel: FloatArray, camera_enu: FloatArray, rotation: FloatArray, k: FloatArray, ground_z: float = 0.0
) -> FloatArray:
    """ENU point where the ray through a pixel meets z = ground_z; ValueError if it never does."""
    direction = rotation @ np.linalg.solve(k, np.array([pixel[0], pixel[1], 1.0]))
    scale = (ground_z - camera_enu[2]) / direction[2] if direction[2] != 0.0 else -1.0
    if scale <= 0.0:
        raise ValueError(f"ray through pixel {pixel} does not meet z = {ground_z}")
    return np.asarray(camera_enu, dtype=float) + scale * direction


@dataclass(frozen=True)
class Flight:
    """A synthetic flight sampled at the log rate: times, ENU positions and velocities, gimbal angles."""

    times_s: FloatArray  # (n,)
    positions_enu: FloatArray  # (n, 3)
    velocities_enu: FloatArray  # (n, 3), velocity over [t_k, t_k+1]
    gimbal: Gimbal


def piecewise_flight(
    start_enu: tuple[float, float, float],
    legs: list[tuple[float, tuple[float, float, float]]],
    gimbal: Gimbal,
    rate_hz: float = 10.0,
) -> Flight:
    """Flight made of constant-velocity legs, each (duration_s, ENU velocity); samples on a fixed grid."""
    total = sum(duration for duration, _ in legs)
    n_samples = int(round(total * rate_hz))
    times = np.arange(n_samples) / rate_hz
    ends = np.cumsum([duration for duration, _ in legs])
    leg_index = np.minimum(np.searchsorted(ends, times, side="right"), len(legs) - 1)
    leg_velocities = np.array([velocity for _, velocity in legs], dtype=float)
    velocities = leg_velocities[leg_index]
    dt = np.diff(times, prepend=0.0)
    previous_velocities = np.vstack([np.zeros((1, 3)), velocities[:-1]])
    positions = np.asarray(start_enu, dtype=float) + np.cumsum(previous_velocities * dt[:, None], axis=0)
    return Flight(times_s=times, positions_enu=positions, velocities_enu=velocities, gimbal=gimbal)


def flight_log(flight: Flight) -> pd.DataFrame:
    """Drone log table in the converter's input format (velocityX = North, Y = East, Z = Down; gimbal raw)."""
    east, north, up = flight.positions_enu.T
    latitude, longitude, _ = pm.enu2geodetic(east, north, up, ORIGIN_LATITUDE, ORIGIN_LONGITUDE, 0.0)
    n = len(flight.times_s)
    return pd.DataFrame(
        {
            "time(millisecond)": LOG_START_MS + np.round(flight.times_s * 1000.0),
            "latitude": np.asarray(latitude, dtype=float),
            "longitude": np.asarray(longitude, dtype=float),
            "altitude(m)": up,
            "velocityX(mps)": flight.velocities_enu[:, 1],
            "velocityY(mps)": flight.velocities_enu[:, 0],
            "velocityZ(mps)": -flight.velocities_enu[:, 2],
            "gimbalPitchRaw": np.full(n, flight.gimbal.pitch * CONVERSION_FACTOR),
            "gimbalRollRaw": np.full(n, flight.gimbal.roll * CONVERSION_FACTOR),
            "gimbalYawRaw": np.full(n, flight.gimbal.yaw * CONVERSION_FACTOR),
        }
    )
