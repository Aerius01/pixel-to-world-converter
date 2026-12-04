"""
Camera geometry in the East-North-Up (ENU) world frame.

World frame: x = East, y = North, z = Up in metres; origin at the first log row's
latitude/longitude at altitude 0 (sea level). Camera optical frame: x = image right,
y = image down, z = optical axis. Gimbal angles follow DJI: yaw clockwise from North,
pitch 0 = horizon and -90 = straight down, roll about the camera's forward axis.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .config import (
    CONVERSION_FACTOR,
    FOCAL_LENGTH,
    KF_DOF,
    KF_INITIAL_COVARIANCE_SCALE,
    KF_MEASUREMENT_NOISE_SCALE,
    KF_PROCESS_NOISE_SCALE,
    RAY_PARALLEL_TOLERANCE,
    SENSOR_WIDTH,
)
from .errors import ProjectionError
from .pose_estimation import RTSSmoother, StaticKalmanFilter
from .preprocessing import align_frames_to_sensors, log_positions_enu, log_velocities_enu
from .validation import prepare_drone_log

# Optical frame (x right, y down, z forward) to gimbal body frame (x forward, y right, z down).
# Columns are the optical axes expressed in the body frame.
_OPTICAL_TO_BODY = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])

# NED to ENU: east = NED y, north = NED x, up = -NED z.
_NED_TO_ENU = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
])


@dataclass(frozen=True)
class GimbalAngles:
    """Gimbal orientation in DJI degrees (raw log value / CONVERSION_FACTOR)."""

    roll_deg: float   # about the camera's forward axis, positive = right side down
    pitch_deg: float  # 0 = horizon, -90 = straight down
    yaw_deg: float    # clockwise from North


@dataclass(frozen=True)
class CameraPoses:
    """Per-frame camera positions (ENU metres, RTS-smoothed) and camera-to-world rotations."""

    positions: NDArray[np.float64]  # (n_frames, 3)
    rotations: NDArray[np.float64]  # (n_frames, 3, 3)


def _rot_x(angle_rad: float) -> NDArray[np.float64]:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(angle_rad: float) -> NDArray[np.float64]:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(angle_rad: float) -> NDArray[np.float64]:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def camera_to_world_rotation(angles: GimbalAngles) -> NDArray[np.float64]:
    """3x3 matrix mapping camera optical-frame vectors (x right, y down, z optical axis) to ENU.

    Intrinsic Z-Y-X (yaw, pitch, roll) rotation of the gimbal body frame into NED,
    then NED to ENU.
    """
    body_to_ned = (
        _rot_z(np.deg2rad(angles.yaw_deg))
        @ _rot_y(np.deg2rad(angles.pitch_deg))
        @ _rot_x(np.deg2rad(angles.roll_deg))
    )
    return _NED_TO_ENU @ body_to_ned @ _OPTICAL_TO_BODY


def intrinsic_matrix(video_width: int, video_height: int) -> NDArray[np.float64]:
    """3x3 K from FOCAL_LENGTH and SENSOR_WIDTH (square pixels, principal point at the image centre)."""
    focal_px = FOCAL_LENGTH * video_width / SENSOR_WIDTH
    return np.array([
        [focal_px, 0.0, video_width / 2],
        [0.0, focal_px, video_height / 2],
        [0.0, 0.0, 1.0],
    ])


def _require_height_above_ground(camera_position: NDArray[np.float64], ground_z: float) -> float:
    height = float(camera_position[2] - ground_z)
    if height <= 0:
        raise ProjectionError(
            f"Camera is not above the ground plane: camera z {camera_position[2]:.3f} m, "
            f"ground_z {ground_z:.3f} m, height {height:.3f} m"
        )
    return height


def pixel_to_ground(
    pixel: NDArray[np.float64],
    camera_position: NDArray[np.float64],
    rotation: NDArray[np.float64],
    k_inv: NDArray[np.float64],
    ground_z: float = 0.0,
) -> NDArray[np.float64]:
    """ENU point (3,) where the ray through pixel (u, v) meets z = ground_z.

    Raises:
        ProjectionError: If the camera is not above ground_z, or the ray is parallel
            to the ground or points above the horizon.
    """
    height = _require_height_above_ground(camera_position, ground_z)
    direction = rotation @ k_inv @ np.array([pixel[0], pixel[1], 1.0])
    if direction[2] > -RAY_PARALLEL_TOLERANCE:
        raise ProjectionError(
            f"Ray through pixel ({pixel[0]}, {pixel[1]}) does not hit the ground plane in front of the "
            f"camera (ray direction ENU {np.array2string(direction, precision=4)})"
        )
    point = camera_position + (height / -direction[2]) * direction
    point[2] = ground_z
    return point


def ground_homography(
    camera_position: NDArray[np.float64],
    rotation: NDArray[np.float64],
    k_inv: NDArray[np.float64],
    ground_z: float = 0.0,
) -> NDArray[np.float64]:
    """3x3 H with [E, N, w] = H @ [u, v, 1]; agrees with pixel_to_ground wherever that is defined.

    For a pixel with ray direction d = rotation @ k_inv @ [u, v, 1], w = d_z, which is
    negative for every pixel that looks down onto the ground.

    Raises:
        ProjectionError: If the camera is not above ground_z.
    """
    _require_height_above_ground(camera_position, ground_z)
    ray_matrix = rotation @ k_inv
    depth = ground_z - camera_position[2]
    return np.stack([
        camera_position[0] * ray_matrix[2] + depth * ray_matrix[0],
        camera_position[1] * ray_matrix[2] + depth * ray_matrix[1],
        ray_matrix[2],
    ])


def _filter_states(
    measurements: NDArray[np.float64], use_measurement: NDArray[np.bool_], frame_duration: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Forward Kalman pass over per-frame ENU measurements [pos, vel]; returns states and variance diagonals."""
    # TODO: Investigate optimal noise attribution for camera pose estimation.
    # ORIGINAL C++ PARAMETERS (main.cpp:127, from master_thesis_project-main-HU):
    #   - pos_variance = POS_VAR * 10 = 6.0      # GPS horizontal position noise
    #   - alt_variance = Z_POS_VAR * 10 = 2.0    # GPS altitude noise
    #   - vel_variance = VEL_VAR * 10 = 2.0      # IMU velocity noise
    #   - out_q = OUTER_Q_FACTOR * 10 = 100.0    # Process noise outer factor
    #   - in_q = INNER_Q_FACTOR = 0.5            # Process noise inner factor (time-adaptive)
    #   - P_initial = INIT_STATE_VAR * I = 10 * I(6)  # Initial covariance
    #   - R: Per-state variances (pos_variance for x,y; alt_variance for z; vel_variance for vx,vy,vz)
    #   - Q: Time-adaptive Q(dt) using in_q and out_q scaling factors
    # The static noise matrices date back to the port from C++ to Python.
    n_frames = len(measurements)
    states = np.zeros((n_frames, KF_DOF))
    variances = np.zeros((n_frames, KF_DOF))

    kalman_filter = StaticKalmanFilter(
        initial_state=measurements[0],
        R=KF_MEASUREMENT_NOISE_SCALE * np.eye(KF_DOF),
        Q=KF_PROCESS_NOISE_SCALE * np.eye(KF_DOF),
        P_initial=KF_INITIAL_COVARIANCE_SCALE * np.eye(KF_DOF),
    )
    for k in range(n_frames):
        if k > 0:
            kalman_filter.predict(frame_duration)
            # Update only when the nearest sensor row is within one frame of the frame time
            if use_measurement[k]:
                kalman_filter.update(measurements[k])
        states[k] = kalman_filter.state
        variances[k] = np.diagonal(kalman_filter.P)
    return states, variances


def _smooth_positions(
    states: NDArray[np.float64], variances: NDArray[np.float64], frame_duration: float
) -> NDArray[np.float64]:
    """Backward RTS pass over the Kalman states; returns the smoothed positions (n_frames, 3)."""
    n_frames = len(states)
    positions = np.zeros((n_frames, 3))
    smoother = RTSSmoother(frame_duration, dof=KF_DOF)
    for k in range(n_frames - 1, -1, -1):
        smoothed_state, _ = smoother.update(states[k], np.diag(variances[k]))
        positions[k] = smoothed_state[:3]
    return positions


def estimate_camera_poses(sensor_data_df: pd.DataFrame, video_fps: float, video_num_frames: int) -> CameraPoses:
    """Stages 1-4 (alignment, Kalman, RTS, rotations) shared by both pipeline functions.

    Raises:
        DataLoadError: If the drone log lacks required columns, has non-numeric values
            in them, or velocity values are missing.
    """
    sensor_data_df = prepare_drone_log(sensor_data_df)

    # Stage 1: nearest sensor row per frame
    frame_times, sensor_times, frame_to_sensor_idx = align_frames_to_sensors(
        video_fps, video_num_frames, sensor_data_df
    )
    frame_duration = 1.0 / video_fps
    use_measurement = np.abs(sensor_times[frame_to_sensor_idx] - frame_times) < frame_duration

    # Stages 2-3: Kalman filter and RTS smoother on ENU [position, velocity]
    measurements = np.hstack([log_positions_enu(sensor_data_df), log_velocities_enu(sensor_data_df)])
    states, variances = _filter_states(measurements[frame_to_sensor_idx], use_measurement, frame_duration)
    positions = _smooth_positions(states, variances, frame_duration)

    # Stage 4: camera-to-world rotation per frame from the aligned gimbal angles
    gimbal = sensor_data_df[['gimbalRollRaw', 'gimbalPitchRaw', 'gimbalYawRaw']].to_numpy(dtype=np.float64)
    gimbal_deg = gimbal[frame_to_sensor_idx] / CONVERSION_FACTOR
    rotations = np.stack([
        camera_to_world_rotation(GimbalAngles(roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw))
        for roll, pitch, yaw in gimbal_deg
    ])
    return CameraPoses(positions=positions, rotations=rotations)
