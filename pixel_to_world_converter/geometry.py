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

from .config import CONVERSION_FACTOR, FOCAL_LENGTH, RAY_PARALLEL_TOLERANCE, SENSOR_WIDTH
from .errors import BatchProjectionError, ProjectionError
from .pose_estimation.smoothing import smoothed_positions
from .preprocessing import align_frames_to_sensors, log_positions_enu, log_velocities_enu
from .validation import prepare_drone_log, validate_video_metadata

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
    if not height > 0:
        raise ProjectionError(
            f"Camera is not above the ground plane: camera z {camera_position[2]:.3f} m, "
            f"ground_z {ground_z:.3f} m, height {height:.3f} m"
        )
    return height


def _ray_directions(
    pixels: NDArray[np.float64], rotations: NDArray[np.float64], k_inv: NDArray[np.float64]
) -> NDArray[np.float64]:
    """
    ENU ray directions (n, 3) for pixels (n, 2) and rotations (n, 3, 3).

    Elementwise products and sums only (no reduction), so each row's result is identical for
    any n and any memory layout of pixels. The homogeneous 1 multiplies exactly and is dropped.
    """
    m = rotations @ k_inv
    return m[:, :, 0] * pixels[:, 0, None] + m[:, :, 1] * pixels[:, 1, None] + m[:, :, 2]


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
    direction = _ray_directions(np.asarray(pixel, dtype=np.float64)[None, :2], rotation[None], k_inv)[0]
    if not direction[2] < -RAY_PARALLEL_TOLERANCE:
        raise ProjectionError(
            f"Ray through pixel ({pixel[0]}, {pixel[1]}) does not hit the ground plane in front of the "
            f"camera (ray direction ENU {np.array2string(direction, precision=4)})"
        )
    point = camera_position + (height / -direction[2]) * direction
    point[2] = ground_z
    return point


def pixels_to_ground(
    pixels: NDArray[np.float64],
    camera_positions: NDArray[np.float64],
    rotations: NDArray[np.float64],
    k_inv: NDArray[np.float64],
    ground_z: float = 0.0,
) -> NDArray[np.float64]:
    """ENU points (n, 3) where the rays through pixels (n, 2) meet z = ground_z.

    Row i uses camera_positions[i] (n, 3) and rotations[i] (n, 3, 3); agrees with
    pixel_to_ground row by row.

    Raises:
        BatchProjectionError: For the first pixel (in row order) whose camera is not above
            ground_z or whose ray is parallel to the ground or points above the horizon;
            its `row` is that pixel's index and its message is the scalar function's.
    """
    heights = camera_positions[:, 2] - ground_z
    directions = _ray_directions(pixels, rotations, k_inv)
    valid = (heights > 0) & (directions[:, 2] < -RAY_PARALLEL_TOLERANCE)
    if not valid.all():
        first = int(np.flatnonzero(~valid)[0])
        # Same ray computation as the batch, so the scalar function is expected to raise here;
        # if it does not, raise anyway so rays that miss the plane never yield points.
        try:
            pixel_to_ground(pixels[first], camera_positions[first], rotations[first], k_inv, ground_z)
        except ProjectionError as error:
            raise BatchProjectionError(first, str(error)) from error
        raise BatchProjectionError(
            first, f"Pixel {pixels[first].tolist()} failed the batch ground check but passed the scalar check"
        )
    points = camera_positions + (heights / -directions[:, 2])[:, None] * directions
    points[:, 2] = ground_z
    return points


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


def estimate_camera_poses(sensor_data_df: pd.DataFrame, video_fps: float, video_num_frames: int) -> CameraPoses:
    """Stages 1-4 (alignment, Kalman, RTS, rotations) shared by both pipeline functions.

    Frames with no log row within one frame time (after the log ends or across a gap) get
    their position by Kalman prediction from the last measurement, without a warning, so
    the log should cover the whole video.

    Raises:
        DataLoadError: If the drone log lacks required columns, has non-numeric values
            in them, or have missing values, or the video frame rate or frame count is not positive.
    """
    validate_video_metadata(video_fps, video_num_frames)
    sensor_data_df = prepare_drone_log(sensor_data_df)

    # Stage 1: nearest sensor row per frame
    alignment = align_frames_to_sensors(video_fps, video_num_frames, sensor_data_df)
    frame_to_sensor_idx = alignment.sensor_index
    frame_duration = 1.0 / video_fps

    # Stages 2-3: Kalman filter and RTS smoother on ENU [position, velocity]
    measurements = np.hstack([log_positions_enu(sensor_data_df), log_velocities_enu(sensor_data_df)])
    positions = smoothed_positions(measurements[frame_to_sensor_idx], alignment.has_measurement, frame_duration)

    # Stage 4: camera-to-world rotation per frame from the aligned gimbal angles
    gimbal = sensor_data_df[['gimbalRollRaw', 'gimbalPitchRaw', 'gimbalYawRaw']].to_numpy(dtype=np.float64)
    gimbal_deg = gimbal[frame_to_sensor_idx] / CONVERSION_FACTOR
    rotations = np.stack([
        camera_to_world_rotation(GimbalAngles(roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw))
        for roll, pitch, yaw in gimbal_deg
    ])
    return CameraPoses(positions=positions, rotations=rotations)
