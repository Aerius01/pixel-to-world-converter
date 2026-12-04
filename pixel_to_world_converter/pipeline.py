"""
Pipeline functions: pixel tracks to ENU world trajectories, and per-frame ground homographies.

Stages:
1. Sensor alignment: map video frames to the nearest sensor rows
2. Forward Kalman filter: camera position and velocity from GPS and logged velocity
3. RTS smoother: backward pass refining the positions
4. Camera rotations from the gimbal angles
5. Projection of pixels onto the sea plane (z = 0, or ground_z for homographies)

Stages 1-4 are `geometry.estimate_camera_poses`. World frame: ENU (x = East,
y = North, z = Up, metres), origin at the first log row's latitude/longitude at
altitude 0 (sea level).
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .errors import ProjectionError
from .geometry import estimate_camera_poses, ground_homography, intrinsic_matrix
from .preprocessing import enu_origin
from .projection import TrajectoryProcessor, extract_species_label, prepare_pixel_tracks
from .schema import WORLD_TRAJECTORY_SCHEMA
from .validation import prepare_drone_log, prepare_image_tracks, validate_video_metadata


def convert_pixel_to_world(
    image_tracks_df: pd.DataFrame,
    sensor_data_df: pd.DataFrame,
    video_fps: float,
    video_width: int,
    video_height: int,
    video_num_frames: int,
) -> pd.DataFrame:
    """
    Convert pixel tracks to smoothed world trajectories in ENU metres on the sea plane.

    Args:
        image_tracks_df: DataFrame with columns [id, x, y, frame, label] (pixel coordinates)
        sensor_data_df: Drone log (see DRONE_LOG_SCHEMA); row 0 = video frame 0
        video_fps: Video frame rate (frames per second)
        video_width: Video frame width in pixels
        video_height: Video frame height in pixels
        video_num_frames: Total number of frames in video

    Returns:
        DataFrame with one row per detection:
        - avg_pos_x, avg_pos_y: world position, East and North in metres
        - avg_vel_x, avg_vel_y, avg_vel: velocity East, North and speed in m/s
        - angle: heading in degrees counterclockwise from East (0 = East, 90 = North)
        - avg_pixel_pos_x, avg_pixel_pos_y, frame, target_id, species_label
        - ref_latitude, ref_longitude, ref_altitude: ENU origin (altitude 0 = sea level)

    Raises:
        DataLoadError: If a table lacks required columns, the drone log has
            non-numeric, missing or infinite values in them or decreasing times, the
            tracks have missing, non-numeric or infinite x/y/frame, a missing id or fractional frames,
            a track frame is outside 0..video_num_frames - 1, a target's frames do not strictly
            increase in row order, or the video metadata
            is invalid (fps not finite and positive,
            frame count, width or height below 1)
        ProjectionError: If a detection cannot be projected onto the sea plane
            (the message names the target, frame and pixel); the conversion is aborted
    """
    validate_video_metadata(video_fps, video_num_frames, video_width, video_height)
    image_tracks_df = prepare_image_tracks(image_tracks_df, video_num_frames)
    sensor_data_df = prepare_drone_log(sensor_data_df)

    poses = estimate_camera_poses(sensor_data_df, video_fps, video_num_frames)
    k_inv = np.linalg.inv(intrinsic_matrix(video_width, video_height))
    processor = TrajectoryProcessor(poses=poses, k_inv=k_inv, video_fps=video_fps, origin=enu_origin(sensor_data_df))

    pixel_tracks = prepare_pixel_tracks(image_tracks_df)
    species_labels = image_tracks_df.groupby('id', sort=False)['label'].agg(extract_species_label)
    records = []
    for target_id, target_pixels in pixel_tracks.groupby(image_tracks_df['id'], sort=False):
        records.extend(processor.process_target(target_id, target_pixels, species_labels[target_id]))
    return pd.DataFrame(records, columns=WORLD_TRAJECTORY_SCHEMA.get_output_columns())


def build_frame_homographies(
    sensor_data_df: pd.DataFrame,
    video_fps: float,
    video_width: int,
    video_height: int,
    video_num_frames: int,
    ground_z: float = 0.0,
) -> NDArray[np.float64]:
    """
    Precompute a 3x3 ground-plane homography for every video frame.

    Each H maps pixels to ENU (East, North) metres on the plane z = ground_z:
    [E, N, w] = H @ [u, v, 1], position = (E / w, N / w).

    Valid ground pixels have w < 0 in these homographies, so H must not be rescaled
    by a negative factor (e.g. H / H[2, 2], which flips the sign of w and makes
    project_bbox reject every box); a positively scaled H is fine.

    Args:
        sensor_data_df: Drone log (see DRONE_LOG_SCHEMA); row 0 = video frame 0
        video_fps: Video frame rate (frames per second)
        video_width: Video frame width in pixels
        video_height: Video frame height in pixels
        video_num_frames: Total number of frames in video
        ground_z: Height of the ground plane in metres (default 0.0 = sea level)

    Returns:
        ndarray of shape (video_num_frames, 3, 3). Apply with project_bbox().

    Raises:
        DataLoadError: If the drone log lacks required columns, has non-numeric,
            missing or infinite values in them, times that decrease, or invalid video
            metadata (fps, frame count, width or height)
        ProjectionError: If the camera is not above ground_z in some frame
    """
    validate_video_metadata(video_fps, video_num_frames, video_width, video_height)
    poses = estimate_camera_poses(sensor_data_df, video_fps, video_num_frames)
    k_inv = np.linalg.inv(intrinsic_matrix(video_width, video_height))
    homographies = np.zeros((video_num_frames, 3, 3))
    for frame in range(video_num_frames):
        try:
            homographies[frame] = ground_homography(poses.positions[frame], poses.rotations[frame], k_inv, ground_z)
        except ProjectionError as error:
            raise ProjectionError(f"Frame {frame}: {error}") from error
    return homographies
