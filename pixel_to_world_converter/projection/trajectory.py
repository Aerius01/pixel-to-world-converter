"""
Per-target trajectory processing: pixel detections to smoothed ENU world trajectories.

Each target (unique ID) is processed independently.
Positions and velocities are ENU: x = East, y = North (metres, metres per second).
"""

import math
from collections.abc import Hashable
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..config import MAX_VELOCITY, VELOCITY_BUFFER_SIZE
from ..errors import BatchProjectionError, DataLoadError, ProjectionError
from ..geometry import CameraPoses, pixels_to_ground
from ..preprocessing import EnuOrigin


class TrajectoryRecord(TypedDict):
    """One output row (WORLD_TRAJECTORY_SCHEMA columns)."""

    avg_pos_x: float        # East, metres
    avg_pos_y: float        # North, metres
    avg_vel_x: float        # East, m/s
    avg_vel_y: float        # North, m/s
    avg_vel: float          # speed, m/s
    avg_pixel_pos_x: int
    avg_pixel_pos_y: int
    angle: float            # degrees counterclockwise from East (0 = East, 90 = North)
    frame: int
    target_id: Hashable
    species_label: str
    ref_latitude: float
    ref_longitude: float
    ref_altitude: float


def step_velocities(
    positions: NDArray[np.float64], frames: NDArray[np.int64], time_per_frame_s: float
) -> NDArray[np.float64]:
    """
    Velocity of each step between consecutive detections, magnitude clamped to MAX_VELOCITY (m/s).

    Each step is divided by its real duration, (frame gap) * time_per_frame_s, so frames
    the target skipped do not inflate it.

    Args:
        positions: (n, 2) East, North positions in metres
        frames: (n,) strictly increasing frame numbers
        time_per_frame_s: Duration of one video frame in seconds

    Returns:
        (n - 1, 2) East, North step velocities in m/s

    Raises:
        DataLoadError: If frames do not strictly increase.
    """
    gaps = np.diff(frames)
    bad = np.flatnonzero(gaps <= 0)
    if bad.size:
        i = int(bad[0])
        raise DataLoadError(f"Frames must strictly increase, got {frames[i]} followed by {frames[i + 1]}")
    velocities = np.diff(positions, axis=0) / (gaps * time_per_frame_s)[:, None]
    speeds = np.linalg.norm(velocities, axis=1)
    scale = np.where(speeds > MAX_VELOCITY, MAX_VELOCITY / np.where(speeds > 0, speeds, 1.0), 1.0)
    return velocities * scale[:, None]


def trailing_mean(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Mean of values[max(0, j - window + 1) : j + 1] for every row j of (m, 2) values."""
    cumulative = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(ends - window, 0)
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)[:, None]


def detection_velocities(
    positions: NDArray[np.float64], frames: NDArray[np.int64], time_per_frame_s: float, window: int
) -> NDArray[np.float64]:
    """
    (n, 2) East, North velocity of each detection: trailing mean over `window` step velocities.

    The velocity at detection i is the mean of the last `window` step velocities up to step i.
    The last detection adds no step and repeats the previous mean; a single detection gets zeros.
    """
    step_means = trailing_mean(step_velocities(positions, frames, time_per_frame_s), window)
    return np.vstack([step_means, step_means[-1:] if len(step_means) else np.zeros((1, 2))])


class TrajectoryProcessor:
    """Projects each target's pixel detections onto the sea plane (z = 0) and smooths them."""

    def __init__(
        self,
        poses: CameraPoses,
        k_inv: NDArray[np.float64],
        video_fps: float,
        origin: EnuOrigin,
    ) -> None:
        """
        Args:
            poses: Per-frame camera positions and camera-to-world rotations (ENU)
            k_inv: Inverse camera intrinsic matrix
            video_fps: Video frame rate (frames per second)
            origin: Geodetic origin of the ENU frame
        """
        self.poses = poses
        self.k_inv = k_inv
        self.time_per_frame_s = 1.0 / video_fps
        self.origin = origin

    def _project(
        self, target_id: Hashable, pixels: NDArray[np.float64], frames: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """
        Ground (E, N) points of one target's pixels, one per detection.

        Raises:
            ProjectionError: If a pixel cannot be projected onto the sea plane (names target, frame, pixel)
        """
        positions = self.poses.positions[frames]
        rotations = self.poses.rotations[frames]
        try:
            return pixels_to_ground(pixels, positions, rotations, self.k_inv)[:, :2]
        except BatchProjectionError as error:
            raise ProjectionError(f"Target {target_id}, frame {int(frames[error.row])}: {error}") from error

    def process_target(
        self, target_id: Hashable, pixel_tracks: pd.DataFrame, species_label: str
    ) -> list[TrajectoryRecord]:
        """
        Process all detections of one target into trajectory records, in row order.

        The position is the projected point. The step velocity from detection i to i + 1 is
        the clamped finite difference divided by the real time between their frames; the
        reported velocity at detection i is the mean of the last VELOCITY_BUFFER_SIZE step
        velocities up to step i (the last detection adds no step and repeats the previous
        mean; a single detection has zero velocity).

        Args:
            target_id: Identifier of the tracked object
            pixel_tracks: DataFrame with integer columns [x, y, frame], frames strictly increasing
            species_label: Species classification string

        Returns:
            One record per detection

        Raises:
            ProjectionError: If a detection cannot be projected onto the sea plane
            DataLoadError: If the frames do not strictly increase
        """
        pixels = np.column_stack([pixel_tracks['x'].to_numpy(), pixel_tracks['y'].to_numpy()])
        frame_nums = pixel_tracks['frame'].to_numpy()
        positions = self._project(target_id, pixels.astype(np.float64), frame_nums)

        try:
            velocities = detection_velocities(positions, frame_nums, self.time_per_frame_s, VELOCITY_BUFFER_SIZE)
        except DataLoadError as error:
            raise DataLoadError(f"Target {target_id}: {error}") from error

        speeds = np.linalg.norm(velocities, axis=1)
        return [
            TrajectoryRecord(
                avg_pos_x=pos_x,
                avg_pos_y=pos_y,
                avg_vel_x=vel_x,
                avg_vel_y=vel_y,
                avg_vel=speed,
                avg_pixel_pos_x=int(u),
                avg_pixel_pos_y=int(v),
                angle=math.degrees(math.atan2(vel_y, vel_x)),
                frame=int(frame),
                target_id=target_id,
                species_label=species_label,
                ref_latitude=self.origin.latitude,
                ref_longitude=self.origin.longitude,
                ref_altitude=self.origin.altitude,
            )
            for (pos_x, pos_y), (vel_x, vel_y), speed, (u, v), frame in zip(
                positions.tolist(), velocities.tolist(), speeds.tolist(), pixels.tolist(), frame_nums.tolist(),
                strict=True,
            )
        ]


def prepare_pixel_tracks(target_df: pd.DataFrame) -> pd.DataFrame:
    """
    Columns [x, y, frame] of one target as integers (pixels rounded to the nearest integer).

    Args:
        target_df: DataFrame with at least columns [x, y, frame]

    Returns:
        DataFrame with integer columns [x, y, frame], in input row order
    """
    tracks_df = target_df[['x', 'y', 'frame']].copy()
    tracks_df['x'] = tracks_df['x'].round().astype(int)
    tracks_df['y'] = tracks_df['y'].round().astype(int)
    tracks_df['frame'] = tracks_df['frame'].astype(int)
    return tracks_df


def extract_species_label(labels: pd.Series) -> str:
    """Most common label of a target's labels (majority vote), or "Unknown" when there is none."""
    mode_result = labels.mode()
    return str(mode_result.iloc[0]) if len(mode_result) > 0 else "Unknown"
