"""
Per-target trajectory processing: pixel detections to smoothed ENU world trajectories.

Each target (unique ID) is processed independently with its own rolling buffers.
Positions and velocities are ENU: x = East, y = North (metres, metres per second).
"""

import math
from collections import deque
from collections.abc import Callable, Hashable
from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..config import MAX_VELOCITY, POSITION_BUFFER_SIZE, VELOCITY_BUFFER_SIZE
from ..errors import DataLoadError, ProjectionError
from ..geometry import CameraPoses, pixel_to_ground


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


def create_rolling_buffer(
    size: int,
) -> tuple[Callable[[NDArray[np.float64]], NDArray[np.float64]], Callable[[], NDArray[np.float64]]]:
    """
    Create a rolling mean over the last `size` 3-vectors.

    Returns:
        (update, get_value): update(new_value) adds a value and returns the new mean;
        get_value() returns the current mean (zeros before the first update)
    """
    buffer: deque[NDArray[np.float64]] = deque(maxlen=size)
    avg = np.zeros(3)
    running_sum = np.zeros(3)

    def update(new_value: NDArray[np.float64]) -> NDArray[np.float64]:
        nonlocal avg, running_sum
        if len(buffer) == size:
            running_sum = running_sum - buffer[0]
        buffer.append(new_value)
        running_sum = running_sum + new_value
        avg = running_sum / len(buffer)
        return avg

    def get_value() -> NDArray[np.float64]:
        return avg

    return update, get_value


def compute_world_velocity(
    current_position: NDArray[np.float64], last_position: NDArray[np.float64], time_per_frame_ms: float
) -> NDArray[np.float64]:
    """Finite-difference velocity over one frame time, magnitude clamped to MAX_VELOCITY (m/s)."""
    velocity = (current_position - last_position) * 1000 / time_per_frame_ms
    speed = float(np.linalg.norm(velocity))
    if speed > MAX_VELOCITY:
        velocity = (MAX_VELOCITY / speed) * velocity
    return velocity


class TrajectoryProcessor:
    """Projects each target's pixel detections onto the sea plane (z = 0) and smooths them."""

    def __init__(
        self,
        poses: CameraPoses,
        k_inv: NDArray[np.float64],
        video_fps: float,
        gps_reference: tuple[float, float, float],
    ) -> None:
        """
        Args:
            poses: Per-frame camera positions and camera-to-world rotations (ENU)
            k_inv: Inverse camera intrinsic matrix
            video_fps: Video frame rate (frames per second)
            gps_reference: (latitude, longitude, altitude) of the ENU origin
        """
        self.poses = poses
        self.k_inv = k_inv
        self.time_per_frame_ms = 1000.0 / video_fps
        self.gps_reference = gps_reference

    def _project(self, target_id: Hashable, pixel: NDArray[np.float64], frame_num: int) -> NDArray[np.float64]:
        """
        Ground (E, N) point of one pixel in one frame.

        Raises:
            DataLoadError: If frame_num is not a frame of the video
            ProjectionError: If the pixel cannot be projected onto the sea plane
        """
        n_frames = len(self.poses.positions)
        if not 0 <= frame_num < n_frames:
            raise DataLoadError(
                f"Target {target_id}: track frame {frame_num} is outside the video's frames 0..{n_frames - 1}"
            )
        try:
            return pixel_to_ground(pixel, self.poses.positions[frame_num], self.poses.rotations[frame_num], self.k_inv)
        except ProjectionError as error:
            raise ProjectionError(
                f"Target {target_id}, frame {frame_num}, pixel ({pixel[0]}, {pixel[1]}): {error}"
            ) from error

    def process_target(
        self, target_id: Hashable, pixel_tracks: pd.DataFrame, species_label: str
    ) -> list[TrajectoryRecord]:
        """
        Process all detections of one target into trajectory records, in row order.

        The velocity of detection i is the clamped finite difference to detection i + 1;
        the position mean covers POSITION_BUFFER_SIZE detections and the velocity mean
        VELOCITY_BUFFER_SIZE velocities.

        Args:
            target_id: Identifier of the tracked object
            pixel_tracks: DataFrame with integer columns [x, y, frame]
            species_label: Species classification string

        Returns:
            One record per detection

        Raises:
            DataLoadError: If a detection's frame is outside the video's frames
            ProjectionError: If a detection cannot be projected onto the sea plane
        """
        update_position, _ = create_rolling_buffer(POSITION_BUFFER_SIZE)
        update_velocity, get_velocity = create_rolling_buffer(VELOCITY_BUFFER_SIZE)

        pixels = pixel_tracks[['x', 'y']].to_numpy()
        frame_nums = pixel_tracks['frame'].to_numpy()
        world_positions = [
            self._project(target_id, pixel.astype(np.float64), int(frame_num))
            for pixel, frame_num in zip(pixels, frame_nums, strict=True)
        ]

        records: list[TrajectoryRecord] = []
        for i, world_pos in enumerate(world_positions):
            avg_position = update_position(world_pos)
            if i + 1 < len(world_positions):
                update_velocity(compute_world_velocity(world_positions[i + 1], world_pos, self.time_per_frame_ms))
            avg_velocity = get_velocity()

            records.append(TrajectoryRecord(
                avg_pos_x=float(avg_position[0]),
                avg_pos_y=float(avg_position[1]),
                avg_vel_x=float(avg_velocity[0]),
                avg_vel_y=float(avg_velocity[1]),
                avg_vel=float(np.linalg.norm(avg_velocity)),
                avg_pixel_pos_x=int(pixels[i][0]),
                avg_pixel_pos_y=int(pixels[i][1]),
                angle=math.degrees(math.atan2(avg_velocity[1], avg_velocity[0])),
                frame=int(frame_nums[i]),
                target_id=target_id,
                species_label=species_label,
                ref_latitude=self.gps_reference[0],
                ref_longitude=self.gps_reference[1],
                ref_altitude=self.gps_reference[2],
            ))
        return records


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


def extract_species_label(target_rows: pd.DataFrame) -> str:
    """Most common label of a target (majority vote), or "Unknown" when there is none."""
    if 'label' not in target_rows.columns or len(target_rows) == 0:
        return "Unknown"
    mode_result = target_rows['label'].mode()
    return str(mode_result.iloc[0]) if len(mode_result) > 0 else "Unknown"
