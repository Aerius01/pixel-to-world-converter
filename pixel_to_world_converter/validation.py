"""
Validation of the input tables shared by every pipeline entry point.

The pipeline functions accept DataFrames directly, so the checks live here rather
than in the file-based wrappers: whichever entry point is used, the same checks run.
"""

import numbers

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .errors import DataLoadError
from .schema import DRONE_LOG_SCHEMA, IMAGE_TRACKS_SCHEMA


def _require_columns(df, schema, description):
    missing_columns = schema.validate(df)
    if missing_columns:
        error_msg = f"{description} is missing required columns: {', '.join(missing_columns)}\n"
        error_msg += f"Required columns: {', '.join(schema.get_required_columns())}"
        raise DataLoadError(error_msg)


def validate_video_metadata(
    video_fps: float, video_num_frames: int, video_width: int | None = None, video_height: int | None = None
) -> None:
    """
    Check the video metadata passed alongside the tables.

    Raises:
        DataLoadError: Unless video_fps is a finite real number > 0, video_num_frames is an
            integer >= 1 and, where given, video_width and video_height are integers >= 1
    """
    problems = []

    def is_integer(value: object) -> bool:
        return isinstance(value, numbers.Integral) and not isinstance(value, bool)

    if not (isinstance(video_fps, numbers.Real) and not isinstance(video_fps, bool)):
        problems.append("video_fps must be a real number")
    elif not (np.isfinite(video_fps) and video_fps > 0):
        problems.append("video_fps must be finite and > 0")
    if not is_integer(video_num_frames):
        problems.append("video_num_frames must be an integer")
    elif not video_num_frames >= 1:
        problems.append("video_num_frames must be >= 1")
    for name, value in (("video_width", video_width), ("video_height", video_height)):
        if value is None:
            continue
        if not is_integer(value):
            problems.append(f"{name} must be an integer")
        elif not value >= 1:
            problems.append(f"{name} must be >= 1")
    if problems:
        raise DataLoadError(
            f"Invalid video metadata: {'; '.join(problems)}; got video_fps={video_fps}, "
            f"video_num_frames={video_num_frames}, video_width={video_width}, video_height={video_height}"
        )


def prepare_image_tracks(image_tracks_df: pd.DataFrame, video_num_frames: int) -> pd.DataFrame:
    """
    Check the image tracks table and keep only its required columns.

    Args:
        image_tracks_df: DataFrame with at least the IMAGE_TRACKS_SCHEMA columns
        video_num_frames: Total number of frames in the video

    Returns:
        pd.DataFrame: The required columns only, indexed from 0

    Raises:
        DataLoadError: If required columns are missing, id, x, y or frame has missing
            or non-numeric values, x, y or frame is infinite, a frame is not a whole number, a track frame is outside
            0..video_num_frames - 1, or a target's frames do not strictly increase in row order
    """
    _require_columns(image_tracks_df, IMAGE_TRACKS_SCHEMA, "Image tracks")
    tracks = image_tracks_df[IMAGE_TRACKS_SCHEMA.get_required_columns()].reset_index(drop=True)
    tracks = tracks.assign(**{column: pd.to_numeric(tracks[column], errors='coerce') for column in ('x', 'y', 'frame')})
    for column in ('id', 'x', 'y', 'frame'):
        missing = tracks[column].isna().to_numpy()
        if missing.any():
            raise DataLoadError(
                f"Image tracks have {int(missing.sum())} missing or non-numeric values in column '{column}' "
                f"(first at row {int(np.flatnonzero(missing)[0])}); id, x, y and frame must be filled in every row"
            )
    for column in ('x', 'y', 'frame'):
        infinite = np.isinf(tracks[column].to_numpy(dtype=np.float64))
        if infinite.any():
            raise DataLoadError(
                f"Image tracks have infinite values in column '{column}' "
                f"(first at row {int(np.flatnonzero(infinite)[0])})"
            )
    raw_frames = tracks['frame'].to_numpy(dtype=np.float64)
    fractional = raw_frames != np.floor(raw_frames)
    if fractional.any():
        first = int(np.flatnonzero(fractional)[0])
        raise DataLoadError(
            f"Target {tracks['id'].iloc[first]}: track frame {raw_frames[first]} is not a whole number"
        )
    frames = raw_frames.astype(np.int64)
    outside = (frames < 0) | (frames >= video_num_frames)
    if outside.any():
        first = int(np.flatnonzero(outside)[0])
        raise DataLoadError(
            f"Target {tracks['id'].iloc[first]}: track frame {frames[first]} is outside "
            f"the video's frames 0..{video_num_frames - 1}"
        )
    previous_frames = _previous_frame_of_target(tracks['id'], frames)
    not_increasing = frames <= previous_frames
    if not_increasing.any():
        first = int(np.flatnonzero(not_increasing)[0])
        raise DataLoadError(
            f"Target {tracks['id'].iloc[first]}: track frames must strictly increase in row order, "
            f"got frame {int(previous_frames[first])} then {frames[first]} (row {first})"
        )
    return tracks


def _previous_frame_of_target(target_ids: pd.Series, frames: NDArray[np.int64]) -> NDArray[np.float64]:
    """Frame of the previous row of the same target (NaN for a target's first row)."""
    return pd.Series(frames, index=target_ids.index).groupby(target_ids, sort=False).shift(1).to_numpy(dtype=np.float64)


def prepare_drone_log(sensor_data_df):
    """
    Check the drone log table and return its required columns as floats.

    The table may come straight from a CSV read as text; every required column is
    converted to float here, with empty cells treated as missing (as a CSV read gives).

    Args:
        sensor_data_df: DataFrame with at least the DRONE_LOG_SCHEMA columns

    Returns:
        pd.DataFrame: The required columns as floats, indexed from 0

    Raises:
        DataLoadError: If required columns are missing or not numeric, the log has no
            rows, missing or infinite values, or the time column decreases
    """
    _require_columns(sensor_data_df, DRONE_LOG_SCHEMA, "Drone log")
    try:
        required = sensor_data_df[DRONE_LOG_SCHEMA.get_required_columns()]
        required = required.where(required != "")
        prepared = required.astype(float).reset_index(drop=True)
    except (TypeError, ValueError) as e:
        raise DataLoadError(f"Drone log has non-numeric values in a required column: {e}") from e

    if prepared.empty:
        raise DataLoadError("Drone log has no rows")
    missing_counts = prepared.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        details = ", ".join(f"{column}: {count}" for column, count in missing_counts.items())
        raise DataLoadError(
            f"Drone log has missing values ({details}); every required column must be filled in every row"
        )
    infinite_counts = np.isinf(prepared).sum()
    infinite_counts = infinite_counts[infinite_counts > 0]
    if not infinite_counts.empty:
        details = ", ".join(f"{column}: {count}" for column, count in infinite_counts.items())
        raise DataLoadError(f"Drone log has infinite values ({details}); every required column must be finite")
    times = prepared[DRONE_LOG_SCHEMA.time_col].to_numpy()
    backwards = np.flatnonzero(np.diff(times) < 0)
    if backwards.size:
        row = int(backwards[0]) + 1
        raise DataLoadError(
            f"Drone log {DRONE_LOG_SCHEMA.time_col} decreases at row {row}: "
            f"{times[row - 1]:.0f} then {times[row]:.0f}; times must not go backwards"
        )
    return prepared
