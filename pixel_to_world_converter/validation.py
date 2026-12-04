"""
Validation of the input tables shared by every pipeline entry point.

The pipeline functions accept DataFrames directly, so the checks live here rather
than in the file-based wrappers: whichever entry point is used, the same checks run.
"""

import numpy as np
import pandas as pd

from .errors import DataLoadError
from .schema import DRONE_LOG_SCHEMA, IMAGE_TRACKS_SCHEMA


def _require_columns(df, schema, description):
    missing_columns = schema.validate(df)
    if missing_columns:
        error_msg = f"{description} is missing required columns: {', '.join(missing_columns)}\n"
        error_msg += f"Required columns: {', '.join(schema.get_required_columns())}"
        raise DataLoadError(error_msg)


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
            values, a frame is not a whole number, or a track frame is outside
            0..video_num_frames - 1
    """
    _require_columns(image_tracks_df, IMAGE_TRACKS_SCHEMA, "Image tracks")
    tracks = image_tracks_df[IMAGE_TRACKS_SCHEMA.get_required_columns()].reset_index(drop=True)
    for column in ('id', 'x', 'y', 'frame'):
        missing = tracks[column].isna().to_numpy()
        if missing.any():
            raise DataLoadError(
                f"Image tracks have {int(missing.sum())} missing values in column '{column}' "
                f"(first at row {int(np.flatnonzero(missing)[0])}); id, x, y and frame must be filled in every row"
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
    return tracks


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
            rows or missing values, or the time column decreases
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
    times = prepared[DRONE_LOG_SCHEMA.time_col].to_numpy()
    backwards = np.flatnonzero(np.diff(times) < 0)
    if backwards.size:
        row = int(backwards[0]) + 1
        raise DataLoadError(
            f"Drone log {DRONE_LOG_SCHEMA.time_col} decreases at row {row}: "
            f"{times[row - 1]:g} then {times[row]:g}; times must not go backwards"
        )
    return prepared
