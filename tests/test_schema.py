"""The trajectory record and the output schema must list the same columns."""

import pandas as pd
from ptw_reference import Gimbal, flight_log, piecewise_flight

import pixel_to_world_converter as ptw
from pixel_to_world_converter.projection.trajectory import TrajectoryRecord
from pixel_to_world_converter.schema import WORLD_TRAJECTORY_SCHEMA


def test_trajectory_record_keys_match_schema_output_columns() -> None:
    assert list(TrajectoryRecord.__annotations__) == WORLD_TRAJECTORY_SCHEMA.get_output_columns()


def test_tracks_without_rows_give_empty_table_with_output_columns() -> None:
    flight = piecewise_flight((0.0, 0.0, 20.0), [(6.0, (0.0, 0.0, 0.0))], Gimbal(roll=0.0, pitch=-90.0, yaw=0.0))
    tracks = pd.DataFrame({"id": [], "x": [], "y": [], "frame": [], "label": []})
    result = ptw.convert_pixel_to_world(tracks, flight_log(flight), 10.0, 1920, 1080, len(flight.times_s))
    assert result.empty
    assert list(result.columns) == WORLD_TRAJECTORY_SCHEMA.get_output_columns()
