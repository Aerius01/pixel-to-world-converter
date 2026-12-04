"""The trajectory record and the output schema must list the same columns."""

from pixel_to_world_converter.projection.trajectory import TrajectoryRecord
from pixel_to_world_converter.schema import WORLD_TRAJECTORY_SCHEMA


def test_trajectory_record_keys_match_schema_output_columns() -> None:
    assert list(TrajectoryRecord.__annotations__) == WORLD_TRAJECTORY_SCHEMA.get_output_columns()
