"""Projection modules: per-target ENU trajectories and bounding box projection."""

from .homography import project_bbox
from .trajectory import (
    TrajectoryProcessor,
    TrajectoryRecord,
    compute_world_velocity,
    extract_species_label,
    prepare_pixel_tracks,
)

__all__ = [
    'compute_world_velocity',
    'TrajectoryProcessor',
    'TrajectoryRecord',
    'prepare_pixel_tracks',
    'extract_species_label',
    'project_bbox',
]
