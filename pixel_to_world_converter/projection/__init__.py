"""Projection modules: per-target ENU trajectories and bounding box projection."""

from .homography import project_bbox
from .trajectory import TrajectoryProcessor, extract_species_label, prepare_pixel_tracks

__all__ = [
    'TrajectoryProcessor',
    'prepare_pixel_tracks',
    'extract_species_label',
    'project_bbox',
]
