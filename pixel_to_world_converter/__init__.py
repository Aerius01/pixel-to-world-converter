"""Pixel to World Converter - Convert pixel tracks to ENU world coordinates using drone sensor data."""

from importlib.metadata import version

from .converter import compute_homographies, convert
from .errors import DataLoadError, PixelToWorldError, ProjectionError, ValidationError, VideoError
from .pipeline import build_frame_homographies, convert_pixel_to_world
from .projection import project_bbox

__version__ = version("pixel-to-world-converter")
__all__ = [
    'convert',
    'compute_homographies',
    'convert_pixel_to_world',
    'build_frame_homographies',
    'project_bbox',
    'PixelToWorldError',
    'ValidationError',
    'VideoError',
    'DataLoadError',
    'ProjectionError',
]
