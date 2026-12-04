"""Exceptions raised by the pixel-to-world conversion."""


class PixelToWorldError(Exception):
    """Base exception for all pixel-to-world conversion errors."""


class ValidationError(PixelToWorldError):
    """Raised when input file validation fails (missing files, permissions, etc.)."""


class VideoError(PixelToWorldError):
    """Raised when video file cannot be opened or read."""


class DataLoadError(PixelToWorldError):
    """Raised when CSV data is missing required columns or contains invalid values."""


class ProjectionError(PixelToWorldError):
    """Raised when a pixel cannot be projected onto the ground plane (camera not above it, or ray misses it)."""


class BatchProjectionError(ProjectionError):
    """Raised by pixels_to_ground; `row` is the first failing row of the batch."""

    def __init__(self, row: int, message: str) -> None:
        super().__init__(message)
        self.row: int = row
