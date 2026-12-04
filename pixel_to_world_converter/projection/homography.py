"""Bounding box projection through a ground-plane homography."""

import numpy as np
from numpy.typing import NDArray

from ..config import RAY_PARALLEL_TOLERANCE


def project_bbox(cx: float, cy: float, w: float, h: float, H: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Project a pixel-space bounding box through a ground-plane homography.

    Args:
        cx: bounding box center x in pixels
        cy: bounding box center y in pixels
        w: bounding box width in pixels
        h: bounding box height in pixels
        H: (3, 3) ground-plane homography from build_frame_homographies / compute_homographies

    Returns:
        ndarray of shape (4, 2): ENU (East, North) metres of the four corners,
        ordered top-left, top-right, bottom-right, bottom-left

    Raises:
        ValueError: If the corners' rays are parallel to or straddle the ground plane
    """
    half_w, half_h = w / 2.0, h / 2.0
    corners = np.array([
        [cx - half_w, cy - half_h],
        [cx + half_w, cy - half_h],
        [cx + half_w, cy + half_h],
        [cx - half_w, cy + half_h],
    ], dtype=float)
    corners_h = np.column_stack([corners, np.ones(4)])
    world_h = (H @ corners_h.T).T
    denominators = world_h[:, 2]
    if np.any(np.abs(denominators) < RAY_PARALLEL_TOLERANCE) or not (
        np.all(denominators > 0) or np.all(denominators < 0)
    ):
        raise ValueError(
            "Degenerate projection: bounding box corners produce rays that are parallel to "
            "or straddle the ground plane. Check camera orientation."
        )
    return world_h[:, :2] / world_h[:, 2:3]
