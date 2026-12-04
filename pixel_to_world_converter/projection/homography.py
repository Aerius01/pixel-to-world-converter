"""Bounding box projection through a ground-plane homography."""

import numpy as np
from numpy.typing import NDArray

from ..config import RAY_PARALLEL_TOLERANCE
from ..errors import ProjectionError


def project_bbox(cx: float, cy: float, w: float, h: float, H: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Project a pixel-space bounding box through a ground-plane homography.

    Args:
        cx: bounding box center x in pixels
        cy: bounding box center y in pixels
        w: bounding box width in pixels
        h: bounding box height in pixels
        H: (3, 3) ground-plane homography from build_frame_homographies / compute_homographies.
            Valid ground pixels have w < 0 in these homographies, so H must not be rescaled by a
            negative factor (e.g. H / H[2, 2], which flips the sign); a positively scaled H is fine.

    Returns:
        ndarray of shape (4, 2): ENU (East, North) metres of the four corners,
        ordered top-left, top-right, bottom-right, bottom-left

    Raises:
        ProjectionError: If any corner does not look down onto the ground in front of the camera
            (box above or straddling the horizon). Valid corners have w < 0 with homographies from
            build_frame_homographies / compute_homographies.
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
    if not np.all(denominators < -RAY_PARALLEL_TOLERANCE):
        raise ProjectionError(
            f"Bounding box (cx={cx}, cy={cy}, w={w}, h={h}) does not lie entirely on the ground in front of "
            f"the camera: corner homogeneous w values are {denominators.tolist()}, all must be below "
            f"-{RAY_PARALLEL_TOLERANCE}."
        )
    return world_h[:, :2] / world_h[:, 2:3]
