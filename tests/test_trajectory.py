"""Frame-gap velocity, trailing mean, batched projection and frame-order validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pixel_to_world_converter.config import MAX_VELOCITY, VELOCITY_BUFFER_SIZE
from pixel_to_world_converter.errors import DataLoadError, ProjectionError
from pixel_to_world_converter.geometry import (
    CameraPoses,
    GimbalAngles,
    camera_to_world_rotation,
    ground_homography,
    intrinsic_matrix,
    pixel_to_ground,
    pixels_to_ground,
)
from pixel_to_world_converter.preprocessing import EnuOrigin
from pixel_to_world_converter.projection.trajectory import TrajectoryProcessor, step_velocities, trailing_mean
from pixel_to_world_converter.validation import prepare_image_tracks

WIDTH, HEIGHT = 4096, 2160
K_INV = np.linalg.inv(intrinsic_matrix(WIDTH, HEIGHT))
HEIGHT_M = 100.0


def _nadir_rotation() -> np.ndarray:
    return camera_to_world_rotation(GimbalAngles(roll_deg=0.0, pitch_deg=-90.0, yaw_deg=0.0))


def _static_poses(n_frames: int, rotation: np.ndarray) -> CameraPoses:
    return CameraPoses(
        positions=np.tile([0.0, 0.0, HEIGHT_M], (n_frames, 1)),
        rotations=np.tile(rotation, (n_frames, 1, 1)),
    )


def _east_pixel(east_m: float) -> tuple[int, int]:
    """Integer pixel on the ground line North = 0 at the given East, for the static nadir camera."""
    h = ground_homography(np.array([0.0, 0.0, HEIGHT_M]), _nadir_rotation(), K_INV)
    u, v, w = np.linalg.solve(h, [east_m, 0.0, 1.0])
    return round(u / w), round(v / w)


def _processor(n_frames: int, fps: float, rotation: np.ndarray | None = None) -> TrajectoryProcessor:
    return TrajectoryProcessor(
        poses=_static_poses(n_frames, _nadir_rotation() if rotation is None else rotation),
        k_inv=K_INV,
        video_fps=fps,
        origin=EnuOrigin(0.0, 0.0, 0.0),
    )


def _east_track(frames: list[int]) -> pd.DataFrame:
    pixels = [_east_pixel(float(frame)) for frame in frames]
    return pd.DataFrame({'x': [p[0] for p in pixels], 'y': [p[1] for p in pixels], 'frame': frames})


def test_target_skipping_frames_keeps_its_speed() -> None:
    """1 m/s East at 1 fps with a 5-frame skip: about 1 m/s, not 6 m/s."""
    records = _processor(20, fps=1.0).process_target(1, _east_track([0, 1, 2, 3, 4, 10, 11, 12, 13, 14]), "fish")
    speeds = [record['avg_vel'] for record in records]
    assert max(speeds) < 1.2
    assert speeds[-1] == pytest.approx(1.0, abs=0.1)
    assert records[-1]['avg_vel_x'] > 0.9
    assert abs(records[-1]['angle']) < 5.0


def test_single_detection_has_zero_velocity() -> None:
    tracks = pd.DataFrame({'x': [2048], 'y': [1080], 'frame': [3]})
    (record,) = _processor(5, fps=10.0).process_target(1, tracks, "fish")
    assert record['avg_vel'] == 0.0


def test_last_detection_repeats_previous_mean() -> None:
    records = _processor(5, fps=1.0).process_target(1, _east_track([0, 1, 2]), "fish")
    assert records[-1]['avg_vel_x'] == records[-2]['avg_vel_x']


@pytest.mark.parametrize("window", [1, 3, VELOCITY_BUFFER_SIZE])
def test_trailing_mean_equals_naive_loop(window: int) -> None:
    values = np.random.default_rng(0).normal(size=(150, 3))
    expected = np.stack([values[max(0, j - window + 1): j + 1].mean(axis=0) for j in range(len(values))])
    np.testing.assert_allclose(trailing_mean(values, window), expected, atol=1e-12)


def test_step_velocities_divide_by_real_gap_and_clamp() -> None:
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [7.0, 0.0], [7.0, 100.0]])
    frames = np.array([0, 1, 7, 8])
    velocities = step_velocities(positions, frames, time_per_frame_s=1.0)
    assert velocities.shape == (3, 3)
    np.testing.assert_allclose(velocities[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(velocities[1], [1.0, 0.0, 0.0])  # 6 m over 6 frames
    np.testing.assert_allclose(velocities[2], [0.0, MAX_VELOCITY, 0.0])  # 100 m/s clamped, direction kept


def test_pixels_to_ground_matches_pixel_to_ground() -> None:
    rng = np.random.default_rng(1)
    us, vs = np.meshgrid(np.linspace(0, WIDTH, 9), np.linspace(0, HEIGHT, 7))
    pixels = np.column_stack([us.ravel(), vs.ravel()])
    n = len(pixels)
    rotations = np.stack([
        camera_to_world_rotation(GimbalAngles(*rng.uniform([-5, -80, 0], [5, -50, 360])))
        for _ in range(n)
    ])
    positions = rng.uniform([-50, -50, 20], [50, 50, 120], size=(n, 3))
    batched = pixels_to_ground(pixels, positions, rotations, K_INV)
    single = np.stack([pixel_to_ground(p, c, r, K_INV) for p, c, r in zip(pixels, positions, rotations, strict=True)])
    np.testing.assert_allclose(batched, single, atol=1e-9)


def test_pixels_to_ground_raises_for_pixel_above_horizon() -> None:
    rotation = camera_to_world_rotation(GimbalAngles(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0))
    pixels = np.array([[2048.0, 1500.0], [2048.0, 0.0]])  # below the horizon, then above it
    positions = np.tile([0.0, 0.0, HEIGHT_M], (2, 1))
    with pytest.raises(ProjectionError, match=r"pixel \(2048.0, 0.0\)"):
        pixels_to_ground(pixels, positions, np.tile(rotation, (2, 1, 1)), K_INV)


def test_projection_error_names_target_and_frame() -> None:
    horizon_rotation = camera_to_world_rotation(GimbalAngles(roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0))
    tracks = pd.DataFrame({'x': [2048, 2048], 'y': [1500, 0], 'frame': [1, 2]})
    with pytest.raises(ProjectionError, match=r"Target 7, frame 2: .*pixel \(2048.0, 0.0\)"):
        _processor(4, fps=10.0, rotation=horizon_rotation).process_target(7, tracks, "fish")


@pytest.mark.parametrize("frames", [[3, 3], [5, 4]])
def test_non_increasing_frames_raise(frames: list[int]) -> None:
    tracks = pd.DataFrame({
        'id': [1, 2, 2], 'x': [0.0, 0.0, 0.0], 'y': [0.0, 0.0, 0.0],
        'frame': [9, *frames], 'label': ['a', 'b', 'b'],
    })
    with pytest.raises(DataLoadError, match=rf"Target 2: .*frame {frames[0]} then {frames[1]}"):
        prepare_image_tracks(tracks, video_num_frames=20)


def test_interleaved_targets_with_increasing_frames_are_accepted() -> None:
    tracks = pd.DataFrame({
        'id': [1, 2, 1, 2], 'x': [0.0] * 4, 'y': [0.0] * 4, 'frame': [5, 1, 6, 2], 'label': ['a'] * 4,
    })
    assert len(prepare_image_tracks(tracks, video_num_frames=20)) == 4


def test_step_velocities_rejects_repeated_frame() -> None:
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    with pytest.raises(DataLoadError, match="strictly increase.*5 followed by 5"):
        step_velocities(positions, np.array([4, 5, 5]), 1 / 30)
