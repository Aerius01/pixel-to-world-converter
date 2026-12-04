"""Camera model in pixel_to_world_converter.geometry against the independent reference model (D3, D6, G1, G2)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray
from ptw_reference import Gimbal, project_to_pixel, ray_to_ground, reference_intrinsics, reference_rotation

from pixel_to_world_converter import PixelToWorldError, ProjectionError, geometry
from pixel_to_world_converter.errors import BatchProjectionError

WIDTH = 1920
HEIGHT = 1080
CAMERA = np.array([12.0, -7.0, 20.0])
PITCHES = [-90.0, -80.0, -60.0, -30.0]
YAWS = [0.0, 45.0, 90.0, 180.0, -135.0]
ROLLS = [0.0, 5.0]
ANGLE_GRID = list(itertools.product(PITCHES, YAWS, ROLLS))


def _rotation(pitch: float, yaw: float, roll: float = 0.0) -> NDArray[np.float64]:
    return geometry.camera_to_world_rotation(geometry.GimbalAngles(roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw))


def _k_inv() -> NDArray[np.float64]:
    return np.linalg.inv(geometry.intrinsic_matrix(WIDTH, HEIGHT))


def _centre_ground(pitch: float, yaw: float, height: float = 20.0) -> NDArray[np.float64]:
    camera = np.array([0.0, 0.0, height])
    return geometry.pixel_to_ground(np.array([WIDTH / 2.0, HEIGHT / 2.0]), camera, _rotation(pitch, yaw), _k_inv())


def test_intrinsic_matrix_follows_g1() -> None:
    expected = reference_intrinsics(WIDTH, HEIGHT)
    np.testing.assert_allclose(geometry.intrinsic_matrix(WIDTH, HEIGHT), expected, rtol=1e-12)


@pytest.mark.parametrize(("pitch", "yaw", "roll"), ANGLE_GRID)
def test_rotation_is_proper_orthonormal(pitch: float, yaw: float, roll: float) -> None:
    rotation = _rotation(pitch, yaw, roll)
    assert rotation.shape == (3, 3)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(("pitch", "yaw", "roll"), ANGLE_GRID)
def test_rotation_matches_reference_model(pitch: float, yaw: float, roll: float) -> None:
    expected = reference_rotation(Gimbal(roll=roll, pitch=pitch, yaw=yaw))
    np.testing.assert_allclose(_rotation(pitch, yaw, roll), expected, atol=1e-12)


@pytest.mark.parametrize(("pitch", "yaw", "roll"), ANGLE_GRID)
def test_round_trip_ground_point_through_reference_pixel(pitch: float, yaw: float, roll: float) -> None:
    gimbal = Gimbal(roll=roll, pitch=pitch, yaw=yaw)
    ref_rotation = reference_rotation(gimbal)
    k = reference_intrinsics(WIDTH, HEIGHT)
    centre_hit = ray_to_ground(np.array([WIDTH / 2.0, HEIGHT / 2.0]), CAMERA, ref_rotation, k)
    offsets = [np.array([de, dn, 0.0]) for de in (-3.0, 0.0, 4.0) for dn in (-2.5, 0.0, 3.5)]
    checked = 0
    for offset in offsets:
        ground = centre_hit + offset
        pixel = project_to_pixel(ground, CAMERA, ref_rotation, k)
        if not (0.0 <= pixel[0] <= WIDTH and 0.0 <= pixel[1] <= HEIGHT):
            continue
        result = geometry.pixel_to_ground(pixel, CAMERA, _rotation(pitch, yaw, roll), _k_inv())
        np.testing.assert_allclose(result, ground, atol=1e-6)
        checked += 1
    assert checked >= 5


@pytest.mark.parametrize("ground_z", [0.0, 1.5])
@pytest.mark.parametrize(("pitch", "yaw", "roll"), [(-90.0, 0.0, 0.0), (-60.0, 45.0, 5.0), (-30.0, -135.0, 0.0)])
def test_homography_agrees_with_pixel_to_ground(pitch: float, yaw: float, roll: float, ground_z: float) -> None:
    rotation = _rotation(pitch, yaw, roll)
    homography = geometry.ground_homography(CAMERA, rotation, _k_inv(), ground_z)
    assert homography.shape == (3, 3)
    for u, v in itertools.product(np.linspace(0, WIDTH, 7), np.linspace(0, HEIGHT, 5)):
        ground = geometry.pixel_to_ground(np.array([u, v]), CAMERA, rotation, _k_inv(), ground_z)
        mapped = homography @ np.array([u, v, 1.0])
        np.testing.assert_allclose(mapped[:2] / mapped[2], ground[:2], atol=1e-6)
        assert ground[2] == pytest.approx(ground_z, abs=1e-9)


def test_nadir_yaw_zero_image_top_is_north_and_right_is_east() -> None:
    camera = np.array([0.0, 0.0, 20.0])
    rotation = _rotation(-90.0, 0.0)
    centre = np.array([WIDTH / 2.0, HEIGHT / 2.0])
    top = geometry.pixel_to_ground(centre - np.array([0.0, 200.0]), camera, rotation, _k_inv())
    right = geometry.pixel_to_ground(centre + np.array([200.0, 0.0]), camera, rotation, _k_inv())
    assert top[1] > 1.0 and abs(top[0]) < 1e-9
    assert right[0] > 1.0 and abs(right[1]) < 1e-9


def test_tilted_yaw_zero_centre_lands_ahead_to_the_north() -> None:
    expected_north = 20.0 / np.tan(np.radians(76.0))
    np.testing.assert_allclose(_centre_ground(-76.0, 0.0)[:2], [0.0, expected_north], atol=1e-6)
    assert expected_north == pytest.approx(4.99, abs=0.01)


def test_tilted_yaw_ninety_centre_lands_ahead_to_the_east() -> None:
    expected_east = 20.0 / np.tan(np.radians(76.0))
    np.testing.assert_allclose(_centre_ground(-76.0, 90.0)[:2], [expected_east, 0.0], atol=1e-6)


def test_projection_error_is_a_pixel_to_world_error() -> None:
    assert issubclass(ProjectionError, PixelToWorldError)


@pytest.mark.parametrize(
    ("pitch", "pixel"),
    [(-10.0, (WIDTH / 2.0, 0.0)), (0.0, (WIDTH / 2.0, HEIGHT / 4.0)), (0.0, (WIDTH / 2.0, HEIGHT / 2.0))],
    ids=["above-horizon-tilted", "above-horizon-level", "parallel-to-sea"],
)
def test_ray_not_hitting_the_sea_raises(pitch: float, pixel: tuple[float, float]) -> None:
    with pytest.raises(ProjectionError):
        geometry.pixel_to_ground(np.array(pixel), CAMERA, _rotation(pitch, 0.0), _k_inv())


@pytest.mark.parametrize(("camera_z", "ground_z"), [(0.0, 0.0), (-2.0, 0.0), (20.0, 25.0)])
def test_camera_not_above_ground_raises_in_both_functions(camera_z: float, ground_z: float) -> None:
    camera = np.array([0.0, 0.0, camera_z])
    rotation = _rotation(-90.0, 0.0)
    centre = np.array([WIDTH / 2.0, HEIGHT / 2.0])
    with pytest.raises(ProjectionError, match=r"height -?\d+(\.\d+)? m"):
        geometry.pixel_to_ground(centre, camera, rotation, _k_inv(), ground_z)
    with pytest.raises(ProjectionError, match=r"height -?\d+(\.\d+)? m"):
        geometry.ground_homography(camera, rotation, _k_inv(), ground_z)


@pytest.mark.parametrize(("pitch", "yaw", "roll"), ANGLE_GRID)
def test_batch_projection_equals_scalar_exactly(pitch: float, yaw: float, roll: float) -> None:
    rotation = _rotation(pitch, yaw, roll)
    k_inv = _k_inv()
    pixels = np.array([[u, v] for u in range(0, WIDTH + 1, 120) for v in range(0, HEIGHT + 1, 90)], dtype=np.float64)
    below_horizon = np.array([(rotation @ k_inv @ np.array([u, v, 1.0]))[2] < -geometry.RAY_PARALLEL_TOLERANCE
                              for u, v in pixels])
    pixels = pixels[below_horizon]
    assert len(pixels) > 0
    cameras = np.tile(CAMERA, (len(pixels), 1))
    batch = geometry.pixels_to_ground(pixels, cameras, np.tile(rotation, (len(pixels), 1, 1)), k_inv)
    scalar = np.stack([geometry.pixel_to_ground(p, CAMERA, rotation, k_inv) for p in pixels])
    assert (batch == scalar).all()


def test_batch_projection_equals_scalar_exactly_with_a_pose_per_row() -> None:
    rng = np.random.default_rng(1)
    us, vs = np.meshgrid(np.linspace(0, WIDTH, 9), np.linspace(0, HEIGHT, 7))
    pixels = np.column_stack([us.ravel(), vs.ravel()])
    rotations = np.stack([
        geometry.camera_to_world_rotation(
            geometry.GimbalAngles(*rng.uniform([-5, -80, 0], [5, -50, 360]))
        )
        for _ in range(len(pixels))
    ])
    positions = rng.uniform([-50, -50, 20], [50, 50, 120], size=(len(pixels), 3))
    k_inv = _k_inv()
    batch = geometry.pixels_to_ground(pixels, positions, rotations, k_inv)
    scalar = np.stack(
        [geometry.pixel_to_ground(p, c, r, k_inv) for p, c, r in zip(pixels, positions, rotations, strict=True)]
    )
    assert (batch == scalar).all()


def test_batch_projection_equals_scalar_exactly_for_fortran_ordered_pixels() -> None:
    rng = np.random.default_rng(1)
    us, vs = np.meshgrid(np.linspace(0, WIDTH, 9), np.linspace(0, HEIGHT, 7))
    pixels = np.column_stack([us.ravel(), vs.ravel()])
    rotations = np.stack([
        geometry.camera_to_world_rotation(
            geometry.GimbalAngles(*rng.uniform([-5, -80, 0], [5, -50, 360]))
        )
        for _ in range(len(pixels))
    ])
    positions = rng.uniform([-50, -50, 20], [50, 50, 120], size=(len(pixels), 3))
    k_inv = _k_inv()
    batch = geometry.pixels_to_ground(np.asfortranarray(pixels), positions, rotations, k_inv)
    scalar = np.stack(
        [geometry.pixel_to_ground(p, c, r, k_inv) for p, c, r in zip(pixels, positions, rotations, strict=True)]
    )
    assert (batch == scalar).all()


def test_batch_projection_error_carries_first_failing_row_and_scalar_message() -> None:
    rotation = _rotation(0.0, 0.0)
    k_inv = _k_inv()
    pixels = np.array([[2048.0, 1500.0], [2048.0, 0.0], [2048.0, 0.0]])  # below the horizon, then above it twice
    cameras = np.tile([0.0, 0.0, 20.0], (3, 1))
    rotations = np.tile(rotation, (3, 1, 1))
    with pytest.raises(ProjectionError) as caught:
        geometry.pixel_to_ground(pixels[1], cameras[1], rotation, k_inv)
    with pytest.raises(BatchProjectionError) as batch_caught:
        geometry.pixels_to_ground(pixels, cameras, rotations, k_inv)
    assert batch_caught.value.row == 1
    assert str(batch_caught.value) == str(caught.value)
