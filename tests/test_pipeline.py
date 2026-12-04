"""Public pipeline API on synthetic flights: ENU output (D1, D4), velocity mapping (D2), gimbal model (D3), D6/G6.

Uses only names exported by the package (G5), so it also runs on the pre-2.0 code.
Synthetic logs: 10 Hz, video at 10 fps, 1920x1080, so every frame has its own log row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import ArrayLike, NDArray
from ptw_reference import (
    Flight,
    Gimbal,
    flight_log,
    piecewise_flight,
    project_to_pixel,
    ray_to_ground,
    reference_intrinsics,
    reference_rotation,
)

import pixel_to_world_converter as ptw

FPS = 10.0
WIDTH = 1920
HEIGHT = 1080
CENTRE = (WIDTH / 2.0, HEIGHT / 2.0)
K = reference_intrinsics(WIDTH, HEIGHT)
NADIR = Gimbal(roll=0.0, pitch=-90.0, yaw=0.0)
HOVER_ALTITUDE = 20.0
LAG_TOLERANCE_M = 0.3


def _hover(gimbal: Gimbal, seconds: float = 6.0) -> Flight:
    return piecewise_flight((0.0, 0.0, HOVER_ALTITUDE), [(seconds, (0.0, 0.0, 0.0))], gimbal)


def _north_then_east(gimbal: Gimbal) -> Flight:
    return piecewise_flight((0.0, 0.0, HOVER_ALTITUDE), [(5.0, (0.0, 4.0, 0.0)), (5.0, (4.0, 0.0, 0.0))], gimbal)


def _straight(velocity: tuple[float, float, float]) -> Flight:
    return piecewise_flight((0.0, 0.0, HOVER_ALTITUDE), [(8.0, velocity)], NADIR)


STRAIGHT_LEGS = pytest.mark.parametrize(
    "velocity", [(0.0, 4.0, 0.0), (4.0, 0.0, 0.0)], ids=["north-4mps", "east-4mps"]
)


def _climb() -> Flight:
    return piecewise_flight((0.0, 0.0, HOVER_ALTITUDE), [(10.0, (0.0, 0.0, 1.0))], NADIR)


def _tracks(pixels_by_id: dict[int, NDArray[np.float64]], frames_by_id: dict[int, NDArray[np.int64]]) -> pd.DataFrame:
    """Track table (id, x, y, frame, label) from per-target pixel arrays."""
    parts = [
        pd.DataFrame(
            {"id": target_id, "x": pixels[:, 0], "y": pixels[:, 1], "frame": frames_by_id[target_id], "label": "fish"}
        )
        for target_id, pixels in pixels_by_id.items()
    ]
    return pd.concat(parts, ignore_index=True)


def _fixed_pixel_tracks(pixels: list[tuple[float, float]], n_frames: int) -> pd.DataFrame:
    frames = np.arange(n_frames)
    return _tracks(
        {i: np.tile(np.asarray(p, dtype=float), (n_frames, 1)) for i, p in enumerate(pixels)},
        {i: frames for i in range(len(pixels))},
    )


def _convert(tracks: pd.DataFrame, flight: Flight) -> pd.DataFrame:
    return ptw.convert_pixel_to_world(tracks, flight_log(flight), FPS, WIDTH, HEIGHT, len(flight.times_s))


def _homographies(flight: Flight) -> NDArray[np.float64]:
    return ptw.build_frame_homographies(flight_log(flight), FPS, WIDTH, HEIGHT, len(flight.times_s))


def _apply(homography: NDArray[np.float64], pixel: tuple[float, float]) -> NDArray[np.float64]:
    mapped = homography @ np.array([pixel[0], pixel[1], 1.0])
    return mapped[:2] / mapped[2]


def _expected_ground(flight: Flight, frame: int, pixel: tuple[float, float]) -> NDArray[np.float64]:
    return ray_to_ground(np.asarray(pixel), flight.positions_enu[frame], reference_rotation(flight.gimbal), K)[:2]


def _positions(result: pd.DataFrame) -> NDArray[np.float64]:
    return result[["avg_pos_x", "avg_pos_y"]].to_numpy(dtype=float)


def _assert_all_at(positions: NDArray[np.float64], expected: ArrayLike, atol: float) -> None:
    """Every row of positions equals the expected (E, N) point."""
    target = np.broadcast_to(np.asarray(expected, dtype=float), positions.shape)
    np.testing.assert_allclose(positions, target, atol=atol)


def _angle_difference(a: NDArray[np.float64], b: float) -> NDArray[np.float64]:
    return (a - b + 180.0) % 360.0 - 180.0


# ---- Hover, straight down: correct before and after 2.0 -------------------------------------------------------


@pytest.mark.parametrize("yaw", [0.0, 30.0])
def test_hover_nadir_centre_pixel_at_drone(yaw: float) -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=-90.0, yaw=yaw))
    result = _convert(_fixed_pixel_tracks([CENTRE], len(flight.times_s)), flight)
    assert len(result) == len(flight.times_s)
    np.testing.assert_allclose(_positions(result), 0.0, atol=0.05)


def test_hover_nadir_homography_maps_centre_to_drone() -> None:
    flight = _hover(NADIR)
    homographies = _homographies(flight)
    assert homographies.shape == (len(flight.times_s), 3, 3)
    for homography in homographies:
        np.testing.assert_allclose(_apply(homography, CENTRE), 0.0, atol=0.05)


def test_hover_nadir_ground_distance_scales_with_altitude() -> None:
    flight = _hover(NADIR)
    offset_px = 320.0
    result = _convert(_fixed_pixel_tracks([CENTRE, (CENTRE[0] + offset_px, CENTRE[1])], len(flight.times_s)), flight)
    centre = _positions(result[result["target_id"] == 0])
    offset = _positions(result[result["target_id"] == 1])
    distance = np.linalg.norm(offset - centre, axis=1)
    np.testing.assert_allclose(distance, HOVER_ALTITUDE * offset_px / K[0, 0], atol=0.02)


# ---- Axis order: x = East, y = North (D1, D4) ------------------------------------------------------------------


@pytest.mark.parametrize("yaw", [0.0, 90.0])
def test_hover_nadir_positions_are_east_north(yaw: float) -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=-90.0, yaw=yaw))
    pixels = [(CENTRE[0] + 320.0, CENTRE[1]), (CENTRE[0], CENTRE[1] - 256.0)]
    result = _convert(_fixed_pixel_tracks(pixels, len(flight.times_s)), flight)
    for target_id, pixel in enumerate(pixels):
        expected = _expected_ground(flight, 0, pixel)
        _assert_all_at(_positions(result[result["target_id"] == target_id]), expected, atol=0.05)


def test_nadir_yaw_zero_image_right_is_east_in_homography() -> None:
    flight = _hover(NADIR)
    homography = _homographies(flight)[0]
    np.testing.assert_allclose(_apply(homography, (CENTRE[0] + 320.0, CENTRE[1])), [5.0, 0.0], atol=0.05)
    np.testing.assert_allclose(_apply(homography, (CENTRE[0], CENTRE[1] - 320.0)), [0.0, 5.0], atol=0.05)


@STRAIGHT_LEGS
def test_moving_flight_positions_follow_drone_in_enu(velocity: tuple[float, float, float]) -> None:
    flight = _straight(velocity)
    result = _convert(_fixed_pixel_tracks([CENTRE], len(flight.times_s)), flight)
    errors = np.linalg.norm(_positions(result) - flight.positions_enu[result["frame"].to_numpy(dtype=int), :2], axis=1)
    assert errors.max() < LAG_TOLERANCE_M


# ---- Heading angle, maths style (D4) ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("direction", "expected_angle"),
    [((0.0, 1.0), 90.0), ((1.0, 0.0), 0.0), ((-1.0, 1.0), 135.0), ((0.0, -1.0), -90.0)],
    ids=["north", "east", "north-west", "south"],
)
@pytest.mark.parametrize("yaw", [0.0, 45.0])
def test_target_heading_is_maths_style(direction: tuple[float, float], expected_angle: float, yaw: float) -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=-90.0, yaw=yaw))
    speed = 2.5
    unit = np.asarray(direction) / np.linalg.norm(direction)
    frames = np.arange(len(flight.times_s))
    start = -unit * speed * flight.times_s[-1] / 2.0
    ground = start + np.outer(flight.times_s, unit * speed)
    rotation = reference_rotation(flight.gimbal)
    camera = flight.positions_enu[0]
    pixels = np.array([project_to_pixel(np.array([e, n, 0.0]), camera, rotation, K) for e, n in ground])
    result = _convert(_tracks({7: pixels}, {7: frames}), flight)
    assert np.abs(_angle_difference(result["angle"].to_numpy(dtype=float), expected_angle)).max() < 5.0
    velocity = result[["avg_vel_x", "avg_vel_y"]].to_numpy(dtype=float)[5:]
    np.testing.assert_allclose(velocity, np.tile(unit * speed, (len(velocity), 1)), atol=0.25)


# ---- Velocity mapping (D2): no lag while the drone flies straight (the RTS smoother rounds corners) --------


def _order_agnostic_error(result: pd.DataFrame, flight: Flight) -> NDArray[np.float64]:
    """Distance to the drone, taking the better of (x, y) and (y, x) so only the lag is measured."""
    truth = flight.positions_enu[result["frame"].to_numpy(dtype=int), :2]
    positions = _positions(result)
    as_is = np.linalg.norm(positions - truth, axis=1)
    swapped = np.linalg.norm(positions[:, ::-1] - truth, axis=1)
    return np.minimum(as_is, swapped)


@STRAIGHT_LEGS
def test_straight_flight_has_no_velocity_lag(velocity: tuple[float, float, float]) -> None:
    flight = _straight(velocity)
    result = _convert(_fixed_pixel_tracks([CENTRE], len(flight.times_s)), flight)
    assert _order_agnostic_error(result, flight).max() < LAG_TOLERANCE_M


def test_climb_has_no_altitude_lag() -> None:
    flight = _climb()
    offset_px = 320.0
    result = _convert(_fixed_pixel_tracks([CENTRE, (CENTRE[0] + offset_px, CENTRE[1])], len(flight.times_s)), flight)
    centre = _positions(result[result["target_id"] == 0])
    offset = _positions(result[result["target_id"] == 1])
    implied_altitude = np.linalg.norm(offset - centre, axis=1) * K[0, 0] / offset_px
    np.testing.assert_allclose(implied_altitude, flight.positions_enu[:, 2], atol=LAG_TOLERANCE_M)


def test_ground_fixed_target_stays_put_under_moving_drone() -> None:
    flight = _straight((0.0, 4.0, 0.0))
    target = np.array([2.0, 10.0, 0.0])
    rotation = reference_rotation(NADIR)
    frames = np.arange(len(flight.times_s))
    pixels = np.array([project_to_pixel(target, flight.positions_enu[f], rotation, K) for f in frames])
    visible = (pixels[:, 0] >= 0) & (pixels[:, 0] < WIDTH) & (pixels[:, 1] >= 0) & (pixels[:, 1] < HEIGHT)
    assert visible.sum() > 20
    result = _convert(_tracks({3: pixels[visible]}, {3: frames[visible]}), flight)
    errors = np.linalg.norm(_positions(result) - target[:2], axis=1)
    assert errors.max() < LAG_TOLERANCE_M
    assert np.abs(result["avg_vel"].to_numpy(dtype=float)).max() < 0.5


# ---- Tilted gimbal (D3) ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("pitch", "yaw"), [(-76.0, 0.0), (-76.0, 90.0), (-76.0, 45.0), (-60.0, 45.0), (-60.0, -135.0)])
def test_tilted_centre_lands_ahead_of_drone(pitch: float, yaw: float) -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=pitch, yaw=yaw))
    result = _convert(_fixed_pixel_tracks([CENTRE], len(flight.times_s)), flight)
    ahead = HOVER_ALTITUDE / np.tan(np.radians(-pitch))
    heading = np.radians(yaw)
    expected = [ahead * np.sin(heading), ahead * np.cos(heading)]
    _assert_all_at(_positions(result), expected, atol=0.1)


@pytest.mark.parametrize("yaw", [0.0, 45.0, 90.0])
def test_tilted_homography_matches_reference(yaw: float) -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=-76.0, yaw=yaw))
    homography = _homographies(flight)[0]
    for pixel in [CENTRE, (100.0, 200.0), (1800.0, 1000.0)]:
        np.testing.assert_allclose(_apply(homography, pixel), _expected_ground(flight, 0, pixel), atol=0.1)


def test_gimbal_roll_spins_nadir_image_about_its_centre() -> None:
    flight = _hover(Gimbal(roll=5.0, pitch=-90.0, yaw=0.0))
    pixel = (CENTRE[0] + 320.0, CENTRE[1])
    result = _convert(_fixed_pixel_tracks([CENTRE, pixel], len(flight.times_s)), flight)
    np.testing.assert_allclose(_positions(result[result["target_id"] == 0]), 0.0, atol=0.05)
    expected = _expected_ground(flight, 0, pixel)
    _assert_all_at(_positions(result[result["target_id"] == 1]), expected, atol=0.05)


# ---- Homographies and trajectories agree -----------------------------------------------------------------------


def test_homographies_agree_with_trajectory_positions() -> None:
    flight = _north_then_east(Gimbal(roll=0.0, pitch=-60.0, yaw=45.0))
    pixels = [CENTRE, (100.0, 900.0), (1700.0, 300.0)]
    result = _convert(_fixed_pixel_tracks(pixels, len(flight.times_s)), flight)
    homographies = _homographies(flight)
    for row in result.itertuples():
        mapped = _apply(homographies[int(row.frame)], (float(row.avg_pixel_pos_x), float(row.avg_pixel_pos_y)))
        np.testing.assert_allclose(mapped, [row.avg_pos_x, row.avg_pos_y], atol=1e-6)


def _corners(cx: float, cy: float, w: float, h: float) -> list[tuple[float, float]]:
    """Box corners in project_bbox order: top-left, top-right, bottom-right, bottom-left."""
    return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]


def test_project_bbox_maps_corners_through_homography() -> None:
    homography = _homographies(_hover(Gimbal(roll=0.0, pitch=-60.0, yaw=30.0)))[0]
    cx, cy, w, h = 900.0, 600.0, 80.0, 40.0
    corners = ptw.project_bbox(cx, cy, w, h, homography)
    expected = [_apply(homography, corner) for corner in _corners(cx, cy, w, h)]
    assert corners.shape == (4, 2)
    np.testing.assert_allclose(corners, expected, atol=1e-9)


def _corner_ws(homography: NDArray[np.float64], cx: float, cy: float, w: float, h: float) -> NDArray[np.float64]:
    return np.array([(homography @ np.array([u, v, 1.0]))[2] for u, v in _corners(cx, cy, w, h)])


def test_project_bbox_rejects_box_above_horizon() -> None:
    homography = _homographies(_hover(Gimbal(roll=0.0, pitch=-10.0, yaw=0.0)))[0]
    box = (CENTRE[0], 100.0, 100.0, 100.0)
    assert np.all(_corner_ws(homography, *box) > 0.0)
    with pytest.raises(ptw.ProjectionError):
        ptw.project_bbox(*box, homography)


def test_project_bbox_rejects_box_straddling_horizon() -> None:
    homography = _homographies(_hover(Gimbal(roll=0.0, pitch=-10.0, yaw=0.0)))[0]
    box = (CENTRE[0], 314.0, 100.0, 100.0)
    ws = _corner_ws(homography, *box)
    assert np.any(ws > 0.0) and np.any(ws < 0.0)
    with pytest.raises(ptw.ProjectionError):
        ptw.project_bbox(*box, homography)


def test_project_bbox_accepts_box_below_horizon() -> None:
    homography = _homographies(_hover(Gimbal(roll=0.0, pitch=-10.0, yaw=0.0)))[0]
    box = (CENTRE[0], 800.0, 100.0, 100.0)
    assert np.all(_corner_ws(homography, *box) < 0.0)
    assert ptw.project_bbox(*box, homography).shape == (4, 2)


# ---- Rays that miss the sea abort the conversion (D6, G6) ------------------------------------------------------


def test_pixel_above_horizon_aborts_conversion() -> None:
    flight = _hover(Gimbal(roll=0.0, pitch=-10.0, yaw=0.0), seconds=1.0)
    tracks = _fixed_pixel_tracks([(CENTRE[0], 0.0)], len(flight.times_s))
    with pytest.raises(ptw.ProjectionError, match=r"frame \d+"):
        _convert(tracks, flight)


@pytest.mark.parametrize("beyond_end", [False, True], ids=["negative-frame", "frame-equals-n-frames"])
def test_track_frame_outside_video_raises_data_load_error(beyond_end: bool) -> None:
    flight = _hover(NADIR, seconds=1.0)
    frame = len(flight.times_s) if beyond_end else -1
    tracks = _tracks({0: np.array([CENTRE])}, {0: np.array([frame])})
    with pytest.raises(ptw.DataLoadError, match=rf"frame {frame}\b"):
        _convert(tracks, flight)


# ---- Video rate different from the log rate ---------------------------------------------------------------------


def test_video_faster_than_log_aligns_frames_by_time() -> None:
    # The flight changes speed (north, then hover) on purpose: at constant velocity the Kalman filter
    # extrapolates correctly even when frame-to-sensor alignment is broken, hiding the bug.
    video_fps = 30.0
    flight = piecewise_flight(
        (0.0, 0.0, HOVER_ALTITUDE), [(4.0, (0.0, 4.0, 0.0)), (4.0, (0.0, 0.0, 0.0))], NADIR, rate_hz=10.0
    )
    n_frames = 3 * len(flight.times_s) - 2
    tracks = _fixed_pixel_tracks([CENTRE], n_frames)
    result = ptw.convert_pixel_to_world(tracks, flight_log(flight), video_fps, WIDTH, HEIGHT, n_frames)
    frame_times = result["frame"].to_numpy(dtype=float) / video_fps
    truth = np.column_stack(
        [np.interp(frame_times, flight.times_s, flight.positions_enu[:, axis]) for axis in range(2)]
    )
    errors = np.linalg.norm(_positions(result) - truth, axis=1)
    assert len(result) == n_frames
    assert errors.max() < LAG_TOLERANCE_M


# ---- Input validation: missing or inconsistent values are rejected, never propagated -----------------------------

LOG_COLUMNS_NEEDING_VALUES = [
    "latitude",
    "longitude",
    "altitude(m)",
    "time(millisecond)",
    "gimbalPitchRaw",
    "gimbalRollRaw",
    "gimbalYawRaw",
]


def _log_with_nan(column: str) -> pd.DataFrame:
    log = flight_log(_hover(NADIR))
    log.loc[10, column] = np.nan
    return log


@pytest.mark.parametrize("column", LOG_COLUMNS_NEEDING_VALUES)
def test_drone_log_with_missing_value_raises_data_load_error(column: str) -> None:
    flight = _hover(NADIR)
    tracks = _fixed_pixel_tracks([CENTRE], len(flight.times_s))
    with pytest.raises(ptw.DataLoadError, match=column.replace("(", r"\(").replace(")", r"\)")):
        ptw.convert_pixel_to_world(tracks, _log_with_nan(column), FPS, WIDTH, HEIGHT, len(flight.times_s))


def test_homographies_with_missing_log_value_raise_data_load_error() -> None:
    flight = _hover(NADIR)
    with pytest.raises(ptw.DataLoadError, match="latitude"):
        ptw.build_frame_homographies(_log_with_nan("latitude"), FPS, WIDTH, HEIGHT, len(flight.times_s))


def test_drone_log_without_rows_raises_data_load_error() -> None:
    flight = _hover(NADIR)
    with pytest.raises(ptw.DataLoadError, match="no rows"):
        ptw.build_frame_homographies(flight_log(flight).iloc[0:0], FPS, WIDTH, HEIGHT, len(flight.times_s))


def test_log_time_going_backwards_raises_data_load_error() -> None:
    flight = _hover(NADIR)
    log = flight_log(flight)
    column = log.columns.get_loc("time(millisecond)")
    log.iloc[[20, 21], column] = log.iloc[[21, 20], column].to_numpy()
    with pytest.raises(ptw.DataLoadError, match="row 21"):
        ptw.build_frame_homographies(log, FPS, WIDTH, HEIGHT, len(flight.times_s))


def test_log_with_repeated_timestamp_is_accepted() -> None:
    flight = _hover(NADIR)
    log = flight_log(flight)
    log.loc[21, "time(millisecond)"] = log.loc[20, "time(millisecond)"]
    homographies = ptw.build_frame_homographies(log, FPS, WIDTH, HEIGHT, len(flight.times_s))
    assert np.isfinite(homographies).all()


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [("id", np.nan, "column 'id'"), ("x", np.nan, "column 'x'"), ("frame", 5.5, "not a whole number")],
    ids=["nan-id", "nan-x", "fractional-frame"],
)
def test_bad_track_value_raises_data_load_error(column: str, value: float, expected: str) -> None:
    flight = _hover(NADIR)
    tracks = _fixed_pixel_tracks([CENTRE], len(flight.times_s))
    tracks[column] = tracks[column].astype(float)
    tracks.loc[3, column] = value
    with pytest.raises(ptw.DataLoadError, match=expected):
        _convert(tracks, flight)


@pytest.mark.parametrize(
    ("fps", "n_frames"), [(0.0, 10), (FPS, 0)], ids=["zero-fps", "zero-frames"]
)
def test_invalid_video_metadata_raises_data_load_error(fps: float, n_frames: int) -> None:
    flight = _hover(NADIR)
    with pytest.raises(ptw.DataLoadError, match="video"):
        ptw.build_frame_homographies(flight_log(flight), fps, WIDTH, HEIGHT, n_frames)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"video_width": 0}, "video_width"),
        ({"video_height": 0}, "video_height"),
        ({"video_width": -WIDTH}, "video_width"),
        ({"video_fps": float("inf")}, "video_fps"),
        ({"video_num_frames": 0}, "video_num_frames"),
    ],
    ids=["zero-width", "zero-height", "negative-width", "infinite-fps", "zero-frames"],
)
def test_invalid_video_metadata_is_rejected_by_both_entry_points(overrides: dict[str, float], message: str) -> None:
    flight = _hover(NADIR)
    metadata = {
        "video_fps": FPS,
        "video_width": WIDTH,
        "video_height": HEIGHT,
        "video_num_frames": len(flight.times_s),
    } | overrides
    tracks = _fixed_pixel_tracks([CENTRE], len(flight.times_s))
    with pytest.raises(ptw.DataLoadError, match=f"Invalid video metadata.*{message}"):
        ptw.convert_pixel_to_world(tracks, flight_log(flight), **metadata)
    with pytest.raises(ptw.DataLoadError, match=f"Invalid video metadata.*{message}"):
        ptw.build_frame_homographies(flight_log(flight), **metadata)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"video_num_frames": 20.0}, "video_num_frames must be an integer"),
        ({"video_fps": None}, "video_fps must be a real number"),
        ({"video_width": 1920.5}, "video_width must be an integer"),
    ],
    ids=["float-frames", "none-fps", "fractional-width"],
)
def test_wrongly_typed_video_metadata_raises_data_load_error(overrides: dict[str, object], message: str) -> None:
    flight = _hover(NADIR)
    metadata = {"video_fps": FPS, "video_width": WIDTH, "video_height": HEIGHT, "video_num_frames": 20} | overrides
    with pytest.raises(ptw.DataLoadError, match=message):
        ptw.build_frame_homographies(flight_log(flight), **metadata)


def test_numpy_integer_frame_count_is_accepted() -> None:
    flight = _hover(NADIR)
    homographies = ptw.build_frame_homographies(flight_log(flight), FPS, WIDTH, HEIGHT, np.int64(len(flight.times_s)))
    assert len(homographies) == len(flight.times_s)


@pytest.mark.parametrize(("column", "value"), [("x", "a"), ("x", np.inf), ("y", -np.inf), ("frame", np.inf)])
def test_non_numeric_or_infinite_track_value_raises_data_load_error(column: str, value: object) -> None:
    flight = _hover(NADIR)
    tracks = _fixed_pixel_tracks([CENTRE], len(flight.times_s)).astype({column: object})
    tracks.loc[3, column] = value
    with pytest.raises(ptw.DataLoadError, match=f"column '{column}'"):
        _convert(tracks, flight)


def test_infinite_log_value_raises_data_load_error() -> None:
    flight = _hover(NADIR)
    log = flight_log(flight)
    log.loc[10, "altitude(m)"] = np.inf
    tracks = _fixed_pixel_tracks([CENTRE], len(flight.times_s))
    with pytest.raises(ptw.DataLoadError, match=r"infinite.*altitude\(m\)"):
        ptw.convert_pixel_to_world(tracks, log, FPS, WIDTH, HEIGHT, len(flight.times_s))


def test_time_going_backwards_message_distinguishes_epoch_millisecond_times() -> None:
    flight = _hover(NADIR)
    log = flight_log(flight)
    column = log.columns.get_loc("time(millisecond)")
    log.iloc[[20, 21], column] = log.iloc[[21, 20], column].to_numpy()
    with pytest.raises(ptw.DataLoadError, match=r"1700000002100 then 1700000002000"):
        ptw.build_frame_homographies(log, FPS, WIDTH, HEIGHT, len(flight.times_s))


# ---- Species label: majority vote per target -----------------------------------------------------------------------

def test_species_label_is_the_majority_label_or_unknown_without_labels() -> None:
    flight = _hover(NADIR)
    tracks = _fixed_pixel_tracks([CENTRE, (CENTRE[0] + 50.0, CENTRE[1])], 3)
    tracks["label"] = ["shark", "marlin", "marlin", np.nan, np.nan, np.nan]
    result = _convert(tracks, flight)
    assert result.groupby("target_id")["species_label"].first().to_dict() == {0: "marlin", 1: "Unknown"}
