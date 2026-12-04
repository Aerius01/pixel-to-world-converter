"""Checks against the real sample flights (D2, D10); marked `data`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pymap3d as pm
import pytest
from numpy.typing import NDArray

import pixel_to_world_converter as ptw
from pixel_to_world_converter.config import CONVERSION_FACTOR
from pixel_to_world_converter.preprocessing.sensor_alignment import log_velocities_enu
from pixel_to_world_converter.validation import prepare_drone_log

pytestmark = pytest.mark.data

MOVING_SPEED_MPS = 2.0  # a flight whose logged horizontal speed reaches this counts as moving
MIN_CORRELATION = 0.7
NADIR_TOLERANCE_DEG = 0.5
# The roadmap asked for 0.5 m, but that cannot catch the velocity bugs below, so this is tighter.
# Per-flight medians measured on the sample flights: correct code 0.023-0.067 m; velocity negated up to 0.40 m,
# East/North velocity swapped up to 0.26 m, velocity zeroed up to 0.18 m.
CENTRE_MEDIAN_TOLERANCE_M = 0.12


@dataclass(frozen=True)
class SampleFlight:
    name: str
    log: pd.DataFrame
    times_s: NDArray[np.float64]  # relative to row 0
    east_north: NDArray[np.float64]  # (n, 2) GPS position in ENU, origin row 0 at sea level

    @property
    def strictly_increasing(self) -> bool:
        return bool(np.all(np.diff(self.times_s) > 0.0))

    @property
    def nadir(self) -> bool:
        pitch = self.log["gimbalPitchRaw"].to_numpy(dtype=float) / CONVERSION_FACTOR
        return bool(np.all(np.abs(pitch + 90.0) <= NADIR_TOLERANCE_DEG))

    @property
    def max_logged_speed(self) -> float:
        return float(np.hypot(self.log["velocityX(mps)"], self.log["velocityY(mps)"]).max())


def _load_flights(sample_data_dir: Path) -> list[SampleFlight]:
    flights = []
    for path in sorted((sample_data_dir / "corrected_flight_logs").glob("*.csv")):
        log = pd.read_csv(path)
        times = (log["time(millisecond)"].to_numpy(dtype=float) - float(log["time(millisecond)"].iloc[0])) / 1000.0
        latitude, longitude = log["latitude"], log["longitude"]
        east, north, _ = pm.geodetic2enu(
            latitude, longitude, log["altitude(m)"], latitude.iloc[0], longitude.iloc[0], 0.0
        )
        flights.append(SampleFlight(path.stem, log, times, np.column_stack([east, north]).astype(float)))
    assert flights, f"no flight logs in {sample_data_dir / 'corrected_flight_logs'}"
    return flights


@pytest.fixture(scope="module")
def flights(sample_data_dir: Path) -> list[SampleFlight]:
    return _load_flights(sample_data_dir)


def test_logged_velocity_maps_to_enu_per_d2(flights: list[SampleFlight]) -> None:
    moving = [f for f in flights if f.strictly_increasing and f.max_logged_speed >= MOVING_SPEED_MPS]
    assert len(moving) >= 3, f"expected several moving flights, found {[f.name for f in moving]}"
    failures = []
    for flight in moving:
        gps_velocity = np.gradient(flight.east_north, flight.times_s, axis=0)
        logged_enu = log_velocities_enu(prepare_drone_log(flight.log))[:, :2]
        for axis, label in enumerate(("east", "north")):
            correlation = float(np.corrcoef(gps_velocity[:, axis], logged_enu[:, axis])[0, 1])
            if not correlation > MIN_CORRELATION:
                failures.append(f"{flight.name} {label}: r = {correlation:.2f}")
    assert not failures, "logged velocity does not match GPS-derived ENU velocity: " + "; ".join(failures)


def _video_properties(video_path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"cannot open {video_path}")
        return (
            float(capture.get(cv2.CAP_PROP_FPS)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def test_nadir_image_centre_tracks_drone_gps(flights: list[SampleFlight], sample_data_dir: Path) -> None:
    nadir = [f for f in flights if f.nadir and f.strictly_increasing]
    assert len(nadir) >= 3, f"expected several straight-down flights, found {[f.name for f in nadir]}"
    report = []
    failed = False
    for flight in nadir:
        fps, width, height, n_frames = _video_properties(sample_data_dir / "video_clips" / f"{flight.name}.MOV")
        frames = np.arange(n_frames)
        tracks = pd.DataFrame(
            {"id": 1, "x": width / 2.0, "y": height / 2.0, "frame": frames, "label": "centre"}
        )
        result = ptw.convert_pixel_to_world(tracks, flight.log, fps, width, height, n_frames)
        frame_times = result["frame"].to_numpy(dtype=float) / fps
        drone = np.column_stack(
            [np.interp(frame_times, flight.times_s, flight.east_north[:, axis]) for axis in range(2)]
        )
        errors = np.linalg.norm(result[["avg_pos_x", "avg_pos_y"]].to_numpy(dtype=float) - drone, axis=1)
        median = float(np.median(errors))
        failed = failed or median >= CENTRE_MEDIAN_TOLERANCE_M
        report.append(
            f"{flight.name}: median {median:.3f} m (limit {CENTRE_MEDIAN_TOLERANCE_M} m), max {errors.max():.2f} m"
        )
    assert not failed, "image centre is not at the drone on straight-down flights: " + "; ".join(report)
