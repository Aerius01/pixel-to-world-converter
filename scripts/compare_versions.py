"""Before/after comparison of the pixel-to-world converter (1.x at 41f28c0 versus the importable 2.0.0).

Usage:
    python scripts/compare_versions.py --before <worktree of 41f28c0> --out <dir> [--data <sample folder>]
        [--plots-dir <dir>] [--coordinate-fix <worktree of 2.0.0 without the frame-gap velocity fix>]

"Before" (and the optional coordinate-fix-only version) runs in a subprocess with its checkout first on
``sys.path`` (all versions share the package name), "new" is the package importable in this interpreter.
With ``--coordinate-fix`` the velocity change at frame gaps (coordinate-fix-only versus final) is also tabulated.
The 1.x output columns are mapped as described in the
roadmap (D13): old ``avg_pos_y`` is East, old ``avg_pos_x`` is North, old angle in maths style is ``90 - angle``.

Writes into ``--out``: ``world_coordinates/``, ``preferred_format/``, ``tables/`` (Markdown and CSV) and, unless
``--plots-dir`` is given, ``plots/``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

# The package of the checkout this script lives in must win over any editable install of another checkout.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pixel_to_world_converter  # noqa: E402
from pixel_to_world_converter import convert_pixel_to_world  # noqa: E402
from pixel_to_world_converter.config import CONVERSION_FACTOR  # noqa: E402

SAMPLE_DATA_ENV = "PTW_SAMPLE_DATA"
DEFAULT_RELATIVE_TO_REPO = Path("..") / "01-Marlin-Tracking" / "matt-data" / "Moderndataset_stat_mob"
TRACK_FILE_PATTERN = "{flight}_frame00000--0001_dtc_converted{flight}_frame00000--0001_predictions.csv"
TRACK_COLUMNS = ["id", "x", "y", "frame", "label"]
KEY_COLUMNS = ["frame", "target_id"]
GIMBAL_PITCH_COLUMN = "gimbalPitchRaw"
NADIR_PITCH_DEG = -90.0
NADIR_PITCH_TOLERANCE_DEG = 1.0
INPUT_DIFF_TOLERANCE = 1e-6
POSITION_COLUMNS = ["avg_pos_x", "avg_pos_y"]
VELOCITY_COLUMNS = ["avg_vel_x", "avg_vel_y", "avg_vel", "angle"]
POSITION_IDENTICAL_TOLERANCE = 1e-9
VELOCITY_CHANGE_TOLERANCE = 1e-9
FULL_CIRCLE_DEG = 360.0
HALF_CIRCLE_DEG = 180.0
QUARTER_CIRCLE_DEG = 90.0
P95 = 95.0
# Thresholds from the WP 2.2 acceptance checks (straight-down flights, physical view).
CHECK_MEDIAN_SHIFT_M = 0.5
CHECK_MAX_SHIFT_M = 2.0
CHECK_HEADING_MEDIAN_DEG = 5.0
# Plot settings.
PLOT_DPI = 80
TRACK_PLOT_FLIGHTS = ("BB58_mob_m1", "BB64_mob_m1")
TILTED_FLIGHT = "BB64_mob_m1"
COLOR_OLD = "#E69F00"
COLOR_NEW = "#0072B2"
COLOR_DELIVERED = "#999999"

# Run in a fresh interpreter (``python -I -c``): old package first on sys.path, results exchanged through files.
EXTERNAL_RUNNER = """
import json, sys
import pandas as pd
old_root, tracks_path, log_path, meta_json, out_path = sys.argv[1:6]
sys.path.insert(0, old_root)
import pixel_to_world_converter as old
from pixel_to_world_converter import convert_pixel_to_world
meta = json.loads(meta_json)
df = convert_pixel_to_world(pd.read_csv(tracks_path), pd.read_csv(log_path), meta['fps'], meta['width'],
                            meta['height'], meta['num_frames'])
df.to_csv(out_path, index=False)
print(json.dumps({'file': old.__file__}))
"""


class ComparisonError(RuntimeError):
    """Raised when the comparison cannot run or its inputs are inconsistent."""


Baseline = Literal["vs_old", "vs_delivered"]
BASELINES: tuple[Baseline, ...] = ("vs_old", "vs_delivered")


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    num_frames: int


@dataclass(frozen=True)
class Checkout:
    """A converter checkout and the package directory a runner importing it must report."""

    root: Path
    package_dir: Path


@dataclass(frozen=True)
class Spread:
    """Median, 95th percentile and maximum of a non-negative quantity."""

    median: float
    p95: float
    maximum: float


@dataclass(frozen=True)
class ByNameView:
    """What a script reading the old column names sees when the new file is dropped in (median absolute change)."""

    pos_x_m: float
    pos_y_m: float
    vel_x_mps: float
    vel_y_mps: float
    angle_deg: float


@dataclass(frozen=True)
class PhysicalView:
    """Change after mapping the old columns to East/North and the maths-style angle (D13)."""

    position_m: Spread
    velocity_mps: Spread
    heading_deg: Spread


@dataclass(frozen=True)
class BaselineComparison:
    matched_rows: int
    only_in_old: int
    only_in_new: int
    label_differs: int
    by_name: ByNameView
    physical: PhysicalView


@dataclass(frozen=True)
class InputDifference:
    """Delivered February outputs versus the 41f28c0 output on the same tracks."""

    delivered_rows: int
    old_rows: int
    only_in_delivered: int
    only_in_old: int
    differing_rows: int
    label_differs: int


@dataclass(frozen=True)
class FrameGapVelocity:
    """Velocity change at frame gaps: coordinate-fix-only 2.0.0 versus final 2.0.0 (positions must be identical)."""

    gap_steps: int
    targets_with_gaps: int
    rows_changed: int
    speed_mps: Spread
    heading_deg: Spread


@dataclass(frozen=True)
class FlightResult:
    flight: str
    pitch_deg: float
    straight_down: bool
    rows_new: int
    vs_old: BaselineComparison
    vs_delivered: BaselineComparison
    input_difference: InputDifference
    frame_gap: FrameGapVelocity | None
    seconds_old: float
    seconds_new: float

    def comparison(self, baseline: Baseline) -> BaselineComparison:
        return self.vs_old if baseline == "vs_old" else self.vs_delivered


# ---------------------------------------------------------------------------
# Paths and inputs
# ---------------------------------------------------------------------------


def resolve_data_dir(configured: Path | None) -> Path:
    """Sample folder: ``--data``, else ``$PTW_SAMPLE_DATA``, else the default next to the main checkout (D10)."""
    if configured is not None:
        path = configured
    elif os.environ.get(SAMPLE_DATA_ENV):
        path = Path(os.environ[SAMPLE_DATA_ENV])
    else:
        here = Path(__file__).resolve().parent
        try:
            common_dir = subprocess.run(
                ["git", "rev-parse", "--git-common-dir"], cwd=here, check=True, capture_output=True, text=True
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError) as error:
            raise ComparisonError(
                f"Could not locate the main checkout ({error!r}); pass --data or set {SAMPLE_DATA_ENV}"
            ) from error
        path = (here / common_dir).resolve().parent / DEFAULT_RELATIVE_TO_REPO
    path = path.expanduser().resolve()
    if not (path / "corrected_flight_logs").is_dir():
        raise ComparisonError(f"Sample data not found at {path} (no corrected_flight_logs/ folder there)")
    return path


def list_flights(data_dir: Path) -> list[str]:
    """Flight names, one per corrected flight log."""
    flights = sorted(path.stem for path in (data_dir / "corrected_flight_logs").glob("*.csv"))
    if not flights:
        raise ComparisonError(f"No flight logs in {data_dir / 'corrected_flight_logs'}")
    return flights


def read_video_meta(video_path: Path) -> VideoMeta:
    """Frame rate, size and frame count read from the video itself."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ComparisonError(f"Cannot open video {video_path}")
        return VideoMeta(
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            num_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()


def read_tracks(path: Path) -> pd.DataFrame:
    """Corrected tracks with the raw per-row labels; every converter votes its own species label."""
    return pd.read_csv(path)[TRACK_COLUMNS]


def resolve_checkout(root: Path, flag: str) -> Checkout:
    """The checkout at ``root`` (given as ``flag``), which must contain the converter package."""
    resolved = root.resolve()
    package_dir = (resolved / "pixel_to_world_converter").resolve()
    if not (package_dir / "__init__.py").is_file():
        raise ComparisonError(f"{flag} {resolved} has no pixel_to_world_converter package")
    return Checkout(resolved, package_dir)


# ---------------------------------------------------------------------------
# Running the old version
# ---------------------------------------------------------------------------


def run_external(root: Path, tracks: pd.DataFrame, log_path: Path, meta: VideoMeta) -> tuple[pd.DataFrame, Path]:
    """Run another checkout's converter in a subprocess; returns its output and the package file it imported."""
    with tempfile.TemporaryDirectory() as tmp:
        tracks_path = Path(tmp) / "tracks.csv"
        out_path = Path(tmp) / "external_out.csv"
        tracks.to_csv(tracks_path, index=False)
        meta_json = json.dumps(asdict(meta))
        command = [sys.executable, "-I", "-c", EXTERNAL_RUNNER, str(root), str(tracks_path), str(log_path),
                   meta_json, str(out_path)]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise ComparisonError(f"Converter at {root} failed (exit {completed.returncode}):\n{completed.stderr}")
        if not completed.stdout.strip():
            raise ComparisonError(f"Converter at {root} exited 0 but printed nothing on stdout:\n{completed.stderr}")
        imported = Path(json.loads(completed.stdout.strip().splitlines()[-1])["file"]).resolve()
        return pd.read_csv(out_path), imported


# ---------------------------------------------------------------------------
# Metrics (pure)
# ---------------------------------------------------------------------------


def wrap_degrees(delta: np.ndarray) -> np.ndarray:
    """Wrap angle differences to (-180, 180]."""
    return HALF_CIRCLE_DEG - np.mod(HALF_CIRCLE_DEG - delta, FULL_CIRCLE_DEG)


def spread(values: np.ndarray) -> Spread:
    if values.size == 0:
        return Spread(np.nan, np.nan, np.nan)
    return Spread(float(np.median(values)), float(np.percentile(values, P95)), float(np.max(values)))


@dataclass(frozen=True)
class Matched:
    """Rows present in both tables of a (frame, target_id) join; columns carry ``_left`` / ``_right`` suffixes."""

    rows: pd.DataFrame
    only_left: int
    only_right: int

    def left(self, name: str) -> np.ndarray:
        return self.rows[f"{name}_left"].to_numpy(dtype=np.float64)

    def right(self, name: str) -> np.ndarray:
        return self.rows[f"{name}_right"].to_numpy(dtype=np.float64)

    def has_heading(self) -> np.ndarray:
        """Rows where both sides move, so a heading exists on both."""
        return (self.left("avg_vel") != 0.0) & (self.right("avg_vel") != 0.0)

    def label_differences(self) -> int:
        """Matched rows whose ``species_label`` differs between the two sides."""
        left = self.rows["species_label_left"].fillna("")
        return int((left != self.rows["species_label_right"].fillna("")).sum())


def match_rows(left: pd.DataFrame, right: pd.DataFrame) -> Matched:
    """Outer join on (frame, target_id), keeping the matched rows and counting the unmatched ones per side."""
    for name, frame in (("left", left), ("right", right)):
        if frame.duplicated(KEY_COLUMNS).any():
            raise ComparisonError(f"Duplicate (frame, target_id) keys in the {name} table")
    joined = left.merge(right, on=KEY_COLUMNS, how="outer", suffixes=("_left", "_right"), indicator=True)
    matched = joined[joined["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)
    return Matched(matched, int((joined["_merge"] == "left_only").sum()), int((joined["_merge"] == "right_only").sum()))


def old_to_enu(old: pd.DataFrame) -> pd.DataFrame:
    """1.x columns with their 2.0.0 meaning (D13): East/North positions and velocities, maths-style angle."""
    mapped = old.rename(
        columns={"avg_pos_y": "avg_pos_x", "avg_pos_x": "avg_pos_y", "avg_vel_y": "avg_vel_x", "avg_vel_x": "avg_vel_y"}
    )
    return mapped.assign(angle=QUARTER_CIRCLE_DEG - old["angle"])


def compare_to_new(old: pd.DataFrame, new: pd.DataFrame) -> BaselineComparison:
    """Both views of D13 between an old-convention table and the new one."""
    by_name_match = match_rows(old, new)

    def median_abs_change(name: str) -> float:
        return float(np.median(np.abs(by_name_match.right(name) - by_name_match.left(name))))

    by_name = ByNameView(
        pos_x_m=median_abs_change("avg_pos_x"),
        pos_y_m=median_abs_change("avg_pos_y"),
        vel_x_mps=median_abs_change("avg_vel_x"),
        vel_y_mps=median_abs_change("avg_vel_y"),
        angle_deg=float(np.median(np.abs(wrap_degrees(by_name_match.right("angle") - by_name_match.left("angle"))))),
    )
    m = match_rows(old_to_enu(old), new)
    shift = np.hypot(
        m.right("avg_pos_x") - m.left("avg_pos_x"), m.right("avg_pos_y") - m.left("avg_pos_y")
    )
    dvel = np.hypot(
        m.right("avg_vel_x") - m.left("avg_vel_x"), m.right("avg_vel_y") - m.left("avg_vel_y")
    )
    heading = np.abs(wrap_degrees(m.right("angle") - m.left("angle")))
    return BaselineComparison(
        matched_rows=len(m.rows),
        only_in_old=m.only_left,
        only_in_new=m.only_right,
        label_differs=m.label_differences(),
        by_name=by_name,
        physical=PhysicalView(spread(shift), spread(dvel), spread(heading[m.has_heading()])),
    )


def input_difference(delivered: pd.DataFrame, old: pd.DataFrame) -> InputDifference:
    """Count rows only in one output and rows whose numeric columns differ beyond the tolerance."""
    m = match_rows(delivered, old)
    numeric = [
        c
        for c in delivered.columns
        if c not in KEY_COLUMNS and pd.api.types.is_numeric_dtype(delivered[c]) and c in old.columns
    ]
    differing = np.zeros(len(m.rows), dtype=bool)
    for c in numeric:
        difference = m.right(c) - m.left(c)
        if c == "angle":
            difference = wrap_degrees(difference)
        differing |= ~(np.abs(difference) <= INPUT_DIFF_TOLERANCE)
    return InputDifference(
        len(delivered), len(old), m.only_left, m.only_right, int(differing.sum()), m.label_differences()
    )


def count_frame_gaps(tracks: pd.DataFrame) -> tuple[int, int]:
    """Steps where a target skipped frames, and the number of targets with at least one such step."""
    steps = tracks.groupby("id", sort=False)["frame"].diff()
    gap_rows = steps > 1
    return int(gap_rows.sum()), int(tracks.loc[gap_rows, "id"].nunique())


def frame_gap_velocity(coordinate_fix: pd.DataFrame, final: pd.DataFrame, tracks: pd.DataFrame) -> FrameGapVelocity:
    """Rows whose velocity changed between coordinate-fix-only and final, with positions asserted identical."""
    m = match_rows(coordinate_fix, final)
    if m.only_left or m.only_right:
        raise ComparisonError(f"Coordinate-fix and final outputs differ in rows ({m.only_left} vs {m.only_right})")
    for name in POSITION_COLUMNS:
        worst = float(np.max(np.abs(m.right(name) - m.left(name)), initial=0.0))
        if not worst <= POSITION_IDENTICAL_TOLERANCE:
            raise ComparisonError(f"{name} differs between coordinate-fix-only and final by up to {worst:g} m")
    changed = np.zeros(len(m.rows), dtype=bool)
    for name in VELOCITY_COLUMNS:
        difference = m.right(name) - m.left(name)
        if name == "angle":
            difference = wrap_degrees(difference)
        changed |= ~(np.abs(difference) <= VELOCITY_CHANGE_TOLERANCE)
    gap_steps, gap_targets = count_frame_gaps(tracks)
    return FrameGapVelocity(
        gap_steps=gap_steps,
        targets_with_gaps=gap_targets,
        rows_changed=int(changed.sum()),
        speed_mps=spread(np.abs(m.right("avg_vel") - m.left("avg_vel"))[changed]),
        heading_deg=spread(np.abs(wrap_degrees(m.right("angle") - m.left("angle")))[changed & m.has_heading()]),
    )


def to_preferred_format(world: pd.DataFrame) -> pd.DataFrame:
    """MarlinTracking's preferred layout: FRAME_IDX, then X_<id>_<label>, Y_<id>_<label> per target by id."""
    if world.empty:
        raise ComparisonError("Converter output is empty; no preferred format can be built")
    ids = world["target_id"].unique()
    if not pd.api.types.is_numeric_dtype(world["target_id"]):
        raise ComparisonError(
            f"Target ids must be numeric for the preferred format, got dtype {world['target_id'].dtype}"
        )
    fractional = sorted(float(i) for i in ids if i != int(i))
    if fractional:
        raise ComparisonError(f"Non-integer target ids would collide in preferred format column names: {fractional}")
    frames = np.arange(int(world["frame"].max()) + 1)
    columns: dict[str, np.ndarray] = {"FRAME_IDX": frames}
    for target_id in sorted(ids):
        rows = world[world["target_id"] == target_id].set_index("frame")
        label = rows["species_label"].iloc[0]
        for prefix, source in (("X", "avg_pos_x"), ("Y", "avg_pos_y")):
            columns[f"{prefix}_{int(target_id)}_{label}"] = rows[source].reindex(frames).to_numpy()
    return pd.DataFrame(columns)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _f(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def by_name_table(results: list[FlightResult], baseline: Baseline) -> str:
    headers = ["Flight", "Camera pitch (deg)", "Rows compared", "`avg_pos_x` (m)", "`avg_pos_y` (m)",
               "`avg_vel_x` (m/s)", "`avg_vel_y` (m/s)", "`angle` (deg)"]
    rows = []
    for r in results:
        c = r.comparison(baseline)
        b = c.by_name
        rows.append([r.flight, f"{r.pitch_deg:.0f}", f"{c.matched_rows:,}", _f(b.pos_x_m), _f(b.pos_y_m),
                     _f(b.vel_x_mps), _f(b.vel_y_mps), _f(b.angle_deg, 1)])
    return markdown_table(headers, rows)


def physical_table(results: list[FlightResult], baseline: Baseline) -> str:
    headers = ["Flight", "Camera pitch (deg)", "Position shift, median (m)", "95th percentile (m)", "Largest (m)",
               "Velocity change, median (m/s)", "95th percentile (m/s)", "Heading change, median (deg)",
               "95th percentile (deg)"]
    rows = []
    for r in results:
        p = r.comparison(baseline).physical
        rows.append([r.flight, f"{r.pitch_deg:.0f}", _f(p.position_m.median), _f(p.position_m.p95),
                     _f(p.position_m.maximum), _f(p.velocity_mps.median), _f(p.velocity_mps.p95),
                     _f(p.heading_deg.median, 1), _f(p.heading_deg.p95, 1)])
    return markdown_table(headers, rows)


def unmatched_table(results: list[FlightResult]) -> str:
    headers = ["Flight", "Rows in 2.0.0", "Rows only in 1.x re-run", "Rows only in 2.0.0 (vs re-run)",
               "Rows only in delivered file", "Rows only in 2.0.0 (vs delivered)",
               "Rows with another species label (vs re-run)", "Rows with another species label (vs delivered)"]
    rows = [[r.flight, f"{r.rows_new:,}", f"{r.vs_old.only_in_old:,}", f"{r.vs_old.only_in_new:,}",
             f"{r.vs_delivered.only_in_old:,}", f"{r.vs_delivered.only_in_new:,}",
             f"{r.vs_old.label_differs:,}", f"{r.vs_delivered.label_differs:,}"] for r in results]
    return markdown_table(headers, rows)


def input_difference_table(results: list[FlightResult]) -> str:
    headers = ["Flight", "Rows in delivered file", "Rows in 1.x re-run", "Rows only in delivered",
               "Rows only in re-run", f"Rows differing by more than {INPUT_DIFF_TOLERANCE:g}",
               "Rows with another species label"]
    rows = []
    for r in results:
        d = r.input_difference
        rows.append([r.flight, f"{d.delivered_rows:,}", f"{d.old_rows:,}", f"{d.only_in_delivered:,}",
                     f"{d.only_in_old:,}", f"{d.differing_rows:,}", f"{d.label_differs:,}"])
    return markdown_table(headers, rows)


def frame_gap_table(results: list[FlightResult]) -> str:
    headers = ["Flight", "Frame gaps (steps)", "Targets with gaps", "Rows with changed velocity",
               "Speed change, median (m/s)", "95th percentile (m/s)", "Largest (m/s)",
               "Heading change, median (deg)", "95th percentile (deg)", "Largest (deg)"]
    rows = []
    gaps: list[FrameGapVelocity] = []
    for r in results:
        g = r.frame_gap
        if g is None:
            raise ComparisonError(f"No frame-gap result for {r.flight}")
        gaps.append(g)
        rows.append([r.flight, f"{g.gap_steps:,}", f"{g.targets_with_gaps:,}", f"{g.rows_changed:,}",
                     _f(g.speed_mps.median), _f(g.speed_mps.p95), _f(g.speed_mps.maximum),
                     _f(g.heading_deg.median, 1), _f(g.heading_deg.p95, 1), _f(g.heading_deg.maximum, 1)])
    rows.append(["**All flights**", f"{sum(g.gap_steps for g in gaps):,}",
                 f"{sum(g.targets_with_gaps for g in gaps):,}", f"{sum(g.rows_changed for g in gaps):,}",
                 "", "", "", "", "", ""])
    return markdown_table(headers, rows)


def results_frame(results: list[FlightResult]) -> pd.DataFrame:
    """Every metric of every flight and baseline as one flat table."""
    records = []
    for r in results:
        d = r.input_difference
        extra: dict[str, int] = {
            "rows_new": r.rows_new, "input_delivered_rows": d.delivered_rows, "input_old_rows": d.old_rows,
            "input_only_in_delivered": d.only_in_delivered, "input_only_in_old": d.only_in_old,
            "input_differing_rows": d.differing_rows, "input_label_differs": d.label_differs,
        }
        gap: dict[str, int | float] = {}
        if r.frame_gap is not None:
            g = r.frame_gap
            gap = {
                "gap_steps": g.gap_steps, "gap_targets": g.targets_with_gaps, "gap_rows_changed": g.rows_changed,
                "gap_speed_median_mps": g.speed_mps.median, "gap_speed_p95_mps": g.speed_mps.p95,
                "gap_speed_max_mps": g.speed_mps.maximum, "gap_heading_median_deg": g.heading_deg.median,
                "gap_heading_p95_deg": g.heading_deg.p95, "gap_heading_max_deg": g.heading_deg.maximum,
            }
        for baseline in BASELINES:
            c = r.comparison(baseline)
            records.append({**extra, **gap,
                "flight": r.flight, "baseline": baseline, "pitch_deg": r.pitch_deg,
                "matched_rows": c.matched_rows, "only_in_old": c.only_in_old, "only_in_new": c.only_in_new,
                "label_differs": c.label_differs,
                "name_pos_x_m": c.by_name.pos_x_m, "name_pos_y_m": c.by_name.pos_y_m,
                "name_vel_x_mps": c.by_name.vel_x_mps, "name_vel_y_mps": c.by_name.vel_y_mps,
                "name_angle_deg": c.by_name.angle_deg,
                "shift_median_m": c.physical.position_m.median, "shift_p95_m": c.physical.position_m.p95,
                "shift_max_m": c.physical.position_m.maximum,
                "dvel_median_mps": c.physical.velocity_mps.median, "dvel_p95_mps": c.physical.velocity_mps.p95,
                "dvel_max_mps": c.physical.velocity_mps.maximum,
                "heading_median_deg": c.physical.heading_deg.median, "heading_p95_deg": c.physical.heading_deg.p95,
                "heading_max_deg": c.physical.heading_deg.maximum,
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_shift_bars(results: list[FlightResult], path: Path) -> None:
    """Median position shift per flight (physical view), all flights and without the tilted flight."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    panels = (
        (axes[0], results, "All flights"),
        (axes[1], [r for r in results if r.flight != TILTED_FLIGHT], f"Without {TILTED_FLIGHT} (zoomed in)"),
    )
    for ax, subset, title in panels:
        x = np.arange(len(subset))
        ax.bar(x - 0.2, [r.vs_delivered.physical.position_m.median for r in subset], 0.4, color=COLOR_DELIVERED,
               label="vs the files you hold (Feb 2026)")
        ax.bar(x + 0.2, [r.vs_old.physical.position_m.median for r in subset], 0.4, color=COLOR_NEW,
               label="vs the old converter re-run")
        ax.set_xticks(x)
        ax.set_xticklabels([r.flight for r in subset], rotation=70, ha="right", fontsize=8)
        ax.set_ylabel("Median position shift (m)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_tracks(flight: str, old: pd.DataFrame, new: pd.DataFrame, path: Path) -> None:
    """Old (mapped to East/North) and new positions of every target of one flight."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    old_enu = old_to_enu(old)
    old_labeled = new_labeled = False
    for target_id in np.union1d(old_enu["target_id"].unique(), new["target_id"].unique()):
        o = old_enu[old_enu["target_id"] == target_id]
        n = new[new["target_id"] == target_id]
        if not o.empty:
            ax.plot(o["avg_pos_x"], o["avg_pos_y"], "--", color=COLOR_OLD, lw=1.2,
                    label=None if old_labeled else "old (1.x)")
            old_labeled = True
        if not n.empty:
            ax.plot(n["avg_pos_x"], n["avg_pos_y"], "-", color=COLOR_NEW, lw=1.2,
                    label=None if new_labeled else "new (2.0.0)")
            new_labeled = True
        if not o.empty:
            ax.plot(o["avg_pos_x"].iloc[0], o["avg_pos_y"].iloc[0], "o", color=COLOR_OLD, ms=4)
        if not n.empty:
            ax.plot(n["avg_pos_x"].iloc[0], n["avg_pos_y"].iloc[0], "o", color=COLOR_NEW, ms=4)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(f"{flight}: target tracks (dots = first position)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_checked(checkout: Checkout, tracks: pd.DataFrame, log_path: Path, meta: VideoMeta) -> pd.DataFrame:
    """``run_external`` plus the check that the imported package is the expected one."""
    output, imported = run_external(checkout.root, tracks, log_path, meta)
    if imported.parent != checkout.package_dir:
        raise ComparisonError(f"Runner imported {imported}, expected a package under {checkout.package_dir}")
    return output


def process_flight(
    flight: str,
    data_dir: Path,
    before: Checkout,
    out_dir: Path,
    plots_dir: Path,
    coordinate_fix: Checkout | None,
) -> FlightResult:
    """Convert one flight with both versions, compare, and write its outputs."""
    log_path = data_dir / "corrected_flight_logs" / f"{flight}.csv"
    tracks = read_tracks(data_dir / "corrected_combined_predictions" / TRACK_FILE_PATTERN.format(flight=flight))
    meta = read_video_meta(data_dir / "video_clips" / f"{flight}.MOV")
    log = pd.read_csv(log_path)
    pitch = float(np.median(log[GIMBAL_PITCH_COLUMN]) / CONVERSION_FACTOR)

    start = time.perf_counter()
    old = run_checked(before, tracks, log_path, meta)
    seconds_old = time.perf_counter() - start

    start = time.perf_counter()
    new = convert_pixel_to_world(tracks, log, meta.fps, meta.width, meta.height, meta.num_frames)
    seconds_new = time.perf_counter() - start

    gap: FrameGapVelocity | None = None
    if coordinate_fix is not None:
        gap = frame_gap_velocity(run_checked(coordinate_fix, tracks, log_path, meta), new, tracks)

    delivered = pd.read_csv(data_dir / "processed_tracks" / "world_coordinates" / f"{flight}_world_trajectory.csv")

    new.to_csv(out_dir / "world_coordinates" / f"{flight}_world_trajectory.csv", index=False)
    to_preferred_format(new).to_csv(out_dir / "preferred_format" / f"{flight}_preferred_format.csv", index=False)

    if flight in TRACK_PLOT_FLIGHTS:
        plot_tracks(flight, old, new, plots_dir / f"tracks_{flight}.png")
    return FlightResult(
        flight=flight,
        pitch_deg=pitch,
        straight_down=abs(pitch - NADIR_PITCH_DEG) <= NADIR_PITCH_TOLERANCE_DEG,
        rows_new=len(new),
        vs_old=compare_to_new(old, new),
        vs_delivered=compare_to_new(delivered, new),
        input_difference=input_difference(delivered, old),
        frame_gap=gap,
        seconds_old=seconds_old,
        seconds_new=seconds_new,
    )


def checks(results: list[FlightResult]) -> list[str]:
    """Acceptance-check lines (straight-down flights, physical and by-name views); informational, not fatal."""
    lines = []
    for r in results:
        for baseline in BASELINES:
            c = r.comparison(baseline)
            p = c.physical
            if r.straight_down:
                ok = (
                    p.position_m.median < CHECK_MEDIAN_SHIFT_M
                    and p.position_m.maximum < CHECK_MAX_SHIFT_M
                    and p.heading_deg.median < CHECK_HEADING_MEDIAN_DEG
                )
                lines.append(
                    f"CHECK {'ok  ' if ok else 'FAIL'} {r.flight} {baseline}: shift median {p.position_m.median:.2f} m,"
                    f" max {p.position_m.maximum:.2f} m, heading median {p.heading_deg.median:.1f} deg,"
                    f" by-name pos_x median {c.by_name.pos_x_m:.2f} m"
                )
            else:
                lines.append(
                    f"CHECK info {r.flight} {baseline} (tilted, pitch {r.pitch_deg:.0f}): shift median "
                    f"{p.position_m.median:.2f} m, max {p.position_m.maximum:.2f} m"
                )
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", type=Path, required=True, help="worktree of the 1.x converter (41f28c0)")
    parser.add_argument("--coordinate-fix", type=Path, default=None,
                        help="worktree of 2.0.0 without the frame-gap velocity fix (adds the frame-gap table)")
    parser.add_argument("--out", type=Path, required=True, help="output folder (outside the repo)")
    parser.add_argument("--data", type=Path, default=None, help="sample-data folder (default: see D10)")
    parser.add_argument("--plots-dir", type=Path, default=None, help="PNG folder (default: <out>/plots)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.perf_counter()
    before = resolve_checkout(args.before, "--before")
    new_dir = Path(pixel_to_world_converter.__file__).resolve().parent
    print(f"before package: {before.package_dir}")
    print(f"new package:    {new_dir}")
    coordinate_fix = resolve_checkout(args.coordinate_fix, "--coordinate-fix") if args.coordinate_fix else None
    package_dirs = [before.package_dir, new_dir]
    if coordinate_fix is not None:
        print(f"coordinate-fix package: {coordinate_fix.package_dir}")
        package_dirs.append(coordinate_fix.package_dir)
    if len(set(package_dirs)) != len(package_dirs):
        raise ComparisonError(f"Package directories must all differ: {', '.join(map(str, package_dirs))}")

    data_dir = resolve_data_dir(args.data)
    out_dir = args.out.resolve()
    plots_dir = (args.plots_dir or out_dir / "plots").resolve()
    for sub in ("world_coordinates", "preferred_format", "tables"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    print(f"data:  {data_dir}\nout:   {out_dir}\nplots: {plots_dir}")

    results: list[FlightResult] = []
    for flight in list_flights(data_dir):
        result = process_flight(flight, data_dir, before, out_dir, plots_dir, coordinate_fix)
        results.append(result)
        print(f"{flight}: {result.rows_new:,} rows, old {result.seconds_old:.1f} s, new {result.seconds_new:.1f} s")

    tables = out_dir / "tables"
    sections = {
        "by_name_vs_delivered": by_name_table(results, "vs_delivered"),
        "by_name_vs_old": by_name_table(results, "vs_old"),
        "physical_vs_delivered": physical_table(results, "vs_delivered"),
        "physical_vs_old": physical_table(results, "vs_old"),
        "unmatched_rows": unmatched_table(results),
        "input_differences": input_difference_table(results),
    }
    if coordinate_fix is not None:
        sections["frame_gap_velocity"] = frame_gap_table(results)
    for name, text in sections.items():
        (tables / f"{name}.md").write_text(text)
        print(f"\n## {name}\n{text}")
    results_frame(results).to_csv(tables / "all_metrics.csv", index=False)

    plot_shift_bars(results, plots_dir / "median_position_shift.png")
    print("\n".join(checks(results)))
    print(f"\nTotal runtime: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
