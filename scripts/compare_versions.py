"""Before/after comparison of the pixel-to-world converter (1.x at 41f28c0 versus the importable 2.0.0).

Usage:
    python scripts/compare_versions.py --before <worktree of 41f28c0> --out <dir> [--data <sample folder>]
        [--plots-dir <dir>]

"Before" runs in a subprocess with the old checkout first on ``sys.path`` (both versions share the package name),
"new" is the package importable in this interpreter. The 1.x output columns are mapped as described in the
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
from dataclasses import dataclass
from pathlib import Path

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

SAMPLE_DATA_ENV = "PTW_SAMPLE_DATA"
DEFAULT_RELATIVE_TO_REPO = Path("..") / "01-Marlin-Tracking" / "matt-data" / "Moderndataset_stat_mob"
TRACK_FILE_PATTERN = "{flight}_frame00000--0001_dtc_converted{flight}_frame00000--0001_predictions.csv"
TRACK_COLUMNS = ["id", "x", "y", "frame", "label"]
KEY_COLUMNS = ["frame", "target_id"]
GIMBAL_PITCH_COLUMN = "gimbalPitchRaw"
GIMBAL_RAW_PER_DEGREE = 10.0
NADIR_PITCH_DEG = -90.0
NADIR_PITCH_TOLERANCE_DEG = 1.0
INPUT_DIFF_TOLERANCE = 1e-6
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
OLD_RUNNER = """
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


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    width: int
    height: int
    num_frames: int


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


@dataclass(frozen=True)
class FlightResult:
    flight: str
    pitch_deg: float
    straight_down: bool
    rows_new: int
    vs_old: BaselineComparison
    vs_delivered: BaselineComparison
    input_difference: InputDifference
    seconds_old: float
    seconds_new: float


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
    """Corrected tracks with one label per id (most frequent non-blank label, blank if none)."""
    raw = pd.read_csv(path)
    majority = raw.dropna(subset=["label"]).groupby("id")["label"].agg(lambda labels: labels.value_counts().index[0])
    tracks = raw[["id", "x", "y", "frame"]].copy()
    tracks["label"] = raw["id"].map(majority)
    return tracks[TRACK_COLUMNS]


# ---------------------------------------------------------------------------
# Running the old version
# ---------------------------------------------------------------------------


def run_old(before_root: Path, tracks: pd.DataFrame, log_path: Path, meta: VideoMeta) -> tuple[pd.DataFrame, Path]:
    """Run the 1.x converter in a subprocess; returns its output and the package file it actually imported."""
    with tempfile.TemporaryDirectory() as tmp:
        tracks_path = Path(tmp) / "tracks.csv"
        out_path = Path(tmp) / "old_out.csv"
        tracks.to_csv(tracks_path, index=False)
        meta_json = json.dumps(
            {"fps": meta.fps, "width": meta.width, "height": meta.height, "num_frames": meta.num_frames}
        )
        command = [sys.executable, "-I", "-c", OLD_RUNNER, str(before_root), str(tracks_path), str(log_path),
                   meta_json, str(out_path)]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise ComparisonError(f"Old converter failed (exit {completed.returncode}):\n{completed.stderr}")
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


def match_rows(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Inner join on (frame, target_id) with suffixes ``_old`` / ``_new``; also the unmatched row counts."""
    for name, frame in (("left", old), ("right", new)):
        if frame.duplicated(KEY_COLUMNS).any():
            raise ComparisonError(f"Duplicate (frame, target_id) keys in the {name} table")
    joined = old.merge(new, on=KEY_COLUMNS, how="outer", suffixes=("_old", "_new"), indicator=True)
    matched = joined[joined["_merge"] == "both"].drop(columns="_merge").reset_index(drop=True)
    return matched, int((joined["_merge"] == "left_only").sum()), int((joined["_merge"] == "right_only").sum())


def compare_to_new(old: pd.DataFrame, new: pd.DataFrame) -> BaselineComparison:
    """Both views of D13 between an old-convention table and the new one."""
    m, only_old, only_new = match_rows(old, new)

    def col(name: str, side: str) -> np.ndarray:
        return m[f"{name}_{side}"].to_numpy(dtype=np.float64)

    def median_abs_change(name: str) -> float:
        return float(np.median(np.abs(col(name, "new") - col(name, "old"))))

    by_name = ByNameView(
        pos_x_m=median_abs_change("avg_pos_x"),
        pos_y_m=median_abs_change("avg_pos_y"),
        vel_x_mps=median_abs_change("avg_vel_x"),
        vel_y_mps=median_abs_change("avg_vel_y"),
        angle_deg=float(np.median(np.abs(wrap_degrees(col("angle", "new") - col("angle", "old"))))),
    )
    # Old columns: avg_pos_y = East, avg_pos_x = North (likewise velocities); old angle is a compass bearing.
    shift = np.hypot(
        col("avg_pos_x", "new") - col("avg_pos_y", "old"), col("avg_pos_y", "new") - col("avg_pos_x", "old")
    )
    dvel = np.hypot(
        col("avg_vel_x", "new") - col("avg_vel_y", "old"), col("avg_vel_y", "new") - col("avg_vel_x", "old")
    )
    heading = np.abs(wrap_degrees(col("angle", "new") - (QUARTER_CIRCLE_DEG - col("angle", "old"))))
    return BaselineComparison(
        matched_rows=len(m),
        only_in_old=only_old,
        only_in_new=only_new,
        by_name=by_name,
        physical=PhysicalView(spread(shift), spread(dvel), spread(heading)),
    )


def input_difference(delivered: pd.DataFrame, old: pd.DataFrame) -> InputDifference:
    """Count rows only in one output and rows whose numeric columns differ beyond the tolerance."""
    m, only_delivered, only_old = match_rows(delivered, old)
    numeric = [
        c
        for c in delivered.columns
        if c not in KEY_COLUMNS and pd.api.types.is_numeric_dtype(delivered[c]) and c in old.columns
    ]
    differing = np.zeros(len(m), dtype=bool)
    for c in numeric:
        difference = m[f"{c}_new"].to_numpy(dtype=np.float64) - m[f"{c}_old"].to_numpy(dtype=np.float64)
        differing |= np.abs(difference) > INPUT_DIFF_TOLERANCE
    return InputDifference(len(delivered), len(old), only_delivered, only_old, int(differing.sum()))


def to_preferred_format(world: pd.DataFrame) -> pd.DataFrame:
    """MarlinTracking's preferred layout: FRAME_IDX, then X_<id>_<label>, Y_<id>_<label> per target by id."""
    frames = np.arange(int(world["frame"].max()) + 1)
    columns: dict[str, np.ndarray] = {"FRAME_IDX": frames}
    for target_id in sorted(world["target_id"].unique()):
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


def by_name_table(results: list[FlightResult], baseline: str) -> str:
    headers = ["Flight", "Camera pitch (deg)", "Rows compared", "`avg_pos_x` (m)", "`avg_pos_y` (m)",
               "`avg_vel_x` (m/s)", "`avg_vel_y` (m/s)", "`angle` (deg)"]
    rows = []
    for r in results:
        c: BaselineComparison = getattr(r, baseline)
        b = c.by_name
        rows.append([r.flight, f"{r.pitch_deg:.0f}", f"{c.matched_rows:,}", _f(b.pos_x_m), _f(b.pos_y_m),
                     _f(b.vel_x_mps), _f(b.vel_y_mps), _f(b.angle_deg, 1)])
    return markdown_table(headers, rows)


def physical_table(results: list[FlightResult], baseline: str) -> str:
    headers = ["Flight", "Camera pitch (deg)", "Position shift, median (m)", "95th percentile (m)", "Largest (m)",
               "Velocity change, median (m/s)", "95th percentile (m/s)", "Heading change, median (deg)",
               "95th percentile (deg)"]
    rows = []
    for r in results:
        p = getattr(r, baseline).physical
        rows.append([r.flight, f"{r.pitch_deg:.0f}", _f(p.position_m.median), _f(p.position_m.p95),
                     _f(p.position_m.maximum), _f(p.velocity_mps.median), _f(p.velocity_mps.p95),
                     _f(p.heading_deg.median, 1), _f(p.heading_deg.p95, 1)])
    return markdown_table(headers, rows)


def unmatched_table(results: list[FlightResult]) -> str:
    headers = ["Flight", "Rows in 2.0.0", "Rows only in 1.x re-run", "Rows only in 2.0.0 (vs re-run)",
               "Rows only in delivered file", "Rows only in 2.0.0 (vs delivered)"]
    rows = [[r.flight, f"{r.rows_new:,}", f"{r.vs_old.only_in_old:,}", f"{r.vs_old.only_in_new:,}",
             f"{r.vs_delivered.only_in_old:,}", f"{r.vs_delivered.only_in_new:,}"] for r in results]
    return markdown_table(headers, rows)


def input_difference_table(results: list[FlightResult]) -> str:
    headers = ["Flight", "Rows in delivered file", "Rows in 1.x re-run", "Rows only in delivered",
               "Rows only in re-run", f"Rows differing by more than {INPUT_DIFF_TOLERANCE:g}"]
    rows = []
    for r in results:
        d = r.input_difference
        rows.append([r.flight, f"{d.delivered_rows:,}", f"{d.old_rows:,}", f"{d.only_in_delivered:,}",
                     f"{d.only_in_old:,}", f"{d.differing_rows:,}"])
    return markdown_table(headers, rows)


def results_frame(results: list[FlightResult]) -> pd.DataFrame:
    """Every metric of every flight and baseline as one flat table."""
    records = []
    for r in results:
        for baseline in ("vs_old", "vs_delivered"):
            c: BaselineComparison = getattr(r, baseline)
            records.append({
                "flight": r.flight, "baseline": baseline, "pitch_deg": r.pitch_deg,
                "matched_rows": c.matched_rows, "only_in_old": c.only_in_old, "only_in_new": c.only_in_new,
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
    for index, target_id in enumerate(sorted(new["target_id"].unique())):
        o = old[old["target_id"] == target_id]
        n = new[new["target_id"] == target_id]
        old_label, new_label = ("old (1.x)", "new (2.0.0)") if index == 0 else (None, None)
        ax.plot(o["avg_pos_y"], o["avg_pos_x"], "--", color=COLOR_OLD, lw=1.2, label=old_label)
        ax.plot(n["avg_pos_x"], n["avg_pos_y"], "-", color=COLOR_NEW, lw=1.2, label=new_label)
        ax.plot(o["avg_pos_y"].iloc[0], o["avg_pos_x"].iloc[0], "o", color=COLOR_OLD, ms=4)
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


def process_flight(
    flight: str, data_dir: Path, before_root: Path, out_dir: Path, plots_dir: Path, old_dir: Path
) -> FlightResult:
    """Convert one flight with both versions, compare, and write its outputs."""
    log_path = data_dir / "corrected_flight_logs" / f"{flight}.csv"
    tracks = read_tracks(data_dir / "corrected_combined_predictions" / TRACK_FILE_PATTERN.format(flight=flight))
    meta = read_video_meta(data_dir / "video_clips" / f"{flight}.MOV")
    log = pd.read_csv(log_path)
    pitch = float(np.median(log[GIMBAL_PITCH_COLUMN]) / GIMBAL_RAW_PER_DEGREE)

    start = time.perf_counter()
    old, imported_old = run_old(before_root, tracks, log_path, meta)
    seconds_old = time.perf_counter() - start
    if imported_old.parent != old_dir:
        raise ComparisonError(f"Old runner imported {imported_old}, expected a package under {old_dir}")

    start = time.perf_counter()
    new = convert_pixel_to_world(tracks, log, meta.fps, meta.width, meta.height, meta.num_frames)
    seconds_new = time.perf_counter() - start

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
        seconds_old=seconds_old,
        seconds_new=seconds_new,
    )


def checks(results: list[FlightResult]) -> list[str]:
    """Acceptance-check lines (straight-down flights, physical and by-name views); informational, not fatal."""
    lines = []
    for r in results:
        for baseline in ("vs_old", "vs_delivered"):
            c: BaselineComparison = getattr(r, baseline)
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
    parser.add_argument("--out", type=Path, required=True, help="output folder (outside the repo)")
    parser.add_argument("--data", type=Path, default=None, help="sample-data folder (default: see D10)")
    parser.add_argument("--plots-dir", type=Path, default=None, help="PNG folder (default: <out>/plots)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    started = time.perf_counter()
    before_root = args.before.resolve()
    old_dir = (before_root / "pixel_to_world_converter").resolve()
    new_dir = Path(pixel_to_world_converter.__file__).resolve().parent
    print(f"before package: {old_dir}")
    print(f"new package:    {new_dir}")
    if not (old_dir / "__init__.py").is_file():
        raise ComparisonError(f"--before {before_root} has no pixel_to_world_converter package")
    if old_dir == new_dir:
        raise ComparisonError(f"Before and new are the same package directory ({new_dir}); refusing to run")

    data_dir = resolve_data_dir(args.data)
    out_dir = args.out.resolve()
    plots_dir = (args.plots_dir or out_dir / "plots").resolve()
    for sub in ("world_coordinates", "preferred_format", "tables"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    print(f"data:  {data_dir}\nout:   {out_dir}\nplots: {plots_dir}")

    results: list[FlightResult] = []
    for flight in list_flights(data_dir):
        result = process_flight(flight, data_dir, before_root, out_dir, plots_dir, old_dir)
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
    for name, text in sections.items():
        (tables / f"{name}.md").write_text(text)
        print(f"\n## {name}\n{text}")
    results_frame(results).to_csv(tables / "all_metrics.csv", index=False)

    plot_shift_bars(results, plots_dir / "median_position_shift.png")
    print("\n".join(checks(results)))
    print(f"\nTotal runtime: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
