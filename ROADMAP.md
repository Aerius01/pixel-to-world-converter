# WF Roadmap: One World Frame

Load the `orchestrate` skill before any implementation work. The user names the phase to run.

**Roadmap ID:** `WF`

## Goal

Make `pixel_to_world_converter` use one explicit East-North-Up (ENU) world frame from input to output, fix the camera model so tilted footage projects correctly, release it as 2.0.0 with a before/after report for the scientists, and update MarlinTracking (`~/Desktop/01-Marlin-Tracking/MarlinTracking`) to the new release.

### Problems found (investigation, 2026-12-04)

Verified in the code and against the 14 sample flights in `../01-Marlin-Tracking/matt-data/Moderndataset_stat_mob/`:

1. **Mislabelled frame.** `get_pose_gps` returns `[north, east, -up]` and everything downstream works in that order, while the README, `schema.py` and comments say ENU. Output `avg_pos_x` / `avg_vel_x` are North, `avg_pos_y` / `avg_vel_y` East; `angle = atan2(East, North)` is a compass bearing, documented as "0 = East, 90 = North". `build_frame_homographies` returns (North, East) too.
2. **Velocity signs.** `pipeline.py` (two copies, lines ~131 and ~372) maps the log's NED velocity as `[-velocityX, velocityY, -velocityZ]` into a `[N, E, D]` state; correct for that state is `[vX, vY, vZ]`. Logs confirm `velocityX` = +North (corr 0.75-0.99 with GPS-derived north speed, slope ~1.0), `velocityY` = +East, `velocityZ` = +Down. Effect on the samples: camera position error up to ~1.5 m (median 0.1-0.4 m) on moving flights; fixing it lowers the error on all 11 straight-down flights checked.
3. **Tilted camera.** The rotation (`extrinsics.py`: `Rot.from_euler('xyz', [roll, pitch + 90, -yaw])`, then `R.T` plus a hand-made axis swap in `pixel_to_world.py` and `homography.py`) is right only at pitch -90. Against an independent DJI gimbal model, at pitch -76 the image centre lands ~5 m behind the drone instead of ~5 m ahead, and the tilt direction ignores yaw (pitch -60, yaw 45: 21 m off). Gimbal roll is treated as a sideways tilt. BB64 (pitch -76) is the only sample flight affected.
4. **Root cause.** No single explicit frame: positions NED-like, labels ENU, velocities half-swapped, rotation tuned by offsets until nadir looked right. The pose code is copy-pasted between `convert_pixel_to_world` and `build_frame_homographies`; `get_velocity_enu` is dead code with the same wrong mapping.

Sample logs (all 14): gimbal roll exactly 0.0; gimbal pitch -90 except BB64 at -76; gimbal yaw follows drone yaw within 1-2 degrees (BB42: ~25 degrees apart), so gimbal yaw is an absolute heading.

MarlinTracking at `bb460dc` (`david-rework`) passes the flight log to the converter unchanged; `trajectory_video.py:61-69` compensates for the swap (feeds `avg_pos_y` as East); `preferred_format.py` writes `X_` = `avg_pos_x` (North today); outline WKT from the homographies is (North, East) and `orientation_deg` is measured clockwise from North although documented as counterclockwise from East. Conversion reruns only when the flight log changes, so stale outputs survive a converter upgrade.

## Decisions

| # | Decision | Reason |
|---|---|---|
| D1 | One world frame, ENU, end to end. Origin: first log row's latitude/longitude at altitude 0 (sea level). Positions from `pymap3d.geodetic2enu` as `[east, north, up]`; camera z = `altitude(m)`; sea plane z = 0. | Removes the hidden swap rather than patching it at the output. |
| D2 | Log velocity to ENU: `[velocityY, velocityX, -velocityZ]`. | Verified against GPS-derived velocities on all sample logs (see Problems 2). |
| D3 | Camera rotation built explicitly from DJI gimbal angles: yaw clockwise from North, pitch 0 = horizon and -90 = straight down, roll about the camera's forward axis; applied as intrinsic Z-Y-X (yaw, then pitch, then roll) into NED, then NED to ENU. Camera optical frame: x = image right, y = image down, z = optical axis; at pitch 0 optical axis = gimbal forward, image right = gimbal right, image down = gimbal down. No pitch offset constant, no yaw negation, no ad hoc axis swap. | Textbook construction; each step a fixed, checkable matrix. Roll is handled correctly for free (at pitch -90 it spins the image like yaw). |
| D4 | Output columns keep their names; `avg_pos_x` / `avg_vel_x` = East, `avg_pos_y` / `avg_vel_y` = North; `angle` maths style: `atan2(north, east)` in degrees, 0 = East, 90 = North, counterclockwise. Homographies map pixels to (East, North). | User decision; matches the README and MarlinTracking's `orientation_deg`. |
| D5 | One shared pose function used by both `convert_pixel_to_world` and `build_frame_homographies`; `get_velocity_enu` deleted. | The duplication carried the bug twice. |
| D6 | A pixel whose ray does not hit the sea in front of the camera (ray parallel to the sea or pointing above the horizon) raises `ProjectionError(PixelToWorldError)` naming the frame and pixel. The current fallback (camera altitude as scale) is removed. | No silent fallback (user's global rule); never happens on downward footage. |
| D7 | Scope: frame, rotation, velocity mapping, pose deduplication only. Kalman noise matrices, terrain, the 60-frame velocity averaging and the 10 m/s clamp stay as they are (grill round 1). | Keeps before/after differences attributable to the fix. |
| D8 | Release: after Phase 2 and the user's approval, push the converter's `main` to GitHub (`Aerius01/pixel-to-world-converter`), version 2.0.0, no tag; MarlinTracking pins the pushed commit hash. The push needs the user's go-ahead at that moment. | Grill round 1; tag dropped by the user in Phase 2 (a plain push with an exact pin is enough). |
| D9 | MarlinTracking records the installed converter version (`importlib.metadata.version("pixel-to-world-converter")`) in each video's `settings.yaml` and reruns conversion when it differs; a record without the field counts as outdated. | Existing wrong outputs are redone automatically on the next notebook run. |
| D10 | Converter tests: pytest, real data where it is cheap. Tests needing the sample data are marked `data` and fail with a clear message when the data folder is missing (no skip). Data folder: env var `PTW_SAMPLE_DATA`, default `<main checkout>/../01-Marlin-Tracking/matt-data/Moderndataset_stat_mob`, main checkout found via `git rev-parse --git-common-dir` so worktrees resolve it too. Research data never enters the repo. | Grill round 1 (decided with Jev). |
| D11 | **Dropped in Phase 2 (user, out of scope; see `TODO.md`).** Real-video validation: sea-surface optical flow projected to the ground must stay nearly still; the D3 convention must beat its plausible alternatives (yaw sign flipped, image rotated 180 degrees, velocity sign variants) on the same frames. | Synthetic tests only prove the code matches our convention, not that DJI's angles mean what we assume (grill round 1, decided with Jev). |
| D12 | Before/after comparison on the 14 flights' human-corrected tracks against (a) the converter at `41f28c0` on the same inputs and (b) the February 2026 outputs the scientists hold (`processed_tracks/`). Input differences are reported separately from converter differences. | User request plus grill round 2. |
| D13 | The comparison reports two views per flight: (1) by column name, what a script reading `avg_pos_x`, `avg_pos_y`, `angle`, ... sees; (2) physical change after mapping old columns to East/North (old `avg_pos_y` = East, old `avg_pos_x` = North, old velocities likewise, old angle in maths style = `90 - old_angle`, wrapped to (-180, 180]): position shift median / 95th percentile / max, velocity change, heading change. | Answers "do my scripts break" and "how wrong were the old positions". |
| D14 | Comparison deliverable: script `scripts/compare_versions.py` committed; summary `reports/2.0.0-comparison.md` with PNG plots in `reports/2.0.0-comparison/`, committed (the user sends it to the scientists; no web page). Full per-flight CSV tables and corrected outputs go to an output folder outside the repo. | Grill rounds 2 and 3. |
| D15 | The comparison also writes, per flight, the new world-trajectory CSV and preferred-format CSV in the same layout as `processed_tracks/` (`world_coordinates/<flight>_world_trajectory.csv`, `preferred_format/<flight>_preferred_format.csv`) into its output folder, ready to send with the report. | Grill round 3. |
| D16 | The roadmap lives only in this repo. MarlinTracking gets no pointer; its commits follow the naming (`[WF 3.x] ...`) and say the change comes from pixel-to-world-converter 2.0.0. | User decision (grill round 2). |
| D17 | `CLAUDE.md` in this repo is never committed (personal); it is listed in `.git/info/exclude`. The orchestrator updates it locally at phase end; workers never edit it. The README edit in the working tree is committed as is in Phase 0. | User decision (grill round 1). |
| D18 | `requires-python >= 3.10` (MarlinTracking's env is 3.10.13: no 3.11+ syntax). Lint: `ruff`, rules `E,F,W,I,UP,B`, line length 120, target `py310` (same as MarlinTracking); black/flake8 dropped from the `dev` extra. `__version__` comes from `importlib.metadata`. | Modern tooling, one consumer env to stay compatible with. |

## Project constraints and facts

- **Repo:** `~/Desktop/13-gps-converter`, branch `main`, remote `origin` = `git@github.com:Aerius01/pixel-to-world-converter.git` (owned by the user). Never push without the user's go-ahead. Base commit before Phase 0: `41f28c0`.
- **Package layout (at `41f28c0`):** `converter.py` (`convert`, `compute_homographies`, file/video validation), `pipeline.py` (`convert_pixel_to_world`, `build_frame_homographies`; stages: sensor alignment, Kalman, RTS, extrinsics, projection), `preprocessing/sensor_alignment.py`, `pose_estimation/{kalman,smoother,extrinsics}.py`, `projection/{pixel_to_world,trajectory,homography}.py`, `schema.py`, `validation.py`, `config.py`, `errors.py`. No tests.
- **Public API, signatures unchanged by this roadmap:** `convert(image_tracks_path, drone_log_path, video_path, output_path, verbose=True) -> DataFrame`; `compute_homographies(drone_log_path, video_path, ground_z=0.0) -> ndarray (n, 3, 3)`; `convert_pixel_to_world(image_tracks_df, sensor_data_df, video_fps, video_width, video_height, video_num_frames) -> DataFrame`; `build_frame_homographies(sensor_data_df, video_fps, video_width, video_height, video_num_frames, ground_z=0.0) -> ndarray (n, 3, 3)`; `project_bbox(cx, cy, w, h, H) -> ndarray (4, 2)`; exceptions `PixelToWorldError` (base), `ValidationError`, `VideoError`, `DataLoadError`, plus new `ProjectionError` (D6).
- **Gimbal input:** `gimbalPitchRaw`, `gimbalRollRaw`, `gimbalYawRaw` are tenths of a degree (`CONVERSION_FACTOR = 10.0`). `altitude(m)` is height above the take-off point (boat, so about sea level); the converter treats it as height above the sea.
- **Environments:**
  - Development: conda env `gps-converter-env`, `/home/david-james/miniconda3/envs/gps-converter-env/bin/python` (Python 3.11.14, numpy 2.4, pandas 3.0, scipy 1.17, pymap3d 3.2, opencv 4.13). Phase 0 installs the converter editable with the `dev` extra there. Call by absolute path, never `conda run`.
  - Consumer: `/home/david-james/miniconda3/envs/marlin-tracking/bin/python` (Python 3.10.13, numpy 1.26.4, pandas 2.2.3, pymap3d 3.1.0). Has `pixel-to-world-converter` 1.0.0 installed non-editable from the `41f28c0` pin. Run the converter tests there from the repo (or worktree) root with `python -m pytest`, which puts the cwd first on `sys.path`; check `pixel_to_world_converter.__file__` points into the checkout.
- **Commands** (from the repo or worktree root; `D=/home/david-james/miniconda3/envs/gps-converter-env/bin`, `M=/home/david-james/miniconda3/envs/marlin-tracking/bin`):
  - Lint: `timeout 120 $D/ruff check pixel_to_world_converter tests scripts`
  - Fast tests: `timeout 600 $D/python -m pytest tests -q -m "not data"`
  - Data tests: `timeout 1800 $D/python -m pytest tests -q -m data`
  - Consumer env: `timeout 1800 $M/python -m pytest tests -q`
- **Sample data** (read-only, never write there): `~/Desktop/01-Marlin-Tracking/matt-data/Moderndataset_stat_mob/`
  - `corrected_flight_logs/<flight>.csv`: 14 Litchi logs, ~10 Hz, ~20 s each (BB65_stat_s1 78 s with a gap; BB36_statmob_sm1 and BB45_stat_s1 have repeated timestamps). Row 0 = video frame 0.
  - `video_clips/<flight>.MOV` (verified with cv2, Phase 1): BB36_mob_m1 and BB42_statmob_sm1 2720x1530 @ 59.94 fps; BB45_stat_s1 3840x2160 @ 50 fps (900 frames); all others 4096x2160 @ 59.94 fps (~1190-1257 frames). Always read size/fps/frame count from the video.
  - `corrected_combined_predictions/<flight>_frame00000--0001_dtc_converted<flight>_frame00000--0001_predictions.csv`: human-corrected pixel tracks, columns `filename,frame,id,label,score,x,y,angle`.
  - `processed_tracks/{world_coordinates,preferred_format,trajectory_plots}/`: February 2026 outputs delivered to the scientists (world CSV columns as today's converter output). `processed_tracks_inhouse/` is an older vendored-converter set (extra `vel_pixel_pos_*` columns); not a comparison baseline.
  - Flights: BB36_mob_m1, BB36_statmob_sm1, BB42_statmob_sm1, BB45_stat_s1, BB58_mob_m1, BB58_stat_s1, BB58_stat_s2, BB64_mob_m1 (pitch -76), BB65_mob_m1, BB65_mob_m2, BB65_mob_m3, BB65_stat_s1, BB69_stat_s1, BB69_stat_s2.
- **Investigation scripts** (session scratchpad, may be gone): `velcheck.py` (log velocity vs GPS), `kfcheck.py` (pipeline with current vs corrected velocity signs), `rotcheck.py` (converter projection vs independent DJI model). Their method is described in Problems above.
- **Code style:** `~/.claude/CLAUDE.md`. Strict typing, frozen dataclasses for structured values, pure functions, specific exceptions with context, no em dashes, short docstrings.

## Interfaces (Phase 1 contract)

WP 1.1 creates `pixel_to_world_converter/geometry.py`; WP 1.2 writes tests against it in parallel. Names and semantics are fixed here; a worker who finds them unworkable stops and reports.

```python
@dataclass(frozen=True)
class GimbalAngles:
    roll_deg: float   # DJI degrees (raw / CONVERSION_FACTOR)
    pitch_deg: float  # 0 = horizon, -90 = straight down
    yaw_deg: float    # clockwise from North

def camera_to_world_rotation(angles: GimbalAngles) -> NDArray[np.float64]:
    """3x3 matrix mapping camera optical-frame vectors (x right, y down, z optical axis) to ENU (D3)."""

def intrinsic_matrix(video_width: int, video_height: int) -> NDArray[np.float64]:
    """3x3 K from FOCAL_LENGTH and SENSOR_WIDTH (square pixels, principal point at the image centre)."""

def pixel_to_ground(pixel: NDArray[np.float64], camera_position: NDArray[np.float64],
                    rotation: NDArray[np.float64], k_inv: NDArray[np.float64],
                    ground_z: float = 0.0) -> NDArray[np.float64]:
    """ENU point (3,) where the ray through pixel (u, v) meets z = ground_z; ProjectionError if it does not (D6)."""

def ground_homography(camera_position: NDArray[np.float64], rotation: NDArray[np.float64],
                      k_inv: NDArray[np.float64], ground_z: float = 0.0) -> NDArray[np.float64]:
    """3x3 H with [E, N, w] = H @ [u, v, 1]; agrees with pixel_to_ground wherever that is defined."""

@dataclass(frozen=True)
class CameraPoses:
    positions: NDArray[np.float64]  # (n_frames, 3) ENU metres, RTS-smoothed
    rotations: NDArray[np.float64]  # (n_frames, 3, 3) camera_to_world_rotation per frame

def estimate_camera_poses(sensor_data_df: pd.DataFrame, video_fps: float,
                          video_num_frames: int) -> CameraPoses:
    """Stages 1-4 (alignment, Kalman, RTS, rotations) shared by both pipeline functions (D5)."""
```

## Phases

### Phase 0: Baseline (orchestrator only, no workers)

1. Add `CLAUDE.md` to `.git/info/exclude` (D17). Commit the working-tree `README.md` as is: `[WF 0] Commit README rewrite`.
2. Create `.claude/settings.local.json` with `{"worktree": {"baseRef": "head"}}`; make sure `.claude/` is ignored (add `.claude/` to `.gitignore` if not). Check where worktrees are created and whether sessions there still load the untracked `CLAUDE.md`; if not, note it as a carry-over (briefs then carry the relevant rules).
3. Install into `gps-converter-env`: `pip install -e ".[dev]"` after adding `pytest` and `ruff` to the `dev` extra (WP 1.3 finalises `pyproject.toml`). Verify import and `ruff --version`.
4. Commit this roadmap: `[WF 0] Add roadmap`. Record Phase 0 outcome and the Phase 1 base commit.

### Phase 1: One frame (three WPs, two waves)

Branch `wf-1-frame` off `main` after Phase 0.

Grill (Phase 1, 2026-12-04; all accepted as recommended):

- G1: `intrinsic_matrix`: `fx = fy = FOCAL_LENGTH * video_width / SENSOR_WIDTH`, principal point `(video_width / 2, video_height / 2)` (as 1.x).
- G2: camera height not above `ground_z` (`camera_position[2] - ground_z <= 0`): both `pixel_to_ground` and `ground_homography` raise `ProjectionError` with the height in the message (pipeline adds the frame).
- G3: `prepare_pixel_tracks` keeps rounding track pixels to integers (D7).
- G4: `estimate_camera_poses` and `CameraPoses` live in `geometry.py`.
- G5: `tests/test_pipeline.py` imports only the public package API (`pixel_to_world_converter.<name>`), so it runs on the old base.
- G6: a `ProjectionError` in `convert_pixel_to_world` aborts the conversion (D6), it does not drop the detection.

#### WP 1.1: ENU frame and camera model

- **Model:** Opus. **Wave:** 1.
- **Owns:** everything under `pixel_to_world_converter/` except `__init__.py`'s version line handling in WP 1.3 (1.1 may edit `__init__.py` exports). New file `geometry.py`.
- **Scope:** implement D1-D6 and the Interfaces contract. `geometry.py` holds the contract functions. `pipeline.py`: both public functions call `estimate_camera_poses`; projection via `pixel_to_ground` / `ground_homography`; trajectory records per D4. Delete `get_velocity_enu`, `GIMBAL_PITCH_OFFSET`, the axis-swap matrices, the parallel-ray fallback and the unused legacy constants in `config.py` (`DEFAULT_IMG_*`, `OCEAN_*`, `DBL_MAX`, `STD_DEV`, `EARTH_RADIUS_M` if unused). `extrinsics.py` / `pixel_to_world.py` / `homography.py` are folded into `geometry.py` or reduced to what still has a caller; `project_bbox` stays public. Add `ProjectionError` to `errors.py` and export it. Docstrings and comments in owned files describe ENU truthfully. Kalman/RTS internals unchanged except the state being ENU (D7).
- **Must pass:**
  - `$D/python -c "import pixel_to_world_converter as p; print(p.ProjectionError)"` succeeds.
  - Straight-down sanity on a real log (script in the worker's scratch dir, output in the report): `convert_pixel_to_world` with a centre-pixel track on `BB58_mob_m1` gives `avg_pos_x/avg_pos_y` within 0.5 m (median) of the drone's own ENU east/north per frame.
  - Tilt sanity: synthetic hover at 20 m, pitch -76, yaw 0 puts the image centre ~5 m North; yaw 90 ~5 m East.
  - `grep -rn "GIMBAL_PITCH_OFFSET\|get_velocity_enu" pixel_to_world_converter` is empty.
  - Lint clean on owned files.

#### WP 1.2: Test suite

- **Model:** Opus. **Wave:** 1.
- **Owns:** `tests/` (new), `pyproject.toml` (only `[tool.pytest.ini_options]`: `testpaths`, marker `data`).
- **Scope:** first test suite, written from D1-D6 and the Interfaces contract, not from WP 1.1's code (it runs in parallel; independence is the point). Its own reference camera model (scipy `Rotation.from_euler("ZYX", [yaw, pitch, roll])` into NED, optical-to-gimbal axis map per D3, NED to ENU) used only by tests. Tests:
  - Geometry (`tests/test_geometry.py`): round trip ground point -> reference pixel -> `pixel_to_ground` across pitch {-90, -80, -60, -30}, yaw {0, 45, 90, 180, -135}, roll {0, 5}; `ground_homography` agrees with `pixel_to_ground` on a pixel grid; `ProjectionError` for a ray above the horizon; `camera_to_world_rotation` is orthonormal with det +1.
  - Public API (`tests/test_pipeline.py`): synthetic logs (constant hover; straight-line flight north, then east, at 4 m/s; climb) through `convert_pixel_to_world` and `build_frame_homographies`: positions in ENU, `angle` maths style for a target moving North (~90), homographies consistent with trajectory positions, velocity signs (a drone flying North with the log's `velocityX > 0` gives no lag error beyond 0.3 m).
  - Data (`tests/test_sample_logs.py`, marker `data`, fixture per D10): logged velocities map per D2 (correlation > 0.7 with GPS-derived ENU velocity on moving flights); straight-down image centre within 0.5 m median of drone GPS on every nadir flight whose timestamps increase strictly.
  - `tests/conftest.py`: the data-folder fixture (D10), failing with the resolved path in the message when missing.
- **Must pass:** `$D/python -m pytest tests --collect-only -q` collects without error once WP 1.1 is on the base (on the old base, `test_geometry.py` fails on import, expected); on the old base `test_pipeline.py` tests for ENU order, tilt and velocity fail and the hover nadir tests pass (report the list); lint clean on `tests/`.

#### WP 1.3: Packaging and docs

- **Model:** Sonnet. **Wave:** 2.
- **Uses:** WP 1.1 and 1.2 on the phase head.
- **Owns:** `pyproject.toml`, `README.md`, `pixel_to_world_converter/__init__.py` (version line only), `pixel_to_world_converter/schema.py` docstrings, plus lint fixes in any file ruff flags.
- **Scope:** D18 (version `2.0.0`, `requires-python >=3.10`, classifiers 3.10-3.12, `dev` = `pytest`, `ruff`; `[tool.ruff]` per D18; `__version__` from `importlib.metadata`). README: frame section states ENU (x = East, y = North, z = Up, origin first log row at sea level), `angle` maths style, `ProjectionError`, gimbal convention (D3), removal of the pitch offset; a short "Changes in 2.0.0" section (axis meaning, angle convention, velocity fix, tilt fix) pointing to `reports/2.0.0-comparison.md` (written in Phase 2). `schema.py` docstrings per D4.
- **Must pass:** lint command clean on `pixel_to_world_converter tests`; fast tests green in both envs; `$D/python -c "import pixel_to_world_converter as p; assert p.__version__ == '2.0.0'"`.

Phase 1 gate: lint clean; fast and data tests green in `gps-converter-env`; full suite green in `marlin-tracking`.

### Phase 2: Before/after report and frame-gap velocity fix (three WPs, three waves; WP 2.1 dropped)

Branch `wf-2-validation` off `main` after the Phase 1 merge.

Baseline (verified 2026-12-04 at `554986e`): lint clean; 210 fast + 2 data tests green in `gps-converter-env`, 212 in `marlin-tracking`. `41f28c0` imports and runs from a detached worktree in the session scratchpad in both envs (BB58_mob_m1: 15,658 rows, 0.4 s; first rows equal `processed_tracks/world_coordinates`). `matplotlib` is installed in both envs (3.10.8 / 3.10.3) but is not a package dependency (scripts only); `cv2` 4.13 / 4.11. MarlinTracking's preferred format (`marlin_pipeline/conversion/preferred_format.py:world_to_preferred`): columns `FRAME_IDX` over frames `0..max(frame)`, then per target sorted by id `X_<id>_<label>`, `Y_<id>_<label>` = `avg_pos_x`, `avg_pos_y` (NaN where absent); scripts reimplement it (marlin_pipeline is not importable here). Sample tracks: per target frames strictly increase (no duplicates, no reversals), 694 of 157,364 steps skip frames.

Grill (Phase 2, 2026-12-04; all accepted as recommended):

- G7: the report's main tables compare old with **final** 2.0.0 (including the frame-gap velocity fix); a separate short section quantifies the velocity fix alone (coordinate-fix-only vs final: affected rows per flight, size of the velocity/heading change there).
- G8: the corrected CSVs for the scientists (D15) come from final 2.0.0, so the comparison reruns after WP 2.3 (WP 2.4).
- G9: comparison output folder (final run): `~/Desktop/01-Marlin-Tracking/matt-data/processed_tracks_2.0.0/` with `world_coordinates/`, `preferred_format/`, `tables/`. Wave-1 runs write to the worker's scratch dir.
- Orchestrator decisions (shown, no objection): three waves (2.1 + 2.2; 2.3; 2.4); WP 2.2 stays Sonnet with stronger checks (Jev flagged hidden-bug risk); the optical-flow test imports the script by file path and has a runtime bound; WP 2.3 is Sonnet with bitwise checks; a target whose frames do not strictly increase raises `DataLoadError` (a zero or negative frame gap has no velocity; never happens in the samples).
- G10 (user, after WP 2.1's stop report): optical-flow validation (D11, WP 2.1) is out of scope; its findings and the open camera-scale question go to `TODO.md`. No `v2.0.0` tag: a plain push of `main`, MarlinTracking pins the commit hash (D8). Version stays 2.0.0, so D9 still triggers reconversion.

#### WP 2.1: Optical-flow validation (DROPPED)

Dropped by the user after the worker's stop report (2026-12-04): out of scope for the coordinate fix. Findings and the open camera-scale question are in `TODO.md`; nothing committed.


- **Model:** Opus. **Wave:** 1.
- **Owns:** `scripts/validate_optical_flow.py`, `tests/test_optical_flow.py` (marker `data`).
- **Scope:** D11. For each of BB58_mob_m1, BB64_mob_m1 (tilted), BB65_mob_m2 and one hovering flight (BB69_stat_s1): sample frame pairs (stride a few frames, a few hundred pairs max to bound runtime), track sea-surface features (`cv2.goodFeaturesToTrack` + `calcOpticalFlowPyrLK`, excluding a margin around tracked fish from `corrected_combined_predictions`), project both ends with `build_frame_homographies`, and report the median ground velocity of the sea surface next to the drone's speed. Repeat with the alternative conventions (yaw sign flipped, image rotated 180, north-velocity sign flipped) by perturbing the inputs (sensor table or homography inputs), not the package. Output: a table per flight and convention to stdout and a CSV in an output folder given on the command line (outside the repo). The test asserts that D3 gives the smallest residual on each moving flight and that its residual is well below the drone speed (threshold from the measured numbers, justified in the report). If the sea texture yields too few features on a flight, report it rather than loosening the method.
- **Interface:** `python scripts/validate_optical_flow.py --out <dir> [--data <sample folder>]`; the test imports the script's functions by file path (`importlib.util.spec_from_file_location`), uses the `sample_data_dir` fixture from `tests/conftest.py`, and runs a smaller sample than the script if needed.
- **Must pass:** script runs on the four flights; test green in both envs, each test run under 10 minutes (report times); lint clean. If D3 does not win, stop and report (the phase returns to Phase 1).

#### WP 2.2: Before/after comparison and report

- **Model:** Sonnet. **Wave:** 1.
- **Owns:** `scripts/compare_versions.py`, `reports/2.0.0-comparison.md`, `reports/2.0.0-comparison/` (PNGs).
- **Scope:** D12-D15. Inputs: the corrected tracks per flight (columns `id,label,x,y,frame`; one label per id = most frequent non-NaN label), logs and videos from the sample folder. "Before": the converter at `41f28c0` from a git worktree of this repo outside the repo tree (path passed on the command line), imported in a subprocess or by `sys.path` so it cannot shadow the new code. "Delivered": `processed_tracks/world_coordinates/`. Rows are matched on `(frame, target_id)`; unmatched rows and input differences (delivered vs `41f28c0` on the same tracks) are counted and reported separately. Two views per D13 for both baselines. Plots: old vs new track positions for one level moving flight and for BB64; a per-flight bar of median position shift. Writes D15 corrected outputs and full tables to the output folder; the Markdown report summarises: what changed and why (plain words for biologists), what scripts must change (column meaning, angle), per-flight table, BB64 note, and where the corrected files are.
- **Interface:** `python scripts/compare_versions.py --before <41f28c0 worktree> --out <dir> [--data <sample folder>]` (data default as D10); "new" is the package importable in the running interpreter. Every number and table in the report comes from the script's output (it writes the per-flight Markdown table and PNGs; no hand-typed figures), so WP 2.4 can regenerate it.
- **Must pass:** script runs on all 14 flights end to end (report runtime); it prints the resolved `__file__` of both the "before" and "new" packages and refuses to run if they are the same directory; report renders (relative image links resolve); physical-view shift on straight-down flights is of the order found in the investigation (median below ~0.5 m, max below ~2 m) and BB64 shows the ~10 m tilt correction, otherwise explain; the by-name view on straight-down flights shows the axis swap (median `avg_pos_x` difference of metres, not centimetres, wherever the drone is not near the origin); physical heading change on straight-down flights has a median within a few degrees (a wrong `90 - angle` mapping shows up as tens of degrees); delivered vs `41f28c0` input differences are counted (rows only in one, rows differing beyond 1e-6) and reported; lint clean.

#### WP 2.3: Frame-gap velocity fix and trajectory rewrite

- **Model:** Sonnet. **Wave:** 2.
- **Uses:** the wave-1 head (only for the base; no dependency on 2.1/2.2 code).
- **Owns:** `pixel_to_world_converter/projection/trajectory.py`, `pixel_to_world_converter/config.py`, `pixel_to_world_converter/geometry.py` (new vectorised helper only), `pixel_to_world_converter/validation.py` (frame-order check only), `pixel_to_world_converter/pipeline.py` (only if a call site changes), `tests/test_trajectory.py` (new).
- **Scope:** carry-over "Phase 1 → 2". (a) Step velocity of detection i = (position[i+1] - position[i]) / ((frame[i+1] - frame[i]) * frame time), magnitude clamped at `MAX_VELOCITY`; the last detection gets no new step (as today); trailing mean over the last `VELOCITY_BUFFER_SIZE` steps, as today, and zeros before the first step (today's behaviour for a single-detection target). (b) Pure vectorised functions `step_velocities(positions (n,2 or 3), frames (n,), time_per_frame_s) -> (n-1, 3)` and `trailing_mean(values (m,3), window) -> (m,3)` replace `create_rolling_buffer`/`compute_world_velocity`; drop `POSITION_BUFFER_SIZE` (it is 1: position = projected point). (c) Batched projection: `geometry.pixels_to_ground(pixels (n,2), camera_positions (n,3), rotations (n,3,3), k_inv, ground_z=0.0) -> (n,3)` agreeing with `pixel_to_ground` to 1e-9 and raising `ProjectionError` naming the first failing pixel (pipeline still adds target and frame, same message shape as today). (d) `validation.prepare_image_tracks` raises `DataLoadError` naming target and frames when a target's frames do not strictly increase in row order.
- **Must pass:** on all 14 sample flights (corrected tracks, logs, video metadata), compared with the wave-1 head's outputs: position columns and pixel/frame/id/label/ref columns bit-identical or within 1e-9; velocity/speed/angle within 1e-9 on every target with no frame gap; differences only on targets with gaps (report count of rows changed per flight). New tests in `tests/test_trajectory.py`: a synthetic target moving 1 m/s East that skips 5 frames gets ~1 m/s, not ~6 (fails on the wave-1 head's code, verified by the worker); `trailing_mean` equals a naive loop; `pixels_to_ground` equals `pixel_to_ground` on a grid; non-increasing frames raise `DataLoadError`. Fast and data tests green in both envs; lint clean.

#### WP 2.4: Final comparison with the velocity fix

- **Model:** Sonnet. **Wave:** 3.
- **Uses:** WP 2.2's script and report, WP 2.3's code on the phase head.
- **Owns:** `scripts/compare_versions.py`, `reports/2.0.0-comparison.md`, `reports/2.0.0-comparison/`.
- **Scope:** G7, G8. Add an option `--coordinate-fix <worktree of the wave-1 head>`; when given, the script also runs that version and writes a "Velocity at frame gaps" section/table (rows affected per flight, median / 95th percentile / max change of speed and heading on those rows). Rerun the full comparison against final 2.0.0 with output to G9's folder; regenerate the report's tables and plots; add the new section with a plain-words explanation; state where the corrected files are (G9).
- **Must pass:** script runs on all 14 flights; report renders; the new section's affected-row counts are consistent with the 694 gap steps (explain any difference); position figures in the report identical to WP 2.2's; G9 folder holds 14 world and 14 preferred-format CSVs; lint clean.

Phase 2 gate: lint and all tests green in both envs. Then the user reads `reports/2.0.0-comparison.md`. On approval: merge and push `main` (D8, no tag); record the pushed commit hash for WP 3.1's pin.

### Phase 3: MarlinTracking on 2.0.0 (one WP)

Repo `~/Desktop/01-Marlin-Tracking/MarlinTracking`; follow its `CLAUDE.md` (interpreter, GPU rules, `david-rework` integration branch, shared remote). Branch `wf-3-marlin` off `david-rework`. Commits `[WF 3.1] ...` naming pixel-to-world-converter 2.0.0 as the source (D16); no roadmap pointer in that repo. Its `.claude/settings.local.json` already sets `baseRef: head`.

#### WP 3.1: Adopt converter 2.0.0

- **Model:** Sonnet. **Wave:** 1.
- **Owns:** `pyproject.toml` (pin), `marlin_pipeline/conversion/trajectory_video.py`, `marlin_pipeline/settings_record.py`, `marlin_pipeline/conversion/stage.py`, `marlin_pipeline/conversion/outlines.py` (docstrings only), `tests/test_conversion.py`, `tests/test_core.py` (settings record tests if any), `0_Notebooks/02-inference.ipynb` (markdown text only, if wording needs it).
- **Scope:** pin `pixel-to-world-converter @ git+https://github.com/Aerius01/pixel-to-world-converter.git@<pushed Phase 2 commit hash>` (D8) and reinstall it in `marlin-tracking`. `trajectory_video.py`: `avg_pos_x` is East, `avg_pos_y` North; drop the compensation and its comment. D9: `VideoSettings` gains `converter_version: str | None`; conversion writes it; `conversion_needed` also returns True when it differs from the installed version or is missing. Check `outlines.py` and the notebook text now hold (orientation counterclockwise from East, outlines in East/North metres) and fix any wording that does not. Tests: version mismatch and missing field trigger reconversion; trajectory video lat/lon of a known ENU offset lands on the right side of the reference.
- **Must pass:** MarlinTracking lint and fast tests green; GPU suite green (orchestrator runs it once, warning the user about the monitor blank); a BB45 conversion through the notebook shows the trajectory plot consistent with the video (human check).

Phase 3 gate: as above; push `david-rework` only with the user's go-ahead.

## Carry-over notes

- Roadmap draft → Phase 0: done (see Outcomes).
- Phase 0 → 1: `CLAUDE.md` (local only) describes the old NED-like internals and `GIMBAL_PITCH_OFFSET`; the orchestrator rewrites it at the end of Phase 1.
- Phase 0 → 1, worktrees: agent worktrees are created at `<repo>/.claude/worktrees/agent-<id>` on branch `worktree-agent-<id>`, from the main checkout's HEAD (verified). The untracked `CLAUDE.md` is absent from the worktree but still loaded into the agent's context from the parent directory, so workers see its stale frame description. Every Phase 1 brief must say that D1-D6 and the Interfaces contract override `CLAUDE.md` where they conflict.
- Phase 0 → 1, lint before WP 1.3: `[tool.ruff]` config only lands in WP 1.3 (wave 2), so wave-1 "lint clean" means `$D/ruff check --select E,F,W,I,UP,B --line-length 120 --target-version py310 <paths>`. At `c1be07a` that reports 25 pre-existing errors in the package (11 I001, 6 B904, 5 UP006, W293, UP035, B028); WP 1.1 owns the package and clears them.
- Phase 0 → 1, gitignore: `.gitignore` ignores `*.csv` and `data/`. WP 1.2 builds synthetic logs and tracks in code or under `tmp_path`; it must not rely on committed CSV fixtures (it does not own `.gitignore`).
- Phase 0 → 1, dev extra: `pyproject.toml` `dev` currently lists `pytest`, `ruff`, `black`, `flake8`; WP 1.3 drops black and flake8 (D18).
- Phase 1 → 3: MarlinTracking `marlin_pipeline/conversion/outlines.py:_project` accepts homogeneous `w` of either sign. With 2.0.0 homographies valid ground pixels have `w < 0`; WP 3.1 must require `w < -tol` (all-positive means the outline is above the horizon) and own that fix.
- Phase 1 → 3: `project_bbox` now raises `ProjectionError` (a `PixelToWorldError`, not a `ValueError`) for a corner not on the ground in front of the camera, and requires the homography's sign as returned (valid `w < 0`; never normalise with `H / H[2, 2]`). WP 3.1 must update any `except ValueError` around it and any homography normalisation in MarlinTracking.
- Phase 1 → 2 (user decision, 2026-12-04): pre-existing 1.x bug, `projection/trajectory.py` `process_target`: each detection's velocity is (position step to the next detection) / one frame time, even when the target skipped frames, so a gap of k frames inflates the step velocity k-fold (then clamped at 10 m/s) and the spike feeds the 60-sample mean. Sample tracks: 694 of 157,364 steps skip frames, 280 skip more than 5. Fix it AFTER WP 2.2's comparison (so the before/after isolates the frame fix): add a Phase 2 wave-2 WP (divide by the real frame gap; window and clamp unchanged, D7), and have the report state it separately or rerun the comparison's velocity numbers. Bundle with the structure review's deferred refactor of the same code (pure vectorised `step_velocities` + `trailing_mean` replacing `create_rolling_buffer`, drop `POSITION_BUFFER_SIZE = 1`), which is not bit-identical (running sum vs cumsum).
- Phase 2 → 3 (verified 2026-12-04 on `david-rework`): the only readers of converter output are in MarlinTracking: `conversion/trajectory_video.py` (feeds `avg_pos_y` in as East to compensate the 1.x swap; WP 3.1 drops that), `conversion/preferred_format.py` (copies `avg_pos_x`/`avg_pos_y` to `X_`/`Y_`; no code change, `X_` becomes East), `conversion/outlines.py` via `world.py` (homographies; see the Phase 1 → 3 `w < 0` note; `orientation_deg` changes meaning with the frame fix, area/perimeter/circularity/axis ratio do not), the `02-inference.ipynb` column text and `tests/test_conversion.py`. The `angle` in `inference/tracking.py` / `tests/test_inference.py` is the detector's box angle, not the converter's; `3_Docker/` holds a legacy copy of the conversion, not a reader. Conversion is the last stage; nothing downstream consumes its positions. The pin and the trajectory-video fix must land in the same WP (pinning 2.0.0 alone would put fish on the wrong side of the plot).
- Phase 2 → 3: the 2.0.0 comparison report and corrected outputs are final (user approved 2026-12-04); the report's "change your scripts" paragraph stays as written (user decision). The 1.x and coordinate-fix worktrees used for the comparison were removed at Phase 2 close; recreate them from `41f28c0` / `99c478a` outside the repo to rerun `scripts/compare_versions.py`.
- Phase 1 → 2: before `41f28c0` can be imported for WP 2.2, create its worktree outside the repo tree (e.g. in the scratchpad) and pass its path.

## Outcomes

### Roadmap draft (2026-12-04)

Investigation and three grill rounds in one session (Jev pre-filter on; rounds logged). User decisions: maths-style `angle`; README committed, `CLAUDE.md` never; release as tagged 2.0.0 after approval; before/after comparison added at the user's request, against both `41f28c0` and the delivered February 2026 outputs, reported in a committed Markdown report the user sends to the scientists; corrected outputs for the 14 flights saved with it; one roadmap in this repo, none in MarlinTracking. Orchestrator decisions shown to the user, no objection: roadmap ID `WF`, `gps-converter-env` for development plus the `marlin-tracking` env at the gate, ruff, Python >= 3.10, phase and wave split, WP models, independent test WP in parallel with the implementation. Added while writing the roadmap and flagged at hand-over: `ProjectionError` instead of the parallel-ray fallback (D6), the `geometry.py` interface contract, and the D11 rule that the DJI convention must beat its alternatives.

### Phase 0: Baseline (2026-12-04)

Orchestrator only, on `main`, nothing pushed.

- `a736e92` `[WF 0] Commit README rewrite` (working-tree README committed as is, D17). `CLAUDE.md` added to `.git/info/exclude`.
- `c1be07a` `[WF 0] Ignore .claude/ and add ruff to the dev extra.` `.claude/settings.local.json` = `{"worktree": {"baseRef": "head"}}` (local, ignored).
- Roadmap commit `[WF 0] Add roadmap` follows; it is the **Phase 1 base** (`git log --grep "\[WF 0\] Add roadmap"`).
- `gps-converter-env`: converter installed editable with `[dev]`; import resolves to the main checkout; ruff 0.17.6, pytest 9.2.0.
- Baseline facts re-verified: env versions as listed under Environments (both envs; `marlin-tracking` has converter 1.0.0 and pytest 9.2.0); 14 logs and 14 videos in the sample folder; worktree base and `CLAUDE.md` loading checked with a probe agent (see carry-over notes).
- No grill: Phase 0 had no open decisions.

### Phase 1: One frame (2026-12-04)

Base `0d4d4bf` (grill decisions G1-G6 recorded). Jev model check agreed with all WP models.

- Wave 1: WP 1.1 integrated as `da5798c` (reviewed; orchestrator re-ran: import, grep, lint clean; BB58 nadir centre vs drone median 0.058 m / max 0.281 m (axes swapped: 4.67 m); synthetic tilt pitch -76 yaw 0 -> 4.987 m N, yaw 90 -> 4.987 m E, pitch -60 yaw 45 -> 8.165/8.165).
- Wave 1: WP 1.2 integrated as `2465a5d` (from `0ba2474`). Reviewed: reference model axis maps match D3; against WP 1.1's code all 172 tests pass first time (137 geometry, 33 pipeline, 2 data; the report's "152 geometry" was a miscount), in both envs (consumer env 3.06 s); lint clean. Accepted deviation: velocity-lag and ENU tests use separate north and east flights; the north-then-east corner flight only checks homography/trajectory consistency (RTS rounds the corner by up to 0.9 m, D7). Data tests select flights from the data: velocity test needs strictly increasing timestamps and logged speed >= 2 m/s (8 flights); nadir test needs pitch within 0.5 deg of -90 and strictly increasing timestamps (11 flights). Wave-1 head `2465a5d` green.
- Wave 2 (base `2465a5d`): `project_bbox` fixer integrated as `1c04da9` (`[WF 1.1] Fix ...`; Sonnet; prior choice Sonnet, Jev `table=opus substance=0.00 reach=0.86 hidden=0.07`, reach from the second file (tests); kept Sonnet, fix went in first time). Orchestrator verified the new above-horizon test fails on the old code with "DID NOT RAISE". WP 1.3 integrated as `fe72ab2` (from `b31a0c8`): 2.0.0, `requires-python >=3.10`, ruff config, `__version__` from metadata; dev env reinstalled editable from the main checkout (`__version__` 2.0.0). Wave-2 head `fe72ab2`: lint clean, 173 fast + 2 data green in `gps-converter-env`, 175 green in `marlin-tracking`.
- README follow-up fixer (Sonnet, branch `wf-1.3-fix1`, base `fe72ab2`): `project_bbox` now raises `ProjectionError` (README still said `ValueError`, stale because the bbox fix ran in parallel), stage 4 text still described 4x4 extrinsics, 1.x migration must swap velocity columns too and wrap the angle to (-180, 180], `ProjectionError` paragraph per function.
- README fixer integrated as `9f9c770`.
- Gate stage A round 1 (diff `0d4d4bf..fe72ab2`, code only): no defect; stage A closed. Hardening accepted and fixed (Sonnet; Jev `table=opus substance=0.02 reach=0.83`, kept Sonnet): `1bb5752` [WF 1.1] out-of-range track frames raise `DataLoadError`; `bd0f6c7` [WF 1.2] nadir data test tightened to 0.12 m median (reviewer measured: correct 0.023-0.067 m, velocity negated/swapped/zeroed up to 0.40/0.26/0.18 m; 0.5 m could not see D2), G2/D6 message matches, conftest fails cleanly without git. The fixer's 30 fps test was blind to a broken alignment (constant velocity lets the Kalman filter extrapolate; orchestrator verified the whole fast suite passed the mutant); follow-up `d74371e` [WF 1.1] uses a north-then-hover flight (correct 0.22 m, mutant 5.27 m).
- Gate stage B (diff `0d4d4bf..bd0f6c7`): no defect. Accepted and fixed in `3876cff` [WF 1.1] / `b86aba1` [WF 1.2] (Sonnet; Jev `table=opus substance=0.01 reach=0.96`, kept Sonnet with a bitwise-identity check): `EnuOrigin`/`enu_origin` single origin, output columns from `WORLD_TRAJECTORY_SCHEMA` (empty input now has columns), Kalman/RTS drivers moved to `pose_estimation/smoothing.py` (`smoothed_positions`), `FrameAlignment` result, frame-range check in `validation.prepare_image_tracks`, dead re-exports/guard removed. Orchestrator re-ran: outputs on all 14 flights bit-identical to before (158,563 rows, 16,648 homographies); 180 tests green in both envs; lint clean. Dropped: shared "looks down" predicate (style). Deferred: trajectory smoothing refactor (not bit-identical; see carry-over).
- User decision (gate B): the frame-gap velocity bug is fixed AFTER the Phase 2 comparison, so the comparison isolates the coordinate fix (see carry-over).
- Gate stage C (diff `0d4d4bf..b86aba1`): one defect, F1: drone-log validation only checked velocity columns, so a NaN in latitude/longitude/altitude/gimbal/time or a time column going backwards gave NaN or misaligned output silently (NaN passed the D6/G2 comparisons). Fixed in `42193b9` [WF 1.1] (Sonnet; Jev `table=opus substance=0.01 reach=0.92`, kept Sonnet with the bitwise check): log rejects empty/missing/decreasing time (repeated timestamps allowed); NaN-safe ground checks; track table rejects missing id/x/y/frame and fractional frames; `estimate_camera_poses` rejects fps <= 0 or 0 frames; tracks prepared and labelled once (~20% faster). Orchestrator re-ran: 14 flights bit-identical, 196 tests green in both envs, lint clean. Dropped: vectorised rotation/homography builds (F5/F6, ~17 ms per build, less readable), double validation (F7). Deferred to the trajectory rewrite: batched projection (F3, ~32 ms per flight).
- Open, for the user at phase end: logs that do not cover the whole video (BB65_mob_m1, BB69_stat_s1 end ~0.9 s early; BB36_statmob_sm1, BB45_stat_s1 have frame-to-row gaps up to 1.9 s) are bridged by Kalman prediction with no warning; a hard check would reject real sample flights.
- Gate stage D round 1 (diff `0d4d4bf..42193b9`, blind): one low defect (time-decrease message printed epoch-ms with `:g`, so different times read `1.7e+12 then 1.7e+12`); 17 of 19 reviewer mutants caught. Fixed with accepted hardening in `b125e85` [WF 1.1] (Sonnet): `validation.validate_video_metadata` (finite fps > 0, frames/width/height >= 1) first in both pipeline functions and in `estimate_camera_poses`; non-numeric/infinite track and log values rejected; `project_bbox`/`build_frame_homographies` docstrings say H must not be rescaled by a negative factor (`H / H[2, 2]` flips w); species majority-vote test; tighter matches; schema-importing test moved to `tests/test_schema.py` (G5). Orchestrator re-ran: 14 flights bit-identical, 208 tests green in both envs, lint clean. Dropped: a test for the `has_measurement` gating (1.x behaviour, D7).
- Gate stage D round 2 (diff `0d4d4bf..b125e85`, blind): no defect; stage D closed. Hardening fixed in `0da58b7` [WF 1.1] (video metadata type checks: float frame count, non-real fps, fractional size raise `DataLoadError`) and `1d47a9c` [WF 1.2] (D2 data test now uses the package's `log_velocities_enu`; East/North swap fails it).
- User decision (gate D): a drone log that does not cover the whole video is NOT rejected; documented in `estimate_camera_poses` and the README (frames without a log row within one frame time are Kalman-predicted, no warning).
- Merged: local `main` fast-forwarded to the Phase 1 head with the user's go-ahead (not pushed, D8); `wf-1-frame` deleted. **Phase 2 base:** the `main` commit `[WF 1] Record Phase 1 merge and Phase 2 base.` (`git log --grep "Phase 2 base"`).
- **Phase gate at `1d47a9c`: green.** Lint clean; 210 fast + 2 data tests green in `gps-converter-env`; 212 green in `marlin-tracking`; `__version__` 2.0.0; outputs on the 14 sample flights bit-identical to the post-refactor baseline (158,563 rows, 16,648 homographies). Commits on `wf-1-frame` since `0d4d4bf`: WP 1.1 `da5798c`, WP 1.2 `2465a5d`, WP 1.3 `fe72ab2`, fixes `1c04da9 9f9c770 1bb5752 bd0f6c7 d74371e 3876cff b86aba1 42193b9 b125e85 0da58b7 1d47a9c`, plus orchestrator roadmap commits.
- Lessons: (1) a fixer's new test can be blind to the bug it targets (the 30 fps test at constant velocity); mutate the code yourself before accepting a "this test catches X" claim. (2) Running a docs WP and a behaviour fix in parallel left the docs stale; give docs the last wave or a follow-up fixer. (3) A bitwise 14-flight output comparison made every refactor and validation fix cheap to accept. (4) Jev's fixer-model table said `opus` for every multi-file fix purely on reach (substance <= 0.02); Sonnet handled all of them first time.


### Phase 2: Before/after report and frame-gap velocity fix (2026-12-04)

Base `554986e`; grill and baseline recorded in `bb1af04`. Jev model check: WP 2.1 keep, WP 2.2 `table=opus` (hidden_bug 0.72): kept Sonnet with stronger Must-pass checks (it went in first time).

- Wave 1: WP 2.2 integrated as `fbc6336` (from `834afd0`). Orchestrator re-ran: 14 flights in 21 s; delivered February files equal the `41f28c0` re-run exactly (0 rows differing); straight-down physical shift medians 0.01-0.16 m; BB64 12.75 m median (altitude 25.1 m, so `2 h tan 14 deg` = 12.5 m; the roadmap's "~10 m" assumed 20 m); BB65_mob_m1 max 4.42 m only at frames 1199-1252, past the log end (Kalman-extrapolated, 1.x had the wrong velocity signs there). Report template is not in the repo (tables pasted from `tables/*.md`).
- Wave 1: WP 2.1 (Opus) stopped per its own stop rule: rotation alternatives lose at gap 3 but the ranking is unstable at gap 12, velocity-sign alternatives tie, and the projected sea moves at 45-87% of drone speed. User decision G10: dropped as out of scope, findings to `TODO.md`, release tag dropped (`99c478a`). Wave-1 head `99c478a` green.
- Wave 2: WP 2.3 integrated as `f07c0b7` (from `440090f`). Orchestrator re-ran: positions identical on 14 flights; 14,266 rows changed velocity, all on targets with gaps (694 gap steps); max speed change per flight 0.49-2.14 m/s; a mutant ignoring the gap fails 2 tests; 225 tests green in both envs.
- Wave 3: WP 2.4 integrated as `210c81d` (from `74edf23`). Corrected outputs (G9) written to `~/Desktop/01-Marlin-Tracking/matt-data/processed_tracks_2.0.0/`. Orchestrator check: of the 14,266 changed rows, the old speed was higher on 12,674 and lower on 1,592 (the report's "too high before" needs "mostly"). The report also names an absolute home path; both go to the first gate fixer.
- Gate stage A round 1 (diff `554986e..1083d59`): one defect: the comparison script pre-voted species labels with `value_counts().index[0]` (first seen on ties) while the converter uses `mode()` (alphabetical), so 15 targets in 11 delivered flights carried a different label than the February files (renaming preferred-format columns). Accepted with report wording (1.x applied the BB64 tilt in the opposite direction rather than ignoring it; a 5-frame gap inflates speed 6x; "mostly too high"; no absolute path; `all_metrics.csv` description) and hardening (zero-speed rows out of heading spreads, wrapped frame-gap angle comparison, one `_ray_directions` helper so `pixels_to_ground` agrees exactly with `pixel_to_ground`, no `AssertionError` fallback, docstrings list the frame-order error). Sonnet fixer (prior choice Sonnet; Jev `table=opus substance=0.02 reach=0.95 hidden=0.28`, kept Sonnet); went in first time as `7919586` [WF 2.3], `fb0d82e` [WF 2.2], `0807a48` [WF 2.4]. Orchestrator re-ran: 265 tests green in both envs, lint clean, delivered labels equal February on every row; regenerated `angle` differs from the previous delivery by up to 2.6e-10 degrees (ray-direction operation order), positions unchanged.
- Gate stage A round 2 (diff `554986e..0807a48`, blind; first attempt killed by the usage limit, rerun by a fresh reviewer in a new session): no defect; stage A closed. Reviewer regenerated every table, CSV and PNG byte-identical to the delivery folder and `reports/`. Hardening accepted (Sonnet; prior choice Sonnet; Jev `table=opus substance=0.00 reach=0.81 hidden=0.43`, kept Sonnet): preferred format rejects non-integer target ids; `pixels_to_ground` raises even if the scalar re-check unexpectedly passes; `step_velocities` rejects non-increasing frames; report line 3 no longer claims nothing is hand-typed. Integrated as `16a8614` [WF 2.2], `3db87f7` [WF 2.3], `81a47c2` [WF 2.4]; orchestrator re-ran: 266 tests green in both envs, lint clean, comparison rerun byte-identical to the delivery folder and `reports/` PNGs.
- Gate stage B (diff `554986e..4403e90`): no defect. Accepted, two Sonnet fixers in parallel on disjoint files (Jev `table=opus` on reach only: package substance 0.00, script 0.13; kept Sonnet with bitwise checks). Package: `BatchProjectionError(row)` so `_project` names target and frame without a second scalar loop; 2-D step velocities; pure `detection_velocities`; one exact batch-vs-scalar test in `test_geometry.py`. Script: neutral `Matched` left/right sides, one `old_to_enu` mapping, `Checkout` dataclass, `Baseline` literal, small cleanups, `plot_tracks` no longer crashes when a target has no 1.x rows. Deferred (conventions older than this phase; see `TODO.md` candidates at hand-over): `TrajectoryProcessor` as a free function; whether numeric helpers like `step_velocities` should raise `DataLoadError` or `ValueError`. Integrated as `3b8adf3` [WF 2.3], `95414e8` [WF 2.2], `cdce0d9` [WF 2.4]; orchestrator re-ran: 14 flights bit-identical through `convert_pixel_to_world`, comparison rerun byte-identical (CSVs, tables, PNGs), 268 tests green in both envs, lint clean.
- Gate stage C (diff `554986e..ba93a81`): one defect, confirmed by the orchestrator: `_ray_directions` used `einsum`, whose summation order depends on memory layout; the pipeline passes Fortran-ordered pixels, so `pixels_to_ground` differed from `pixel_to_ground` in the last bit on about half the rows (88 of 200 in the orchestrator's check; C order 0). Accepted (Sonnet; prior choice Sonnet; Jev `table=opus substance=0.00 reach=0.78 hidden=0.12`, kept Sonnet): elementwise ray directions (reproduce today's production output exactly) with a Fortran-order exact-equality test; record building from `.tolist()` with vectorised speeds (~27% faster `convert_pixel_to_world`, measured by the reviewer); `np.diff(frames)` once; plain NaN-safe frame-order mask with `NDArray` types; script counts NaN as differing and wraps angle in `input_difference`; `ComparisonError` on an empty runner stdout. Noted, not fixed: `trailing_mean`'s cumulative-sum difference cannot give an exact zero after movement, so a target that stops after moving gets a tiny velocity and an arbitrary angle (no zero speeds in the sample data). Integrated as `e8913b2` [WF 2.3], `2095f5b` [WF 2.2]; orchestrator re-ran: package outputs and comparison outputs byte-identical, 269 tests green in both envs, lint clean, the Fortran-order test fails with the old `einsum` restored. Package outputs differ between the two envs in the last digits (numpy/BLAS), at the base as well; bitwise checks compare within one env.
- Gate stage D round 1 (diff `554986e..7a5677d`, blind): no package defect. One low report defect, confirmed against `41f28c0`: Summary point 2 said the drone velocity "had the wrong sign"; 1.x reversed only North and vertical (East right; the README already said so). Hardening: `to_preferred_format` raises `ComparisonError` for non-numeric ids instead of a bare `ValueError`. Sonnet fixer (prior choice Sonnet; Jev `table=sonnet substance=0.00 reach=0.26 hidden=0.59`). Reviewer re-checked batch/scalar bitwise equality across C, Fortran, transposed and strided layouts in both envs; the rerun reproduced every table, CSV and PNG. Integrated as `a7a0eef` [WF 2.2]; orchestrator re-ran: 269 tests green in both envs, lint clean, comparison byte-identical.
- Gate stage D round 2 (diff `554986e..bf3f1b7`, blind): no code defect. One report defect, confirmed by the orchestrator on the logs: all 13 "straight-down" flights log pitch -89.9 in 14-64% of rows, which 1.x tilted the wrong way, so their few-centimetre shifts come partly from the tilt fix (reviewer isolated it: 0.04 m on BB58_stat_s2 and BB36_mob_m1); the report credited the velocity fix alone and said "most on moving flights". Wording fixed verbatim by the orchestrator's brief; hardening: `process_target` names the target on a frame-order error, `to_preferred_format` rejects an empty output clearly. Sonnet fixer (prior choice Sonnet; Jev `table=opus substance=0.09 reach=0.79 hidden=0.66`, kept Sonnet: wording supplied verbatim, bitwise checks).
  Integrated as `3d38168` [WF 2.3], `ad9d704` [WF 2.2], `da4901a` [WF 2.3] (test). User decision: stage D closed after this round; the orchestrate skill now runs stage D once (no further rounds after its fixes).
- **Phase 2 gate at `da4901a`: green.** Lint clean; 268 fast + 2 data tests green in `gps-converter-env`, 270 in `marlin-tracking`; `convert_pixel_to_world` outputs on the 14 flights bit-identical to the pre-stage-B baseline (within `gps-converter-env`); comparison rerun reproduces every delivered CSV and table in `processed_tracks_2.0.0/` and the three report PNGs byte for byte. Awaiting: the user reads `reports/2.0.0-comparison.md`; on approval merge `wf-2-validation` into `main` and push (D8, no tag), then record the pushed hash for WP 3.1.
- User approved the report (2026-12-04). Merged: `main` fast-forwarded to `wf-2-validation` and pushed to `origin` (`Aerius01/pixel-to-world-converter`, no tag, D8); `wf-2-validation` deleted. **Phase 3 base and WP 3.1 pin:** the pushed `main` commit `[WF 2] Record Phase 2 merge and Phase 3 base.` (`git log --grep "Phase 3 base"`; full hash via `git rev-parse origin/main`). Version 2.0.0.
- Lessons: (1) every gate stage found something in the biologist report even after the code was clean (tie-breaking labels, tilt direction, velocity sign scope, tilt share of the straight-down shift); prose claims need a reviewer that checks them against the data and the old code, which the briefs asked for. (2) A bitwise check is only as good as its input path: the batch-vs-scalar tests passed on C-ordered arrays while the pipeline passed Fortran-ordered ones; test with the production call path's arrays. (3) Bitwise output checks must stay within one env (numpy 2.4 vs 1.26 differ in the last digits). (4) Jev's fixer table said `opus` on reach alone for every multi-file fix again (substance <= 0.13); Sonnet did all of them first time. (5) User rule, now in the orchestrate skill: gate stage D runs once.
