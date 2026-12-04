# Pixel to World Converter

Convert pixel coordinates from drone video tracking to world GPS coordinates using sensor fusion and camera projection.

## Overview

This package implements a 5-stage pipeline for converting 2D pixel coordinates from drone video tracking into 3D world GPS coordinates. It fuses GPS, IMU, and gimbal sensor data with camera geometry to accurately project tracked objects from the image plane to geographic coordinates.

**Key Features:**
- Sensor fusion using Kalman filtering and RTS smoothing for robust camera pose estimation
- Handles noisy GPS and IMU measurements
- Ray-plane intersection for pixel-to-world projection
- Per-frame ground-plane homographies for ad-hoc bounding box projection
- One explicit ENU (East-North-Up) world frame, origin at the first log row
- Support for gimbal-mounted cameras at any pitch, yaw and roll
- Requires Python 3.10 or newer

## Installation

### Direct Install from GitHub

```bash
pip install git+https://github.com/Aerius01/pixel-to-world-converter.git
```

### Install from Source (for development)

```bash
git clone https://github.com/Aerius01/pixel-to-world-converter.git
cd pixel-to-world-converter
pip install -e .
```

> **Note:** This package is not currently published to PyPI.

## Quick Start

### Point Track Pipeline

```python
from pixel_to_world_converter import convert

# Convert pixel point tracks to GPS coordinates
world_trajectory = convert(
    image_tracks_path='tracks.csv',   # columns: id, x, y, frame, label
    drone_log_path='drone_log.csv',
    video_path='drone_video.mp4',
    output_path='world_coords.csv',
)

print(world_trajectory[['avg_pos_x', 'avg_pos_y', 'frame', 'species_label']])
```

### Bounding Box Projection

For projecting bounding boxes to world coordinates at inference time, precompute one homography per frame from the drone log, then apply it ad-hoc to any bounding box in that frame:

```python
from pixel_to_world_converter import compute_homographies, project_bbox

# Precompute: runs the same pose estimation pipeline (stages 1-4), outputs one
# 3x3 projective matrix per frame that maps pixels to (East, North) in meters
H = compute_homographies('drone_log.csv', 'drone_video.mp4', ground_z=0.0)

# Apply at inference time: cheap 3x3 matrix multiply per bounding box
frame_id = 42
cx, cy, w, h = 960.0, 540.0, 120.0, 80.0
corners = project_bbox(cx, cy, w, h, H[frame_id])
# corners: ndarray (4, 2): world (East, North) in ENU meters for each corner,
#          ordered: top-left, top-right, bottom-right, bottom-left
```

The `ground_z` parameter specifies the ground plane altitude in meters (default `0.0` = sea level). Adjust this if targets are at a known elevation above sea level.

Homogeneous coordinates: for pixels on the ground in front of the camera the third component `w` of `H @ [u, v, 1]` is negative in 2.0.0, so code that applies `H` itself must not assume `w > 0`. `project_bbox` handles this and raises `ProjectionError` if a corner is not on the ground in front of the camera.

## Pipeline Architecture

The conversion process consists of 5 sequential stages:

### 1. Sensor Alignment
Maps video frame timestamps to the nearest sensor data timestamps, accounting for different sampling rates between the video and sensor logs.

### 2. Forward Kalman Filter
Estimates camera pose (position + velocity) from noisy GPS and IMU measurements using a constant velocity motion model. The filter predicts future states and corrects them with measurements.

**State Vector:** `[x, y, z, vx, vy, vz]` (ENU position in meters, ENU velocity in m/s)

The measurements are the ENU position and the log velocities mapped to ENU as `[velocityY, velocityX, -velocityZ]` (see Coordinate Systems).

### 3. RTS Smoother (Rauch-Tung-Striebel)
Performs a backward pass through the Kalman-filtered estimates to refine camera poses using "future knowledge" from the full trajectory. This reduces noise and improves accuracy.

### 4. Camera Orientation
Builds one 3x3 camera-to-world rotation per frame from the aligned gimbal angles (roll, pitch, yaw) of the sensor log. Each rotation is paired with the RTS-smoothed ENU camera position from stage 3.

### 5. Pixel-to-World Projection
Projects 2D pixel coordinates to 3D world coordinates using:
- Ray-plane intersection (assuming targets are at sea level, z = 0)
- Camera intrinsic matrix (focal length, sensor size)
- Camera position and rotation from stages 3-4

A pixel whose ray does not hit the sea in front of the camera (at or above the horizon, or a camera not above the plane) raises `ProjectionError`. There is no fallback. `convert_pixel_to_world` aborts when a detection's ray misses the sea in front of the camera or the camera is not above the sea, and the message names the target, frame and pixel. `build_frame_homographies` (and `compute_homographies`) raises only when the camera is not above `ground_z` in some frame, and the message names the frame. A homography is defined for every pixel; `project_bbox` rejects corners that are not on the ground.

## Input Data Requirements

### Image Tracks CSV
Must contain columns: `id`, `x`, `y`, `frame`, `label`

```csv
id,x,y,frame,label
1,320.5,240.3,0,marlin
1,322.1,241.8,1,marlin
2,450.2,180.6,0,shark
```

### Sensor Log CSV
Must contain columns as defined in `DRONE_LOG_SCHEMA`:
- Timestamp: `time(millisecond)`
- GPS: `latitude`, `longitude`, `altitude(m)`
- IMU: `velocityX(mps)`, `velocityY(mps)`, `velocityZ(mps)` (NED order: North, East, Down) - **all rows must contain valid velocity values for Kalman filtering**
- Gimbal: `gimbalPitchRaw`, `gimbalRollRaw`, `gimbalYawRaw` (raw values are tenths of a degree and are divided by `CONVERSION_FACTOR` during processing; default is 10.0). See Coordinate Systems for the angle convention

**Important:** The sensor log must be filtered to exactly match the video duration. It is assumed that frame 0 in `image_tracks` corresponds to row 0 in the sensor log (regardless as to the value of the 'time(millisecond)' column), and then subsequent frames are matched to associated sensor log rows based on the video fps and the row time(millisecond) value. Trim your sensor log to start at the video start time and end at the video end time. Frames with no log row within one frame time (after the log ends or across a gap) are not rejected: their camera position is predicted from the last measurement without a warning, so the log should cover the whole video.

```csv
time(millisecond),latitude,longitude,altitude(m),velocityX(mps),velocityY(mps),velocityZ(mps),gimbalPitchRaw,gimbalRollRaw,gimbalYawRaw
218095,23.999021,-111.539293,19.6,-4.3,2.0,0.0,-899,0,-237
218196,23.999018,-111.539291,19.6,-4.5,2.1,0.0,-899,0,-237
218295,23.999014,-111.539289,19.6,-4.6,2.1,0.0,-899,1,-237
218382,23.999009,-111.539287,19.6,-4.6,2.1,0.0,-900,0,-237
```

DJI flight logs typically contain all required fields.

## Configuration

Adjust pipeline parameters in `pixel_to_world_converter/config.py`:

```python
# Kalman Filter Parameters
KF_MEASUREMENT_NOISE_SCALE = 100.0  # GPS/IMU measurement noise
KF_PROCESS_NOISE_SCALE = 1.0        # Motion model uncertainty
KF_INITIAL_COVARIANCE_SCALE = 1.0   # Initial state uncertainty

# Camera Parameters
FOCAL_LENGTH = 0.0088               # meters
SENSOR_WIDTH = 0.0132               # meters (DJI sensor width)

# Gimbal Parameters
CONVERSION_FACTOR = 10.0            # Raw gimbal angles are tenths of a degree
```

## Output Format

The output DataFrame contains smoothed world trajectories with the following columns:

| Column | Description |
|--------|-------------|
| `avg_pos_x` | World position in meters (East, ENU) |
| `avg_pos_y` | World position in meters (North, ENU) |
| `avg_vel_x` | Velocity in m/s (East direction) |
| `avg_vel_y` | Velocity in m/s (North direction) |
| `avg_vel` | Speed in m/s (magnitude) |
| `avg_pixel_pos_x` | Original pixel x-coordinate |
| `avg_pixel_pos_y` | Original pixel y-coordinate |
| `angle` | Heading in degrees, `atan2(north, east)`: 0 = East, 90 = North, counterclockwise (not a compass bearing) |
| `frame` | Video frame number |
| `target_id` | Tracked object ID |
| `species_label` | Object classification label |
| `ref_latitude` | Reference GPS latitude (origin) |
| `ref_longitude` | Reference GPS longitude (origin) |
| `ref_altitude` | Reference altitude (sea level = 0) |

`avg_pos_x` and `avg_vel_x` are East, `avg_pos_y` and `avg_vel_y` are North.

## Coordinate Systems

**World frame (output and all internal processing):** ENU, x = East, y = North, z = Up, in meters. The origin is the first row of the drone log: its latitude and longitude, at altitude 0 (sea level). Targets are projected onto the sea plane z = 0. Homographies map pixels to (East, North).

**Sensor log velocities:** NED order, `velocityX` = North, `velocityY` = East, `velocityZ` = Down. They are mapped to ENU as `[velocityY, velocityX, -velocityZ]`.

**Gimbal angles** (raw log values are tenths of a degree):
- Yaw: clockwise from North.
- Pitch: 0 = horizon, -90 = straight down.
- Roll: rotation about the camera's forward axis.
- There is no pitch offset constant; the angles are used as logged. Pitch -90 is a nadir (straight down) view.

**`angle` output:** `atan2(north, east)` in degrees, 0 = East, 90 = North, counterclockwise.

## Changes in 2.0.0

Version 2.0.0 changes output values. Review any code that reads 1.x outputs.

- **Axes:** 1.x documented ENU but wrote x = North and y = East. Now `avg_pos_x` / `avg_vel_x` are East and `avg_pos_y` / `avg_vel_y` are North.
- **Angle:** 1.x `angle` was a compass bearing. Now it is `atan2(north, east)` in degrees, 0 = East, 90 = North, counterclockwise.
- **Velocity signs:** North and vertical log velocities had the wrong sign in 1.x, giving camera position errors of up to about 1.5 m on moving flights.
- **Tilted gimbal:** footage with pitch other than -90 was projected to the wrong place (at pitch -76 the image centre landed about 5 m behind the drone instead of about 5 m ahead, and the tilt ignored yaw). Fixed with an explicit gimbal camera model.
- **Roll:** gimbal roll was treated as a sideways tilt; it is now rotation about the camera's forward axis.
- **`ProjectionError`:** a pixel whose ray does not hit the sea in front of the camera now raises `ProjectionError` (a `PixelToWorldError`) instead of a silent fallback.
- **Requirements:** Python 3.10 or newer. `GIMBAL_PITCH_OFFSET` is removed.

Scripts that read 1.x outputs must swap the position columns (`avg_pos_x` / `avg_pos_y`) and the velocity columns (`avg_vel_x` / `avg_vel_y`), and convert the angle as `angle_new = 90 - angle_old`, wrapped to (-180, 180]. See `reports/2.0.0-comparison.md` for the before/after comparison.

## API Reference

### High-Level API

#### `convert(image_tracks_path, drone_log_path, video_path, output_path, verbose=True)`
Validates inputs, runs the full 5-stage pipeline, writes output CSV, and returns the trajectory DataFrame.

**Returns:** `pd.DataFrame` with world trajectory data (see Output Format)

---

#### `compute_homographies(drone_log_path, video_path, ground_z=0.0)`
Runs pipeline stages 1–4 on the drone log and returns one 3×3 ground-plane homography per video frame. Use this when you need to project bounding boxes to world coordinates at inference time without re-running the full pipeline.

**Parameters:**
- `drone_log_path` (`str`): Path to drone sensor log CSV (see Input Data Requirements)
- `video_path` (`str`): Path to video file: used only to extract fps, resolution, and frame count
- `ground_z` (`float`): Altitude of the ground plane in meters (default `0.0` = sea level)

**Returns:** `ndarray` of shape `(num_frames, 3, 3)`

---

#### `project_bbox(cx, cy, w, h, H)`
Projects a single bounding box through a precomputed homography. Raises `ProjectionError` if a corner does not land on the ground in front of the camera (box above or straddling the horizon).

**Parameters:**
- `cx` (`float`): Bounding box centre x in pixels
- `cy` (`float`): Bounding box centre y in pixels
- `w` (`float`): Bounding box width in pixels
- `h` (`float`): Bounding box height in pixels
- `H` (`ndarray`, shape `(3, 3)`): Per-frame homography from `compute_homographies` or `build_frame_homographies`

**Returns:** `ndarray` of shape `(4, 2)`: ENU (East, North) world coordinates in meters for each corner, ordered top-left → top-right → bottom-right → bottom-left

### Low-Level API

#### `convert_pixel_to_world(image_tracks_df, sensor_data_df, fps, width, height, num_frames)`
Pipeline function used by `convert()`. Accepts pre-loaded DataFrames if you need to bypass file I/O. Raises `ProjectionError` if any detection's ray misses the sea in front of the camera.

---

#### `build_frame_homographies(sensor_data_df, video_fps, video_width, video_height, video_num_frames, ground_z=0.0)`
Pipeline function used by `compute_homographies()`. Accepts a pre-loaded sensor DataFrame.

**Parameters:**
- `sensor_data_df` (`pd.DataFrame`): Drone sensor log with columns as defined in `DRONE_LOG_SCHEMA`
- `video_fps` (`float`): Video frame rate
- `video_width` (`int`): Frame width in pixels
- `video_height` (`int`): Frame height in pixels
- `video_num_frames` (`int`): Total number of frames
- `ground_z` (`float`): Altitude of the ground plane in meters (default `0.0` = sea level)

**Returns:** `ndarray` of shape `(num_frames, 3, 3)`

## Project Structure

```
pixel_to_world_converter/
├── __init__.py              # Package interface
├── converter.py             # High-level API with validation
├── pipeline.py              # 5-stage pipeline (point tracks + homography variants)
├── config.py                # Configuration constants
├── schema.py                # Data validation schemas
├── errors.py                # Exceptions (incl. ProjectionError)
├── geometry.py              # ENU frame, gimbal camera model, pixel-to-ground projection
├── preprocessing/
│   └── sensor_alignment.py  # Frame-to-sensor timestamp mapping
├── pose_estimation/
│   ├── kalman.py            # Kalman filter implementation
│   └── smoother.py          # RTS smoother
└── projection/
    ├── homography.py        # Bounding box projection through a homography
    └── trajectory.py        # Trajectory smoothing and processing
```

## TODO / Future Improvements

- **Replace custom Kalman/RTS with FilterPy**: The current implementation uses custom Kalman filter and RTS smoother classes. Consider migrating to [FilterPy](https://github.com/rlabbe/filterpy), a mature open-source library that provides well-tested implementations of Kalman filtering and RTS smoothing, reducing maintenance burden and potentially improving numerical stability.

- **Investigate optimal noise parameters**: The current static noise matrices date back to an earlier Python port. The original C++ implementation used time-adaptive process noise. Compare performance between static and adaptive noise models.

- **Add support for non-planar surfaces**: Current projection assumes targets are at sea level (z=0). Extend to support arbitrary ground planes or terrain elevation models.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

This implementation is based on research and code from Duc Pham's original C++ implementation. Special thanks to Pia for the initial Python port.