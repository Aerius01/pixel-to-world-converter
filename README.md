# Pixel to World Converter

Convert pixel coordinates from drone video tracking to world GPS coordinates using sensor fusion and camera projection.

## Overview

This package implements a 5-stage pipeline for converting 2D pixel coordinates from drone video tracking into 3D world GPS coordinates. It fuses GPS, IMU, and gimbal sensor data with camera geometry to accurately project tracked objects from the image plane to geographic coordinates.

**Key Features:**
- Sensor fusion using Kalman filtering and RTS smoothing for robust camera pose estimation
- Handles noisy GPS and IMU measurements
- Ray-plane intersection for pixel-to-world projection
- Per-frame ground-plane homographies for ad-hoc bounding box projection
- ENU (East-North-Up) coordinate system with configurable reference point
- Support for gimbal-mounted cameras with arbitrary orientations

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

# Precompute — runs the same pose estimation pipeline (stages 1–4), outputs one
# 3x3 projective matrix per frame that maps pixels → ENU world coordinates
H = compute_homographies('drone_log.csv', 'drone_video.mp4', ground_z=0.0)

# Apply at inference time — cheap 3x3 matrix multiply per bounding box
frame_id = 42
cx, cy, w, h = 960.0, 540.0, 120.0, 80.0
corners = project_bbox(cx, cy, w, h, H[frame_id])
# corners: ndarray (4, 2) — world (East, North) in ENU meters for each corner,
#          ordered: top-left, top-right, bottom-right, bottom-left
```

The `ground_z` parameter specifies the ground plane altitude in meters (default `0.0` = sea level). Adjust this if targets are at a known elevation above sea level.

## Pipeline Architecture

The conversion process consists of 5 sequential stages:

### 1. Sensor Alignment
Maps video frame timestamps to the nearest sensor data timestamps, accounting for different sampling rates between the video and sensor logs.

### 2. Forward Kalman Filter
Estimates camera pose (position + velocity) from noisy GPS and IMU measurements using a constant velocity motion model. The filter predicts future states and corrects them with measurements.

**State Vector:** `[x, y, z, vx, vy, vz]` (position in meters, velocity in m/s)

### 3. RTS Smoother (Rauch-Tung-Striebel)
Performs a backward pass through the Kalman-filtered estimates to refine camera poses using "future knowledge" from the full trajectory. This reduces noise and improves accuracy.

### 4. Camera Extrinsics Computation
Computes 4x4 transformation matrices for each frame based on:
- Smoothed camera position from RTS
- Gimbal angles (roll, pitch, yaw) from sensor logs
- Drone orientation (converted from NED to ENU coordinate system)

### 5. Pixel-to-World Projection
Projects 2D pixel coordinates to 3D world coordinates using:
- Ray-plane intersection (assuming targets are at sea level)
- Camera intrinsic matrix (focal length, sensor size)
- Camera extrinsic matrices from stage 4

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
- IMU: `velocityX(mps)`, `velocityY(mps)`, `velocityZ(mps)` (NED frame) - **all rows must contain valid velocity values for Kalman filtering**
- Gimbal: `gimbalPitchRaw`, `gimbalRollRaw`, `gimbalYawRaw` (raw values are divided by `CONVERSION_FACTOR` during processing; default is 10.0, meaning gimbal angles are expected to be 10x their normal 360° values)

**⚠️ Important:** The sensor log must be filtered to exactly match the video duration. It is assumed that frame 0 in `image_tracks` corresponds to row 0 in the sensor log (regardless as to the value of the 'time(millisecond)' column), and then subsequent frames are matched to associated sensor log rows based on the video fps and the row time(millisecond) value. Trim your sensor log to start at the video start time and end at the video end time.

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
GIMBAL_PITCH_OFFSET = -math.pi / 2.0  # Gimbal pitch offset to correct reference frame
CONVERSION_FACTOR = 10.0              # Converting raw gimbal angles to real angles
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
| `angle` | Heading in degrees (0=East, 90=North) |
| `frame` | Video frame number |
| `target_id` | Tracked object ID |
| `species_label` | Object classification label |
| `ref_latitude` | Reference GPS latitude (origin) |
| `ref_longitude` | Reference GPS longitude (origin) |
| `ref_altitude` | Reference altitude (sea level = 0) |

## Coordinate Systems

- **Input (Sensor):** NED (North-East-Down) from drone IMU
- **Processing:** ENU (East-North-Up) with origin at first GPS position
- **Output:** ENU coordinates in meters relative to reference GPS point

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
- `video_path` (`str`): Path to video file — used only to extract fps, resolution, and frame count
- `ground_z` (`float`): Altitude of the ground plane in meters (default `0.0` = sea level)

**Returns:** `ndarray` of shape `(num_frames, 3, 3)`

---

#### `project_bbox(cx, cy, w, h, H)`
Projects a single bounding box through a precomputed homography. Raises `ValueError` if the camera orientation is degenerate (ray parallel to or straddling the ground plane).

**Parameters:**
- `cx` (`float`): Bounding box centre x in pixels
- `cy` (`float`): Bounding box centre y in pixels
- `w` (`float`): Bounding box width in pixels
- `h` (`float`): Bounding box height in pixels
- `H` (`ndarray`, shape `(3, 3)`): Per-frame homography from `compute_homographies` or `build_frame_homographies`

**Returns:** `ndarray` of shape `(4, 2)` — ENU (East, North) world coordinates in meters for each corner, ordered top-left → top-right → bottom-right → bottom-left

### Low-Level API

#### `convert_pixel_to_world(image_tracks_df, sensor_data_df, fps, width, height, num_frames)`
Pipeline function used by `convert()`. Accepts pre-loaded DataFrames if you need to bypass file I/O.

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
├── preprocessing/
│   └── sensor_alignment.py  # Frame-to-sensor timestamp mapping
├── pose_estimation/
│   ├── kalman.py            # Kalman filter implementation
│   ├── smoother.py          # RTS smoother
│   └── extrinsics.py        # Camera intrinsic and extrinsic matrices
└── projection/
    ├── homography.py        # Ground-plane homography and bounding box projection
    ├── pixel_to_world.py    # Ray-plane intersection (point tracks)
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