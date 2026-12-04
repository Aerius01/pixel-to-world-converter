"""Configuration constants for the pixel-to-world converter."""

# ============================================================
# Kalman Filter Parameters
# ============================================================
KF_DOF = 6  # state size [east, north, up, v_east, v_north, v_up]

# Kalman filter noise parameters (tuned empirically)
KF_MEASUREMENT_NOISE_SCALE = 100.0  # Measurement noise covariance scale factor (R = scale * I)
KF_PROCESS_NOISE_SCALE = 1.0        # Process noise covariance scale factor (Q = scale * I)
KF_INITIAL_COVARIANCE_SCALE = 1.0   # Initial state covariance scale factor (P = scale * I)

# ============================================================
# Camera Hardware Specifications
# ============================================================
FOCAL_LENGTH = 0.0088  # distance from camera origin (aperture) to inverted image plane in meters (8.8mm)
SENSOR_WIDTH = 0.0132  # 13.2mm - sensor width in meters

# ============================================================
# Gimbal Parameters
# ============================================================
CONVERSION_FACTOR = 10.0  # Raw gimbal angles are tenths of a degree

# ============================================================
# Trajectory Processing Parameters
# ============================================================
VELOCITY_BUFFER_SIZE = 60  # Number of frames for velocity averaging
POSITION_BUFFER_SIZE = 1   # Number of frames for position averaging
MAX_VELOCITY = 10.0        # Maximum velocity threshold in m/s (larger velocities are clamped)

# ============================================================
# Projection Tolerances
# ============================================================
RAY_PARALLEL_TOLERANCE = 1e-9  # Ray direction z (per unit of optical-axis depth) treated as parallel to the ground
