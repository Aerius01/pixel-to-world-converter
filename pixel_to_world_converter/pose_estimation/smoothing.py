"""Kalman filter and RTS smoother loop drivers for the camera position."""

import numpy as np
from numpy.typing import NDArray

from ..config import KF_DOF, KF_INITIAL_COVARIANCE_SCALE, KF_MEASUREMENT_NOISE_SCALE, KF_PROCESS_NOISE_SCALE
from .kalman import StaticKalmanFilter
from .smoother import RTSSmoother


def _filter_states(
    measurements: NDArray[np.float64], use_measurement: NDArray[np.bool_], frame_duration: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Forward Kalman pass over per-frame ENU measurements [pos, vel]; returns states and variance diagonals."""
    # TODO: Investigate optimal noise attribution for camera pose estimation.
    # ORIGINAL C++ PARAMETERS (main.cpp:127, from master_thesis_project-main-HU):
    #   - pos_variance = POS_VAR * 10 = 6.0      # GPS horizontal position noise
    #   - alt_variance = Z_POS_VAR * 10 = 2.0    # GPS altitude noise
    #   - vel_variance = VEL_VAR * 10 = 2.0      # IMU velocity noise
    #   - out_q = OUTER_Q_FACTOR * 10 = 100.0    # Process noise outer factor
    #   - in_q = INNER_Q_FACTOR = 0.5            # Process noise inner factor (time-adaptive)
    #   - P_initial = INIT_STATE_VAR * I = 10 * I(6)  # Initial covariance
    #   - R: Per-state variances (pos_variance for x,y; alt_variance for z; vel_variance for vx,vy,vz)
    #   - Q: Time-adaptive Q(dt) using in_q and out_q scaling factors
    # The static noise matrices date back to the port from C++ to Python.
    n_frames = len(measurements)
    states = np.zeros((n_frames, KF_DOF))
    variances = np.zeros((n_frames, KF_DOF))

    kalman_filter = StaticKalmanFilter(
        initial_state=measurements[0],
        R=KF_MEASUREMENT_NOISE_SCALE * np.eye(KF_DOF),
        Q=KF_PROCESS_NOISE_SCALE * np.eye(KF_DOF),
        P_initial=KF_INITIAL_COVARIANCE_SCALE * np.eye(KF_DOF),
    )
    for k in range(n_frames):
        if k > 0:
            kalman_filter.predict(frame_duration)
            # Update only when the nearest sensor row is within one frame of the frame time
            if use_measurement[k]:
                kalman_filter.update(measurements[k])
        states[k] = kalman_filter.state
        variances[k] = np.diagonal(kalman_filter.P)
    return states, variances


def _smooth_positions(
    states: NDArray[np.float64], variances: NDArray[np.float64], frame_duration: float
) -> NDArray[np.float64]:
    """Backward RTS pass over the Kalman states; returns the smoothed positions (n_frames, 3)."""
    n_frames = len(states)
    positions = np.zeros((n_frames, 3))
    smoother = RTSSmoother(frame_duration, dof=KF_DOF)
    for k in range(n_frames - 1, -1, -1):
        smoothed_state, _ = smoother.update(states[k], np.diag(variances[k]))
        positions[k] = smoothed_state[:3]
    return positions


def smoothed_positions(
    measurements: NDArray[np.float64], use_measurement: NDArray[np.bool_], frame_duration: float
) -> NDArray[np.float64]:
    """RTS-smoothed positions (n_frames, 3) from per-frame ENU measurements [pos, vel] (n_frames, 6)."""
    states, variances = _filter_states(measurements, use_measurement, frame_duration)
    return _smooth_positions(states, variances, frame_duration)
