# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""C5 Lidar drone configuration.

This configuration file contains all physical parameters for the C5 quadcopter
with lidar sensor integration for autonomous navigation and collision avoidance.
"""

from isaaclab.utils import configclass


@configclass
class C5LidarPhysicsConfig:
    """C5 Lidar physical parameters."""
    
    # Body mass and inertia (including lidar payload)
    mass: float = 1.0  # kg
    """Body mass in kilograms (including lidar sensor)."""
    
    ixx: float = 0.0108  # kg·m²
    """Moment of inertia around X axis."""
    
    iyy: float = 0.0108  # kg·m²
    """Moment of inertia around Y axis."""
    
    izz: float = 0.02000000000000001  # kg·m²
    """Moment of inertia around Z axis."""
    
    # Geometry
    arm_length: float = 0.246 # m
    """Diagonal distance from center to motor for X-frame quadcopter.
    
    C5 motor positions: (±0.155, ±0.155, z)
    - Moment arm (X or Y projection): 0.155 m
    - Diagonal distance: 0.155 × √2 ≈ 0.220 m
    
    Note: The Allocation class divides this by √2 internally to get the moment arm."""
    
    # Motor parameters
    thrust_coeff: float = 8.54858e-06  # N/(rad/s)²
    """Thrust coefficient.
    Converts motor angular velocity squared to thrust: F = thrust_coeff * omega^2"""
    
    moment_constant: float = 0.016  # N·m/N
    """Moment to thrust ratio.
    Used for yaw torque calculation: tau_z = moment_constant * thrust"""
    
    motor_omega_max: float = 1000.0  # rad/s
    """Maximum motor rotor angular velocity."""
    
    motor_tau_up: float = 0.0125  # s
    """Motor time constant when spinning up (acceleration)."""
    
    motor_tau_down: float = 0.025  # s
    """Motor time constant when spinning down (deceleration)."""
    
    rotor_drag_coefficient: float = 8.06428e-05
    """Rotor drag coefficient for aerodynamic drag modeling."""
    
    rolling_moment_coefficient: float = 1e-06
    """Rolling moment coefficient."""


@configclass
class C5LidarRateControllerConfig:
    """C5 Lidar rate controller PID gains."""
    
    # PID gains [roll, pitch, yaw]
    rate_p_gains: tuple[float, float, float] = (1.50, 1.50, 1.00)
    """Proportional gains for body-rate controller.
    """
    
    rate_i_gains: tuple[float, float, float] = (0.20, 0.20, 0.20)
    """Integral gains for body-rate controller.
    
    Helps eliminate steady-state error:
    - Roll/Pitch (0.18): Moderate integral action
    - Yaw (0.15): Slightly lower to avoid oscillations
    """
    
    rate_d_gains: tuple[float, float, float] = (0.003, 0.003, 0.002)
    """Derivative gains for body-rate controller.
    
    Improves damping and transient response:
    - Roll/Pitch (0.003): Light damping
    - Yaw (0.002): Minimal D-term to reduce noise sensitivity
    """
    
    rate_i_limits: tuple[float, float, float] = (0.3, 0.3, 0.4)
    """Maximum absolute integral values [roll, pitch, yaw].
    
    Anti-windup limits:
    - Roll/Pitch: ±0.3 N·m
    - Yaw: ±0.4 N·m (higher due to larger inertia)
    """
    
    rate_ff_gains: tuple[float, float, float] | None = None
    """Feedforward gains [roll, pitch, yaw]. Default: (0, 0, 0)."""
    
    max_rate_error_for_i_reduction: float = 400.0
    """Rate error threshold (degrees) for I-term reduction.
    
    Prevents integral windup during aggressive maneuvers.
    At 400deg/s error: I-term starts reducing
    """
    
    # Angular acceleration filter (for D-term)
    angular_accel_filter_enabled: bool = True
    """Enable angular acceleration filtering for D-term."""
    
    angular_accel_cutoff_freq_hz: float = 30.0
    """Low-pass filter cutoff frequency for angular acceleration [Hz].
    """
    
    # Control limits
    max_body_rate: tuple[float, float, float] = (3.0, 3.0, 1.0)
    """Maximum absolute commanded body rates in rad/s [roll, pitch, yaw].
    """
    
    throttle_limits: tuple[float, float] = (0.0, 0.58)
    """Throttle fraction limits applied after action mapping [min, max].
    """
    
    use_motor_model: bool = True
    """Whether to use motor delay model (first-order lag).
    
    Motor dynamics modeling:
    - True: Apply motor time constants (tau_up, tau_down) for realistic response
    - False: Instant motor response (bypass delay for faster training)
    """


# Create default instances
C5_LIDAR_CONFIG = C5LidarPhysicsConfig()
C5_LIDAR_RATE_CONTROLLER_CONFIG = C5LidarRateControllerConfig()
