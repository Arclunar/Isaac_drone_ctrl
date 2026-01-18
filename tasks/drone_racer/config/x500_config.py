# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""X500 drone configuration matching Gazebo Harmonic model.

This configuration file contains all physical parameters for the X500 quadcopter
to match the PX4 Gazebo Harmonic simulation for sim2sim transfer.

Reference: PX4-Autopilot/Tools/simulation/gz/models/x500_base/model.sdf
"""

from isaaclab.utils import configclass


@configclass
class X500PhysicsConfig:
    """X500 physical parameters from Gazebo Harmonic."""
    
    # Body mass and inertia
    # mass: float = 1.0  # kg
    # """Body mass in kilograms."""
    
    # ixx: float = 0.010833333333333334  # kg·m²
    # """Moment of inertia around X axis."""
    
    # iyy: float = 0.010833333333333334  # kg·m²
    # """Moment of inertia around Y axis."""
    
    # izz: float = 0.020000000000000004  # kg·m²
    # """Moment of inertia around Z axis."""

    mass: float = 2.0  # kg
    """Body mass in kilograms."""
    
    ixx: float = 0.02166666666666667  # kg·m²
    """Moment of inertia around X axis."""
    
    iyy: float = 0.02166666666666667  # kg·m²
    """Moment of inertia around Y axis."""
    
    izz: float = 0.04000000000000001  # kg·m²
    """Moment of inertia around Z axis."""
    
    # Geometry
    arm_length: float = 0.246  # m (≈ 0.246 m)
    """Diagonal distance from center to motor for X-frame quadcopter.
    
    X500 motor positions: (±0.174, ±0.174, z)
    - Moment arm (X or Y projection): 0.174 m
    - Diagonal distance: 0.174 × √2 ≈ 0.246 m
    
    Note: The Allocation class divides this by √2 internally to get the moment arm,
    so we must provide the diagonal distance here to match Gazebo's 0.174m moment arm."""
    
    # Motor parameters (from Gazebo plugin)
    thrust_coeff: float = 8.54858e-06  # N/(rad/s)²
    """Thrust coefficient (motorConstant in Gazebo).
    Converts motor angular velocity squared to thrust: F = thrust_coeff * omega^2"""
    
    moment_constant: float = 0.016  # N·m/N
    """Moment to thrust ratio (momentConstant in Gazebo).
    Used for yaw torque calculation: tau_z = moment_constant * thrust"""
    
    motor_omega_max: float = 1000.0  # rad/s
    """Maximum motor rotor angular velocity."""
    
    motor_tau_up: float = 0.0125  # s
    """Motor time constant when spinning up (acceleration)."""
    
    motor_tau_down: float = 0.025  # s
    """Motor time constant when spinning down (deceleration)."""
    
    rotor_drag_coefficient: float = 8.06428e-05
    """Rotor drag coefficient (rollingMomentCoefficient in Gazebo).
    Used for aerodynamic drag modeling in Gazebo simulation."""
    
    rolling_moment_coefficient: float = 1e-06
    """Rolling moment coefficient."""


@configclass
class X500RateControllerConfig:
    """X500 rate controller PID gains (PX4-style)."""
    
    # PID gains [roll, pitch, yaw]
    rate_p_gains: tuple[float, float, float] = (1.5, 1.5, 1.00)
    """Proportional gains for body-rate controller.
    
    These are scaled values based on PX4 defaults adjusted for X500 inertia:
    - Roll/Pitch (0.15): Good tracking for X500 inertia (~0.011 kg·m²)
    - Yaw (0.30): Higher gain for yaw due to higher inertia (~0.02 kg·m²)
    """
    
    rate_i_gains: tuple[float, float, float] = (0.20, 0.20, 0.20)
    """Integral gains for body-rate controller.
    
    Helps eliminate steady-state error:
    - Roll/Pitch (0.20): Moderate integral action
    - Yaw (0.10): Lower to avoid oscillations
    """
    
    rate_d_gains: tuple[float, float, float] = (0.003, 0.003, 0.002)
    """Derivative gains for body-rate controller.
    
    Improves damping and transient response:
    - Roll/Pitch (0.003): Light damping
    - Yaw (0.001): Minimal D-term to reduce noise sensitivity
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
    
    Prevents integral windup during aggressive maneuvers (flips, etc).
    At 400deg/s error: I-term starts reducing
    """
    
    # Angular acceleration filter (for D-term)
    angular_accel_filter_enabled: bool = True
    """Enable angular acceleration filtering for D-term."""
    
    angular_accel_cutoff_freq_hz: float = 30.0
    """Low-pass filter cutoff frequency for angular acceleration [Hz].
    
    PX4 typical values (IMU_DGYRO_CUTOFF):
    - Smooth flight: 30 Hz
    - Standard: 50 Hz (default)
    - Racing: 60-80 Hz
    """
    
    # Control limits
    max_body_rate: tuple[float, float, float] = (3.0, 3.0, 1.0)
    """Maximum absolute commanded body rates in rad/s [roll, pitch, yaw].
    
    These limits are applied to action commands:
    - Roll/Pitch: 3.0 rad/s (≈172 deg/s) - typical for stable flight
    - Yaw: 1.0 rad/s (≈57 deg/s) - slower yaw for coordination
    """
    
    throttle_limits: tuple[float, float] = (0.0, 1.0)
    """Throttle fraction limits applied after action mapping [min, max].
    
    Normalized throttle range:
    - min: 0.0 (no thrust)
    - max: 1.0 (full thrust)
    """
    
    use_motor_model: bool = True
    """Whether to use motor delay model (first-order lag).
    
    Motor dynamics modeling:
    - True: Apply motor time constants (tau_up, tau_down) for realistic response
    - False: Instant motor response (bypass delay for faster training)
    """


# Create default instances
X500_CONFIG = X500PhysicsConfig()
X500_RATE_CONTROLLER_CONFIG = X500RateControllerConfig()
