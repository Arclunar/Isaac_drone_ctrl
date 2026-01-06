# Copyright (c) 2025
# Integration of PX4-style rate control, allocation, and motor model
# SPDX-License-Identifier: BSD-3-Clause

"""
Complete PX4-style control pipeline for multirotor drones.

Integrates:
1. PX4 rate controller (PID angular rate control)
2. PX4 control allocation (rotor geometry-based allocation)
3. Enhanced motor model (first-order dynamics with RPM support)

Input: desired body rates, current state
Output: actual forces and moments applied to the drone
"""

from __future__ import annotations
from typing import Any
import torch

from .px4_rate_controller import PX4RateController
from .px4_allocation import PX4ControlAllocation
from .px4_motor import PX4MotorModel
from .filters import FirstOrderLowPassFilter


class PX4ControlPipeline:
    """
    Complete control pipeline from rate commands to forces/torques.
    
    Pipeline stages:
    1. Rate Controller: desired_rates -> desired_torques (+ desired_thrust)
    2. Control Allocation: desired_wrench -> motor_thrust_commands
    3. Motor Model: motor_thrust_commands -> actual_motor_thrusts
    4. Wrench Computation: actual_motor_thrusts -> actual_forces_and_torques
    """

    def __init__(
        self,
        num_envs: int,
        dt: float,
        rate_controller_config: dict,
        allocation_config: dict,
        motor_config: dict | None = None,
        angular_accel_filter_config: dict | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize complete control pipeline.

        Args:
            num_envs: Number of parallel environments
            dt: Simulation timestep [s]
            rate_controller_config: Configuration for rate controller:
                - p_gains: [roll, pitch, yaw] P gains
                - i_gains: [roll, pitch, yaw] I gains
                - d_gains: [roll, pitch, yaw] D gains
                - i_limits: [roll, pitch, yaw] integral limits
                - ff_gains: (optional) [roll, pitch, yaw] feedforward gains
            allocation_config: Configuration for control allocation:
                - rotor_config: dict with rotor geometry
                - thrust_normalization: (optional) normalization factor for thrust
            motor_config: Configuration for motor model (optional, can disable dynamics)
            angular_accel_filter_config: Configuration for angular acceleration filter:
                - enabled: (bool) Enable angular acceleration calculation and filtering
                - cutoff_freq_hz: (float) Low-pass filter cutoff frequency [Hz]
                - sample_rate_hz: (optional float) Sample rate, defaults to 1/dt
                If None, angular acceleration filtering is disabled (must be provided externally)
            device: Torch device
            dtype: Torch dtype
        """
        self.num_envs = num_envs
        self.dt = dt
        self.device = device
        self.dtype = dtype

        # Extract rotor config
        self.rotor_config = allocation_config['rotor_config']
        self.num_motors = len(self.rotor_config['positions'])

        # Create rate controller
        self.rate_controller = PX4RateController(
            num_envs=num_envs,
            p_gains=rate_controller_config['p_gains'],
            i_gains=rate_controller_config['i_gains'],
            d_gains=rate_controller_config['d_gains'],
            i_limits=rate_controller_config['i_limits'],
            ff_gains=rate_controller_config.get('ff_gains', None),
            device=device,
            dtype=dtype,
        )

        # Create control allocator
        self.allocator = PX4ControlAllocation(
            num_envs=num_envs,
            rotor_config=self.rotor_config,
            device=device,
            dtype=dtype,
        )

        # Create motor model
        if motor_config is None:
            motor_config = {'use_motor_model': False}
        
        self.motor_model = PX4MotorModel(
            num_envs=num_envs,
            num_motors=self.num_motors,
            dt=dt,
            config=motor_config,
            device=device,
            dtype=dtype,
        )

        # Thrust normalization (for converting normalized thrust to Newtons)
        self.thrust_normalization = allocation_config.get('thrust_normalization', 1.0)

        # Angular acceleration calculation and filtering
        if angular_accel_filter_config is None:
            angular_accel_filter_config = {'enabled': False}
        
        self._angular_accel_enabled = angular_accel_filter_config.get('enabled', False)
        
        if self._angular_accel_enabled:
            # Get filter parameters
            sample_rate_hz = angular_accel_filter_config.get('sample_rate_hz', 1.0 / dt)
            cutoff_freq_hz = angular_accel_filter_config.get('cutoff_freq_hz', 30.0)
            
            # Create low-pass filter for angular acceleration
            self._angular_accel_filter = FirstOrderLowPassFilter(
                num_envs=num_envs,
                num_channels=3,
                sample_rate_hz=sample_rate_hz,
                cutoff_freq_hz=cutoff_freq_hz,
                device=device,
                dtype=dtype,
            )
            
            # Store previous angular velocity for differentiation
            self._angular_velocity_prev = torch.zeros(num_envs, 3, dtype=dtype, device=device)
            self._angular_accel_raw = torch.zeros(num_envs, 3, dtype=dtype, device=device)
            self._angular_accel_filtered = torch.zeros(num_envs, 3, dtype=dtype, device=device)
            
            print(f"Angular acceleration filtering enabled: sample_rate={sample_rate_hz:.1f} Hz, cutoff={cutoff_freq_hz:.1f} Hz")
        else:
            self._angular_accel_filter = None
            print("Angular acceleration filtering disabled (must be provided externally)")

        # Store intermediate values for debugging
        self._last_desired_torques = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        self._last_motor_commands = torch.zeros(num_envs, self.num_motors, dtype=dtype, device=device)
        self._last_actual_thrust = torch.zeros(num_envs, self.num_motors, dtype=dtype, device=device)
        self._last_wrench = torch.zeros(num_envs, 6, dtype=dtype, device=device)

    def compute(
        self,
        desired_rates: torch.Tensor,
        current_rates: torch.Tensor,
        angular_accel: torch.Tensor | None = None,
        desired_thrust: torch.Tensor | None = None,
        landed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute control pipeline from desired rates to actual forces/torques.

        Args:
            desired_rates: (num_envs, 3) desired body rates [rad/s]
            current_rates: (num_envs, 3) current body rates [rad/s]
            angular_accel: (num_envs, 3) angular acceleration [rad/s^2]
                - If None and angular_accel_filter is enabled: computed internally via differentiation
                - If None and angular_accel_filter is disabled: uses zeros (D-term disabled)
            desired_thrust: (num_envs,) desired total thrust [N]
                - If None, uses zero thrust (for rate-only control)
            landed: (num_envs,) bool tensor, True if landed

        Returns:
            forces: (num_envs, 3) total force in body frame [N]
            torques: (num_envs, 3) total torque in body frame [Nm]
        """
        # Compute or validate angular acceleration
        if angular_accel is None:
            if self._angular_accel_enabled:
                # Compute angular acceleration via numerical differentiation and filtering
                angular_accel = self._compute_angular_acceleration(current_rates)
            else:
                # No angular acceleration available, use zeros (D-term will be zero)
                angular_accel = torch.zeros_like(current_rates)
        
        # Handle desired thrust
        if desired_thrust is None:
            desired_thrust = torch.zeros(self.num_envs, dtype=self.dtype, device=self.device)
        
        # Step 1: Rate controller computes desired torques
        desired_torques = self.rate_controller.update(
            current_rates=current_rates,
            desired_rates=desired_rates,
            angular_accel=angular_accel,
            dt=self.dt,
            landed=landed,
        )
        self._last_desired_torques[:] = desired_torques

        # Step 2: Construct desired wrench [torques, thrust_vector]
        # For standard multirotor, thrust is only in Z direction (body frame)
        desired_wrench = torch.zeros(self.num_envs, 6, dtype=self.dtype, device=self.device)
        desired_wrench[:, 0:3] = desired_torques  # Roll, Pitch, Yaw torques
        desired_wrench[:, 5] = desired_thrust  # Thrust in -Z direction (upward)

        # Step 3: Control allocation computes motor thrust commands
        motor_thrust_normalized, achieved_wrench, sat_pos, sat_neg = self.allocator.allocate(
            desired_wrench=desired_wrench,
            min_thrust=0.0,
            max_thrust=1.0,
        )
        self._last_motor_commands[:] = motor_thrust_normalized

        # Feedback saturation status to rate controller for anti-windup
        self.rate_controller.set_saturation_status(sat_pos, sat_neg)

        # Step 4: Convert normalized thrust to actual thrust [N]
        motor_thrust_newtons = motor_thrust_normalized * self.thrust_normalization

        # Step 5: Motor model applies dynamics
        actual_motor_thrust = self.motor_model.update(motor_thrust_newtons)
        self._last_actual_thrust[:] = actual_motor_thrust

        # Step 6: Compute actual wrench from actual motor thrusts
        # Convert back to normalized for wrench computation
        actual_motor_thrust_normalized = actual_motor_thrust / self.thrust_normalization
        actual_wrench = self.allocator.motor_thrust_to_wrench(actual_motor_thrust_normalized)
        self._last_wrench[:] = actual_wrench

        # Extract forces and torques
        torques = actual_wrench[:, 0:3]  # [Nm]
        thrust_vector = actual_wrench[:, 3:6] * self.thrust_normalization  # [N]

        return thrust_vector, torques

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset control pipeline state.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        self.rate_controller.reset(env_ids)
        self.motor_model.reset(env_ids)
        
        if self._angular_accel_enabled:
            # Reset angular acceleration filter and state
            if env_ids is None:
                self._angular_velocity_prev.zero_()
                self._angular_accel_raw.zero_()
                self._angular_accel_filtered.zero_()
                self._angular_accel_filter.reset()
            else:
                self._angular_velocity_prev[env_ids] = 0.0
                self._angular_accel_raw[env_ids] = 0.0
                self._angular_accel_filtered[env_ids] = 0.0
                self._angular_accel_filter.reset(env_ids)

    def _compute_angular_acceleration(self, current_rates: torch.Tensor) -> torch.Tensor:
        """
        Compute angular acceleration via numerical differentiation and low-pass filtering.
        
        Follows PX4's VehicleAngularVelocity module approach:
        1. Numerical differentiation: alpha = (omega[k] - omega[k-1]) / dt
        2. Low-pass filtering to reduce noise amplification
        
        Args:
            current_rates: (num_envs, 3) current angular velocity [rad/s]
            
        Returns:
            (num_envs, 3) filtered angular acceleration [rad/s^2]
        """
        # Compute raw angular acceleration via numerical differentiation
        inverse_dt = 1.0 / self.dt
        self._angular_accel_raw[:] = (current_rates - self._angular_velocity_prev) * inverse_dt
        
        # Apply low-pass filter to reduce noise
        self._angular_accel_filtered[:] = self._angular_accel_filter.update(self._angular_accel_raw)
        
        # Update previous angular velocity for next iteration
        self._angular_velocity_prev[:] = current_rates
        
        return self._angular_accel_filtered

    def set_angular_accel_filter_cutoff(self, cutoff_freq_hz: float) -> None:
        """
        Update angular acceleration filter cutoff frequency.
        
        Args:
            cutoff_freq_hz: New cutoff frequency [Hz]
        """
        if self._angular_accel_enabled:
            sample_rate_hz = 1.0 / self.dt
            self._angular_accel_filter.set_cutoff_frequency(sample_rate_hz, cutoff_freq_hz)
            print(f"Angular acceleration filter cutoff updated to {cutoff_freq_hz:.1f} Hz")
        else:
            print("Warning: Angular acceleration filtering is disabled")

    def get_debug_info(self) -> dict[str, torch.Tensor]:
        """
        Get debug information from all pipeline stages.

        Returns:
            Dictionary with:
                - rate_error: from rate controller
                - desired_torques: from rate controller
                - motor_commands: from allocator (normalized)
                - actual_thrust: from motor model (Newtons)
                - actual_wrench: final wrench [torques, thrust_vector]
                - integral: integral term from rate controller
                - angular_accel_raw: (if enabled) raw angular acceleration from differentiation
                - angular_accel_filtered: (if enabled) filtered angular acceleration
        """
        debug_info = {
            'rate_error': self.rate_controller.get_rate_error(),
            'desired_torques': self._last_desired_torques.clone(),
            'motor_commands_normalized': self._last_motor_commands.clone(),
            'actual_motor_thrust': self._last_actual_thrust.clone(),
            'actual_wrench': self._last_wrench.clone(),
            'controller_integral': self.rate_controller.get_integral(),
        }
        
        if self._angular_accel_enabled:
            debug_info['angular_accel_raw'] = self._angular_accel_raw.clone()
            debug_info['angular_accel_filtered'] = self._angular_accel_filtered.clone()
        
        return debug_info

    @staticmethod
    def from_config(
        num_envs: int,
        dt: float,
        robot_config_name: str = "generic_quad",
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "PX4ControlPipeline":
        """
        Create control pipeline from configuration files.

        Args:
            num_envs: Number of parallel environments
            dt: Simulation timestep [s]
            robot_config_name: Name of robot configuration
                - "generic_quad" or "generic"
                - "crazyflie" or "cf2"
                - "racing" or "racing_drone"
                - "large_quad" or "large"
            device: Torch device
            dtype: Torch dtype

        Returns:
            Configured PX4ControlPipeline instance
        """
        from .config import get_robot_config, get_control_config

        # Get configurations
        robot_cfg = get_robot_config(robot_config_name)
        control_cfg = get_control_config(robot_config_name)

        # Build rotor configuration
        if robot_cfg.rotor_configuration == "quad_x":
            rotor_config = PX4ControlAllocation.create_quad_x_config(
                arm_length=robot_cfg.arm_length,
                thrust_coef=robot_cfg.thrust_coef,
                moment_ratio=robot_cfg.moment_ratio,
            )
        elif robot_cfg.rotor_configuration == "quad_plus":
            rotor_config = PX4ControlAllocation.create_quad_plus_config(
                arm_length=robot_cfg.arm_length,
                thrust_coef=robot_cfg.thrust_coef,
                moment_ratio=robot_cfg.moment_ratio,
            )
        else:
            raise ValueError(f"Unknown rotor configuration: {robot_cfg.rotor_configuration}")

        # Override motor directions if specified
        if hasattr(robot_cfg, 'motor_directions') and robot_cfg.motor_directions:
            rotor_config['directions'] = robot_cfg.motor_directions

        # Prepare configs in the format expected by __init__
        rate_controller_config = {
            'p_gains': control_cfg.rate_controller.p_gains,
            'i_gains': control_cfg.rate_controller.i_gains,
            'd_gains': control_cfg.rate_controller.d_gains,
            'i_limits': control_cfg.rate_controller.i_limits,
            'ff_gains': control_cfg.rate_controller.ff_gains,
        }

        allocation_config = {
            'rotor_config': rotor_config,
            'thrust_normalization': control_cfg.allocation.thrust_normalization,
        }

        motor_config = {
            'use_motor_model': control_cfg.motor_model.use_motor_model,
            'use_rps': control_cfg.motor_model.use_rps,
            'integration_scheme': control_cfg.motor_model.integration_scheme,
            'min_thrust': control_cfg.motor_model.min_thrust,
            'max_thrust': control_cfg.motor_model.max_thrust,
            'max_thrust_rate': control_cfg.motor_model.max_thrust_rate,
            'motor_time_constant_increasing': control_cfg.motor_model.motor_time_constant_increasing,
            'motor_time_constant_decreasing': control_cfg.motor_model.motor_time_constant_decreasing,
            'motor_thrust_constant': control_cfg.motor_model.motor_thrust_constant,
            'use_discrete_approximation': control_cfg.motor_model.use_discrete_approximation,
        }

        # Angular acceleration filter config (if available in control_cfg)
        angular_accel_filter_config = None
        if hasattr(control_cfg, 'angular_accel_filter'):
            angular_accel_filter_config = {
                'enabled': control_cfg.angular_accel_filter.enabled,
                'cutoff_freq_hz': control_cfg.angular_accel_filter.cutoff_freq_hz,
                'sample_rate_hz': control_cfg.angular_accel_filter.get_sample_rate(dt),
            }

        return PX4ControlPipeline(
            num_envs=num_envs,
            dt=dt,
            rate_controller_config=rate_controller_config,
            allocation_config=allocation_config,
            motor_config=motor_config,
            angular_accel_filter_config=angular_accel_filter_config,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def create_default_quad_x_config(
        arm_length: float = 0.17,
        mass: float = 1.0,
        inertia: list[float] = None,
        max_thrust_per_motor: float = 5.0,
    ) -> dict[str, Any]:
        """
        Create default configuration for a quad-X drone.

        Args:
            arm_length: Distance from center to motor [m]
            mass: Drone mass [kg]
            inertia: Moment of inertia [Ixx, Iyy, Izz] [kg*m^2]
            max_thrust_per_motor: Maximum thrust per motor [N]

        Returns:
            Dictionary with rate_controller_config, allocation_config, motor_config
        """
        if inertia is None:
            # Estimate inertia for a quad with given arm length and mass
            # Approximation: I = m * r^2 for point masses
            inertia = [mass * arm_length**2 / 4.0] * 3

        # Rate controller gains (tuned for aggressive flight)
        # These are typical PX4 values scaled by inertia
        rate_controller_config = {
            'p_gains': [
                0.15 * inertia[0],  # Roll
                0.15 * inertia[1],  # Pitch
                0.30 * inertia[2],  # Yaw (typically higher)
            ],
            'i_gains': [
                0.20 * inertia[0],
                0.20 * inertia[1],
                0.10 * inertia[2],
            ],
            'd_gains': [
                0.003 * inertia[0],
                0.003 * inertia[1],
                0.001 * inertia[2],
            ],
            'i_limits': [0.3, 0.3, 0.4],  # Maximum integral contribution
            'ff_gains': [0.0, 0.0, 0.0],  # No feedforward by default
        }

        # Control allocation
        rotor_config = PX4ControlAllocation.create_quad_x_config(
            arm_length=arm_length,
            thrust_coef=1.0,  # Normalized
            moment_ratio=0.016,  # Typical value for small quads (torque/thrust ratio)
        )

        allocation_config = {
            'rotor_config': rotor_config,
            'thrust_normalization': max_thrust_per_motor * 4,  # Total max thrust
        }

        # Motor model
        motor_config = {
            'use_motor_model': True,
            'use_rps': True,  # Use RPM-based dynamics
            'integration_scheme': 'rk4',
            'min_thrust': 0.0,
            'max_thrust': max_thrust_per_motor,
            'max_thrust_rate': max_thrust_per_motor * 50.0,  # 50x per second
            'motor_time_constant_increasing': 0.02,  # 20ms
            'motor_time_constant_decreasing': 0.01,  # 10ms (faster when decreasing)
            'motor_thrust_constant': 1e-5,  # F = k_t * omega^2
            'use_discrete_approximation': True,
        }

        return {
            'rate_controller_config': rate_controller_config,
            'allocation_config': allocation_config,
            'motor_config': motor_config,
        }

    @staticmethod
    def create_crazyflie_config() -> dict[str, Any]:
        """
        Create configuration for Crazyflie 2.x drone.

        Returns:
            Dictionary with rate_controller_config, allocation_config, motor_config
        """
        # Crazyflie 2.x parameters
        mass = 0.027  # kg
        arm_length = 0.046 / 2  # m (motor-to-motor distance is 46mm)
        max_thrust_per_motor = 0.16  # N (total ~0.64N for 4 motors)

        # Crazyflie inertia (from literature)
        inertia = [1.66e-5, 1.66e-5, 2.92e-5]  # kg*m^2

        # PX4-style gains for Crazyflie
        rate_controller_config = {
            'p_gains': [0.00025, 0.00025, 0.0005],  # Adjusted for Crazyflie
            'i_gains': [0.0005, 0.0005, 0.0003],
            'd_gains': [1e-6, 1e-6, 0.0],
            'i_limits': [0.5, 0.5, 0.5],
            'ff_gains': [0.0, 0.0, 0.0],
        }

        rotor_config = PX4ControlAllocation.create_quad_x_config(
            arm_length=arm_length,
            thrust_coef=1.0,
            moment_ratio=0.005964,  # Crazyflie specific value
        )

        allocation_config = {
            'rotor_config': rotor_config,
            'thrust_normalization': max_thrust_per_motor * 4,
        }

        motor_config = {
            'use_motor_model': True,
            'use_rps': True,
            'integration_scheme': 'rk4',
            'min_thrust': 0.0,
            'max_thrust': max_thrust_per_motor,
            'max_thrust_rate': max_thrust_per_motor * 100.0,
            'motor_time_constant_increasing': 0.015,  # Fast motors
            'motor_time_constant_decreasing': 0.008,
            'motor_thrust_constant': 2.3e-8,  # Crazyflie motor constant
            'use_discrete_approximation': True,
        }

        return {
            'rate_controller_config': rate_controller_config,
            'allocation_config': allocation_config,
            'motor_config': motor_config,
        }
