# Copyright (c) 2025
# Based on aerial_gym_simulator motor model
# SPDX-License-Identifier: BSD-3-Clause

"""
Enhanced motor dynamics model based on aerial_gym_simulator.

Supports:
- First-order motor dynamics with time constants
- RPM-based and thrust-based modes
- Euler and RK4 integration
- Asymmetric time constants (increasing vs decreasing)
- Motor thrust limits and rate limits
"""

from __future__ import annotations
from typing import Literal
import torch


class PX4MotorModel:
    """
    Motor dynamics model with first-order response.
    
    Based on aerial_gym_simulator/aerial_gym/control/motor_model.py
    Converts desired motor thrust/rpm to actual thrust considering:
    - Motor time constants (different for increasing/decreasing)
    - Rate limits
    - Thrust-to-RPM conversion if using RPM mode
    """

    def __init__(
        self,
        num_envs: int,
        num_motors: int,
        dt: float,
        config: dict | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize motor model.

        Args:
            num_envs: Number of parallel environments
            num_motors: Number of motors per robot
            dt: Simulation timestep [s]
            config: Configuration dictionary with keys:
                - use_motor_model: bool, whether to use motor dynamics (default: True)
                - use_rps: bool, use revolutions-per-second mode (default: False)
                - integration_scheme: 'euler' or 'rk4' (default: 'rk4')
                - min_thrust: minimum motor thrust [N] (default: 0.0)
                - max_thrust: maximum motor thrust [N] (default: 10.0)
                - max_thrust_rate: maximum thrust rate [N/s] (default: 100.0)
                - motor_time_constant_increasing: time constant when increasing [s] (default: 0.02)
                - motor_time_constant_decreasing: time constant when decreasing [s] (default: 0.01)
                - motor_thrust_constant: thrust coefficient for RPM mode (default: 1e-5)
                - use_discrete_approximation: use discrete mixing factor (default: True)
            device: Torch device
            dtype: Torch dtype
        """
        self.num_envs = num_envs
        self.num_motors = num_motors
        self.dt = dt
        self.device = device
        self.dtype = dtype

        # Default configuration
        default_config = {
            'use_motor_model': True,
            'use_rps': False,
            'integration_scheme': 'rk4',
            'min_thrust': 0.0,
            'max_thrust': 10.0,
            'max_thrust_rate': 100.0,
            'motor_time_constant_increasing': 0.02,
            'motor_time_constant_decreasing': 0.01,
            'motor_thrust_constant': 1e-5,
            'use_discrete_approximation': True,
        }

        if config is not None:
            default_config.update(config)
        self.config = default_config

        self.use_motor_model = self.config['use_motor_model']
        self.use_rps = self.config['use_rps']
        self.integration_scheme = self.config['integration_scheme']

        if self.integration_scheme not in ['euler', 'rk4']:
            raise ValueError(f"integration_scheme must be 'euler' or 'rk4', got {self.integration_scheme}")

        # Motor parameters
        self.min_thrust = torch.tensor(
            self.config['min_thrust'], dtype=dtype, device=device
        ).expand(num_envs, num_motors)

        self.max_thrust = torch.tensor(
            self.config['max_thrust'], dtype=dtype, device=device
        ).expand(num_envs, num_motors)

        self.max_rate = torch.tensor(
            self.config['max_thrust_rate'], dtype=dtype, device=device
        ).expand(num_envs, num_motors)

        # Time constants (can be different for increasing/decreasing)
        self.tau_increasing = torch.tensor(
            self.config['motor_time_constant_increasing'], dtype=dtype, device=device
        ).expand(num_envs, num_motors)

        self.tau_decreasing = torch.tensor(
            self.config['motor_time_constant_decreasing'], dtype=dtype, device=device
        ).expand(num_envs, num_motors)

        # Thrust constant for RPM mode (F = k_t * omega^2)
        if self.use_rps:
            self.thrust_constant = torch.tensor(
                self.config['motor_thrust_constant'], dtype=dtype, device=device
            ).expand(num_envs, num_motors)

        # Mixing factor function
        if self.config['use_discrete_approximation']:
            self.mixing_factor_fn = self._discrete_mixing_factor
        else:
            self.mixing_factor_fn = self._continuous_mixing_factor

        # State
        self.current_thrust = torch.zeros(num_envs, num_motors, dtype=dtype, device=device)

        # Initialize with random values
        self.reset()

    def update(self, desired_thrust: torch.Tensor) -> torch.Tensor:
        """
        Update motor dynamics and return actual thrust.

        Args:
            desired_thrust: (num_envs, num_motors) desired motor thrust [N]

        Returns:
            (num_envs, num_motors) actual motor thrust [N]
        """
        if not self.use_motor_model:
            # No dynamics, just clamp
            self.current_thrust[:] = torch.clamp(desired_thrust, self.min_thrust, self.max_thrust)
            return self.current_thrust

        # Clamp reference
        desired_thrust = torch.clamp(desired_thrust, self.min_thrust, self.max_thrust)

        # Compute thrust error
        thrust_error = desired_thrust - self.current_thrust

        # Select time constant based on direction of change
        # If current and error have opposite signs, we're slowing down (use decreasing tau)
        tau = torch.where(
            torch.sign(self.current_thrust) * torch.sign(thrust_error) < 0,
            self.tau_decreasing,
            self.tau_increasing,
        )

        # Compute mixing factor
        mixing_factor = self.mixing_factor_fn(tau)

        # Update based on mode
        if self.use_rps:
            if self.integration_scheme == 'euler':
                self.current_thrust[:] = self._update_with_rpm_euler(
                    desired_thrust, self.current_thrust, mixing_factor
                )
            else:  # rk4
                self.current_thrust[:] = self._update_with_rpm_rk4(
                    desired_thrust, self.current_thrust, mixing_factor
                )
        else:
            if self.integration_scheme == 'euler':
                self.current_thrust[:] = self._update_with_thrust_euler(
                    desired_thrust, self.current_thrust, mixing_factor
                )
            else:  # rk4
                self.current_thrust[:] = self._update_with_thrust_rk4(
                    desired_thrust, self.current_thrust, mixing_factor
                )

        return self.current_thrust

    def _discrete_mixing_factor(self, tau: torch.Tensor) -> torch.Tensor:
        """Discrete-time mixing factor."""
        return 1.0 / (self.dt + tau)

    def _continuous_mixing_factor(self, tau: torch.Tensor) -> torch.Tensor:
        """Continuous-time mixing factor."""
        return 1.0 / tau

    def _motor_rate(self, error: torch.Tensor, mixing_factor: torch.Tensor) -> torch.Tensor:
        """Compute rate of change with rate limiting."""
        return torch.clamp(mixing_factor * error, -self.max_rate, self.max_rate)

    def _update_with_thrust_euler(
        self,
        desired_thrust: torch.Tensor,
        current_thrust: torch.Tensor,
        mixing_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Update thrust with Euler integration."""
        error = desired_thrust - current_thrust
        rate = self._motor_rate(error, mixing_factor)
        return current_thrust + rate * self.dt

    def _update_with_thrust_rk4(
        self,
        desired_thrust: torch.Tensor,
        current_thrust: torch.Tensor,
        mixing_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Update thrust with RK4 integration."""
        error = desired_thrust - current_thrust

        k1 = self._motor_rate(error, mixing_factor)
        k2 = self._motor_rate(error + 0.5 * self.dt * k1, mixing_factor)
        k3 = self._motor_rate(error + 0.5 * self.dt * k2, mixing_factor)
        k4 = self._motor_rate(error + self.dt * k3, mixing_factor)

        thrust_increment = (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return current_thrust + thrust_increment

    def _update_with_rpm_euler(
        self,
        desired_thrust: torch.Tensor,
        current_thrust: torch.Tensor,
        mixing_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Update thrust via RPM with Euler integration."""
        # Convert thrust to RPM: omega = sqrt(F / k_t)
        current_rpm = torch.sqrt(torch.clamp(current_thrust / self.thrust_constant, min=0.0))
        desired_rpm = torch.sqrt(torch.clamp(desired_thrust / self.thrust_constant, min=0.0))

        rpm_error = desired_rpm - current_rpm
        rpm_rate = self._motor_rate(rpm_error, mixing_factor)
        new_rpm = current_rpm + rpm_rate * self.dt

        # Convert back to thrust: F = k_t * omega^2
        return self.thrust_constant * new_rpm ** 2

    def _update_with_rpm_rk4(
        self,
        desired_thrust: torch.Tensor,
        current_thrust: torch.Tensor,
        mixing_factor: torch.Tensor,
    ) -> torch.Tensor:
        """Update thrust via RPM with RK4 integration."""
        current_rpm = torch.sqrt(torch.clamp(current_thrust / self.thrust_constant, min=0.0))
        desired_rpm = torch.sqrt(torch.clamp(desired_thrust / self.thrust_constant, min=0.0))

        rpm_error = desired_rpm - current_rpm

        k1 = self._motor_rate(rpm_error, mixing_factor)
        k2 = self._motor_rate(rpm_error + 0.5 * self.dt * k1, mixing_factor)
        k3 = self._motor_rate(rpm_error + 0.5 * self.dt * k2, mixing_factor)
        k4 = self._motor_rate(rpm_error + self.dt * k3, mixing_factor)

        rpm_increment = (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        new_rpm = current_rpm + rpm_increment

        return self.thrust_constant * new_rpm ** 2

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset motor state to random initial values.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        if env_ids is None:
            # Initialize with random thrust between min and max
            self.current_thrust[:] = torch.rand(
                self.num_envs, self.num_motors, dtype=self.dtype, device=self.device
            ) * (self.max_thrust - self.min_thrust) + self.min_thrust
        else:
            self.current_thrust[env_ids] = torch.rand(
                len(env_ids), self.num_motors, dtype=self.dtype, device=self.device
            ) * (self.max_thrust[env_ids] - self.min_thrust[env_ids]) + self.min_thrust[env_ids]

    def get_current_thrust(self) -> torch.Tensor:
        """Get current motor thrust."""
        return self.current_thrust.clone()

    def get_current_rpm(self) -> torch.Tensor:
        """Get current motor RPM (only meaningful if use_rps=True)."""
        if self.use_rps:
            return torch.sqrt(torch.clamp(self.current_thrust / self.thrust_constant, min=0.0))
        else:
            raise RuntimeError("get_current_rpm() only available when use_rps=True")
