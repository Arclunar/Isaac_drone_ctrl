# Copyright (c) 2025
# Based on PX4 Autopilot rate_control library
# SPDX-License-Identifier: BSD-3-Clause

"""
PX4-style PID rate controller for body rates control.

This module implements a PID controller with:
- Proportional, Integral, and Derivative gains
- Anti-windup with integral limits
- Anti-windup with saturation feedback
- Feedforward term
- I-term reduction for large errors
"""

from __future__ import annotations
from typing import Sequence
import torch


class PX4RateController:
    """
    PID 3-axis angular rate controller based on PX4 implementation.
    
    Computes body torques to drive measured angular rates towards commanded rates.
    Includes integral anti-windup, derivative term on angular acceleration,
    and optional feedforward.
    """

    def __init__(
        self,
        num_envs: int,
        p_gains: Sequence[float],
        i_gains: Sequence[float],
        d_gains: Sequence[float],
        i_limits: Sequence[float],
        ff_gains: Sequence[float] | None = None,
        max_rate_error_for_i_reduction: float = 400.0,  # degrees
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize PX4-style rate controller.

        Args:
            num_envs: Number of parallel environments
            p_gains: Proportional gains [roll, pitch, yaw]
            i_gains: Integral gains [roll, pitch, yaw]
            d_gains: Derivative gains [roll, pitch, yaw]
            i_limits: Maximum absolute integral values [roll, pitch, yaw]
            ff_gains: Feedforward gains [roll, pitch, yaw], defaults to [0, 0, 0]
            max_rate_error_for_i_reduction: Rate error threshold (deg) for I reduction
            device: Torch device
            dtype: Torch dtype
        """
        if len(p_gains) != 3 or len(i_gains) != 3 or len(d_gains) != 3 or len(i_limits) != 3:
            raise ValueError("p_gains, i_gains, d_gains and i_limits must have length 3.")

        self.num_envs = num_envs
        self.device = device
        self.dtype = dtype

        # Gains
        self._gain_p = torch.tensor(p_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._gain_i = torch.tensor(i_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._gain_d = torch.tensor(d_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._lim_int = torch.tensor(i_limits, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()

        if ff_gains is None:
            ff_gains = [0.0, 0.0, 0.0]
        self._gain_ff = torch.tensor(ff_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()

        # I-term reduction parameter (convert degrees to radians)
        self._max_rate_error_for_i_reduction = torch.deg2rad(
            torch.tensor(max_rate_error_for_i_reduction, dtype=dtype, device=device)
        )

        # State
        self._rate_int = torch.zeros(num_envs, 3, dtype=dtype, device=device)

        # Saturation flags from control allocator (for anti-windup)
        self._saturation_positive = torch.zeros(num_envs, 3, dtype=torch.bool, device=device)
        self._saturation_negative = torch.zeros(num_envs, 3, dtype=torch.bool, device=device)

        # Debug/logging
        self._last_rate_error = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        self._last_torque = torch.zeros(num_envs, 3, dtype=dtype, device=device)

    def set_saturation_status(
        self,
        saturation_positive: torch.Tensor,
        saturation_negative: torch.Tensor,
    ) -> None:
        """
        Set saturation status from control allocator for anti-windup.

        Args:
            saturation_positive: (num_envs, 3) bool tensor, True if saturated positive
            saturation_negative: (num_envs, 3) bool tensor, True if saturated negative
        """
        self._saturation_positive[:] = saturation_positive
        self._saturation_negative[:] = saturation_negative

    def update(
        self,
        current_rates: torch.Tensor,
        desired_rates: torch.Tensor,
        angular_accel: torch.Tensor,
        dt: float,
        landed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Run one control loop cycle.

        Args:
            current_rates: (num_envs, 3) current body rates [rad/s]
            desired_rates: (num_envs, 3) desired body rates [rad/s]
            angular_accel: (num_envs, 3) angular acceleration [rad/s^2]
            dt: time step [s]
            landed: (num_envs,) bool tensor, True if landed (disables integral)

        Returns:
            (num_envs, 3) normalized torque command [-1, 1]
        """
        # Compute rate error
        rate_error = desired_rates - current_rates
        self._last_rate_error[:] = rate_error

        # PID control with feedforward
        # torque = P * error + I - D * accel + FF * setpoint
        torque = (
            self._gain_p * rate_error
            + self._rate_int
            - self._gain_d * angular_accel
            + self._gain_ff * desired_rates
        )

        self._last_torque[:] = torque

        # Update integral only if not landed
        if landed is None:
            self._update_integral(rate_error, dt)
        else:
            # Only update for robots that are not landed
            mask = ~landed.unsqueeze(-1)  # (num_envs, 1)
            self._update_integral(rate_error, dt, mask)

        return torque

    def _update_integral(
        self,
        rate_error: torch.Tensor,
        dt: float,
        update_mask: torch.Tensor | None = None,
    ) -> None:
        """
        Update integral term with anti-windup.

        Implements:
        - Saturation-based anti-windup (conditional integration)
        - I-term reduction for large errors
        - Integral clamping

        Args:
            rate_error: (num_envs, 3) rate error [rad/s]
            dt: time step [s]
            update_mask: (num_envs, 3) bool mask, only update where True
        """
        # Anti-windup: prevent further integration if saturated
        # If saturated positive, don't integrate positive errors
        # If saturated negative, don't integrate negative errors
        error_for_integration = rate_error.clone()

        # Prevent further positive control saturation
        error_for_integration = torch.where(
            self._saturation_positive,
            torch.min(error_for_integration, torch.zeros_like(error_for_integration)),
            error_for_integration,
        )

        # Prevent further negative control saturation
        error_for_integration = torch.where(
            self._saturation_negative,
            torch.max(error_for_integration, torch.zeros_like(error_for_integration)),
            error_for_integration,
        )

        # I-term reduction: reduce I gain with increasing rate error
        # This counteracts integral windup during large setpoint changes (e.g., flips)
        # Formula: i_factor = max(0, 1 - (error / max_error)^2)
        # With max_error=400deg: up to 100deg error -> i_factor ~1, 200deg -> i_factor ~0.75
        i_factor = rate_error / self._max_rate_error_for_i_reduction
        i_factor = torch.clamp(1.0 - i_factor * i_factor, min=0.0)

        # Integrate
        rate_i = self._rate_int + i_factor * self._gain_i * error_for_integration * dt

        # Clamp integral
        rate_i = torch.clamp(rate_i, -self._lim_int, self._lim_int)

        # Check for finite values
        finite_mask = torch.isfinite(rate_i)
        rate_i = torch.where(finite_mask, rate_i, self._rate_int)

        # Apply update mask if provided
        if update_mask is not None:
            rate_i = torch.where(update_mask, rate_i, self._rate_int)

        self._rate_int[:] = rate_i

    def reset_integral(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset integral term to zero.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        if env_ids is None:
            self._rate_int.zero_()
        else:
            self._rate_int[env_ids] = 0.0

    def reset_integral_axis(self, axis: int, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset integral term for specific axis.

        Args:
            axis: Axis index (0=roll, 1=pitch, 2=yaw)
            env_ids: Environment indices to reset. If None, reset all.
        """
        if axis < 0 or axis >= 3:
            raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

        if env_ids is None:
            self._rate_int[:, axis] = 0.0
        else:
            self._rate_int[env_ids, axis] = 0.0

    def get_integral(self) -> torch.Tensor:
        """Get current integral term."""
        return self._rate_int.clone()

    def get_rate_error(self) -> torch.Tensor:
        """Get last rate error for debugging."""
        return self._last_rate_error.clone()

    def get_torque(self) -> torch.Tensor:
        """Get last computed torque for debugging."""
        return self._last_torque.clone()

    def set_gains(
        self,
        p_gains: Sequence[float] | None = None,
        i_gains: Sequence[float] | None = None,
        d_gains: Sequence[float] | None = None,
        i_limits: Sequence[float] | None = None,
        ff_gains: Sequence[float] | None = None,
    ) -> None:
        """
        Update controller gains.

        Args:
            p_gains: Proportional gains [roll, pitch, yaw]
            i_gains: Integral gains [roll, pitch, yaw]
            d_gains: Derivative gains [roll, pitch, yaw]
            i_limits: Integral limits [roll, pitch, yaw]
            ff_gains: Feedforward gains [roll, pitch, yaw]
        """
        if p_gains is not None:
            self._gain_p[:] = torch.tensor(p_gains, dtype=self.dtype, device=self.device).view(1, 3)
        if i_gains is not None:
            self._gain_i[:] = torch.tensor(i_gains, dtype=self.dtype, device=self.device).view(1, 3)
        if d_gains is not None:
            self._gain_d[:] = torch.tensor(d_gains, dtype=self.dtype, device=self.device).view(1, 3)
        if i_limits is not None:
            self._lim_int[:] = torch.tensor(i_limits, dtype=self.dtype, device=self.device).view(1, 3)
        if ff_gains is not None:
            self._gain_ff[:] = torch.tensor(ff_gains, dtype=self.dtype, device=self.device).view(1, 3)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset controller state.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        self.reset_integral(env_ids)
        if env_ids is None:
            self._saturation_positive.zero_()
            self._saturation_negative.zero_()
        else:
            self._saturation_positive[env_ids] = False
            self._saturation_negative[env_ids] = False
