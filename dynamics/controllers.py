from __future__ import annotations

from typing import Sequence

import torch
import math


class FirstOrderLowPassFilter:
    """
    First-order low-pass filter for sensor data processing.
    
    Implements exponential moving average filter:
    y[k] = alpha * x[k] + (1 - alpha) * y[k-1]
    
    where alpha = dt / (dt + RC) and RC = 1 / (2*pi*fc)
    """

    def __init__(
        self,
        num_envs: int,
        num_channels: int,
        sample_rate_hz: float,
        cutoff_freq_hz: float,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize first-order low-pass filter.

        Args:
            num_envs: Number of parallel environments
            num_channels: Number of channels (e.g., 3 for xyz)
            sample_rate_hz: Sampling rate [Hz]
            cutoff_freq_hz: Cutoff frequency [Hz]
            device: Torch device
            dtype: Torch dtype
        """
        self.num_envs = num_envs
        self.num_channels = num_channels
        self.device = device
        self.dtype = dtype

        # State: previous filtered value
        self._state = torch.zeros(num_envs, num_channels, dtype=dtype, device=device)
        self._initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Compute filter coefficient (alpha)
        self.set_cutoff_frequency(sample_rate_hz, cutoff_freq_hz)

    def set_cutoff_frequency(self, sample_rate_hz: float, cutoff_freq_hz: float) -> None:
        """
        Update filter cutoff frequency.

        Args:
            sample_rate_hz: Sampling rate [Hz]
            cutoff_freq_hz: Cutoff frequency [Hz]
        """
        if cutoff_freq_hz <= 0:
            # Disable filtering (passthrough)
            self._alpha = torch.tensor(1.0, dtype=self.dtype, device=self.device)
        else:
            # Calculate filter coefficient
            # For first-order LPF: alpha = dt / (dt + RC)
            # where RC = 1 / (2*pi*fc)
            dt = 1.0 / sample_rate_hz
            rc = 1.0 / (2.0 * math.pi * cutoff_freq_hz)
            alpha = dt / (dt + rc)
            self._alpha = torch.tensor(alpha, dtype=self.dtype, device=self.device)

        self._sample_rate_hz = sample_rate_hz
        self._cutoff_freq_hz = cutoff_freq_hz

    def update(self, value: torch.Tensor) -> torch.Tensor:
        """
        Update filter with new value.

        Args:
            value: (num_envs, num_channels) new input value

        Returns:
            (num_envs, num_channels) filtered value
        """
        # Initialize filter state on first call
        not_initialized = ~self._initialized
        if not_initialized.any():
            self._state[not_initialized] = value[not_initialized]
            self._initialized[not_initialized] = True

        # Apply exponential moving average: y[k] = alpha*x[k] + (1-alpha)*y[k-1]
        filtered = self._alpha * value + (1.0 - self._alpha) * self._state
        self._state[:] = filtered

        return filtered

    def reset(self, env_ids: torch.Tensor | None = None, value: torch.Tensor | None = None) -> None:
        """
        Reset filter state.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
            value: Initial value for reset. If None, use zero or mark as uninitialized.
        """
        if env_ids is None:
            if value is not None:
                self._state[:] = value
                self._initialized[:] = True
            else:
                self._state.zero_()
                self._initialized[:] = False
        else:
            if value is not None:
                self._state[env_ids] = value
                self._initialized[env_ids] = True
            else:
                self._state[env_ids] = 0.0
                self._initialized[env_ids] = False


class BodyRateController:
    """
    PID body-rate feedback controller based on PX4 mc_rate_control.

    The controller computes body torques that drive the measured angular rates
    towards commanded rates using PID control with:
    - Proportional, Integral, and Derivative terms
    - Anti-windup with integral limits and saturation feedback
    - I-term reduction for large errors
    - Optional feedforward term
    - Optional gyroscopic feedforward ``omega x (I * omega)``
    """

    def __init__(
        self,
        num_envs: int,
        rate_p_gains: Sequence[float],
        rate_i_gains: Sequence[float] = (0.0, 0.0, 0.0),
        rate_d_gains: Sequence[float] = (0.0, 0.0, 0.0),
        rate_i_limits: Sequence[float] = (0.3, 0.3, 0.4),
        rate_ff_gains: Sequence[float] | None = None,
        inertia: Sequence[float] = (0.01, 0.01, 0.02),
        max_body_rates: Sequence[float] = (6.0, 6.0, 3.0),
        max_rate_error_for_i_reduction: float = 400.0,
        angular_accel_filter_enabled: bool = False,
        angular_accel_cutoff_freq_hz: float = 50.0,
        dt: float = 0.01,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """
        Initialize PID rate controller.
        
        Args:
            num_envs: Number of parallel environments
            rate_p_gains: Proportional gains [roll, pitch, yaw]
            rate_i_gains: Integral gains [roll, pitch, yaw], default (0, 0, 0)
            rate_d_gains: Derivative gains [roll, pitch, yaw], default (0, 0, 0)
            rate_i_limits: Maximum absolute integral values [roll, pitch, yaw]
            rate_ff_gains: Feedforward gains [roll, pitch, yaw], default (0, 0, 0)
            inertia: Diagonal inertia [Ixx, Iyy, Izz] in kg*m^2 (for gyroscopic term)
            max_body_rates: Maximum rate limits [roll, pitch, yaw] in rad/s
            max_rate_error_for_i_reduction: Rate error threshold (deg) for I reduction
            angular_accel_filter_enabled: Enable internal angular accel calculation and filtering
            angular_accel_cutoff_freq_hz: Low-pass filter cutoff frequency [Hz]
            dt: Time step [s] (for angular acceleration calculation)
            device: Torch device
            dtype: Torch data type
        """
        if len(rate_p_gains) != 3:
            raise ValueError("rate_p_gains must have length 3.")
        if len(rate_i_gains) != 3:
            raise ValueError("rate_i_gains must have length 3.")
        if len(rate_d_gains) != 3:
            raise ValueError("rate_d_gains must have length 3.")
        if len(rate_i_limits) != 3:
            raise ValueError("rate_i_limits must have length 3.")
        if len(inertia) != 3:
            raise ValueError("inertia must have length 3.")
        if len(max_body_rates) != 3:
            raise ValueError("max_body_rates must have length 3.")

        self._num_envs = num_envs
        self._device = device
        self._dtype = dtype
        self._dt = dt
        self._rate_p_gains = torch.tensor(rate_p_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._rate_i_gains = torch.tensor(rate_i_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._rate_d_gains = torch.tensor(rate_d_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        self._rate_i_limits = torch.tensor(rate_i_limits, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        
        if rate_ff_gains is None:
            rate_ff_gains = (0.0, 0.0, 0.0)
        self._rate_ff_gains = torch.tensor(rate_ff_gains, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        
        # Inertia (for optional gyroscopic compensation)
        self._inertia = torch.tensor(inertia, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        
        # Rate limits
        self._max_body_rates = torch.tensor(max_body_rates, dtype=dtype, device=device).view(1, 3).expand(num_envs, -1).clone()
        
        # I-term reduction parameter (convert degrees to radians)
        self._max_rate_error_for_i_reduction = torch.deg2rad(
            torch.tensor(max_rate_error_for_i_reduction, dtype=dtype, device=device)
        )

        # State: integral accumulator
        self._rate_integral = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        
        # Angular acceleration filtering (for D-term)
        self._angular_accel_enabled = angular_accel_filter_enabled
        if self._angular_accel_enabled:
            sample_rate_hz = 1.0 / dt
            self._angular_accel_filter = FirstOrderLowPassFilter(
                num_envs=num_envs,
                num_channels=3,
                sample_rate_hz=sample_rate_hz,
                cutoff_freq_hz=angular_accel_cutoff_freq_hz,
                device=device,
                dtype=dtype,
            )
            self._angular_velocity_prev = torch.zeros(num_envs, 3, dtype=dtype, device=device)
            self._angular_accel_raw = torch.zeros(num_envs, 3, dtype=dtype, device=device)
            self._angular_accel_filtered = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        else:
            self._angular_accel_filter = None
        
        # Saturation flags from control allocator (for anti-windup)
        self._saturation_positive = torch.zeros(num_envs, 3, dtype=torch.bool, device=device)
        self._saturation_negative = torch.zeros(num_envs, 3, dtype=torch.bool, device=device)

        # Store intermediate values for debugging/monitoring
        self._last_desired_rates = torch.zeros(num_envs, 3, dtype=dtype, device=device)
        self._last_clamped_rates = torch.zeros(num_envs, 3, dtype=dtype, device=device)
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

    def compute(
        self,
        current_rates: torch.Tensor,
        desired_rates: torch.Tensor,
        angular_accel: torch.Tensor | None = None,
        dt: float | None = None,
        update_integral: bool = True,
    ) -> torch.Tensor:
        """
        Compute torque to achieve desired rates using PID control.

        Args:
            current_rates: (N, 3) tensor of current body rates in rad/s.
            desired_rates: (N, 3) tensor of desired body rates in rad/s.
            angular_accel: (N, 3) tensor of angular acceleration in rad/s^2 (optional).
                - If None and angular_accel_filter is enabled: computed internally
                - If None and angular_accel_filter is disabled: D-term disabled
            dt: Time step in seconds (for integral update). If None, uses self._dt.
            update_integral: Whether to update integral term (set False when landed).

        Returns:
            (N, 3) tensor of body torques.
        """
        if current_rates.shape != desired_rates.shape:
            raise ValueError("current_rates and desired_rates must have the same shape.")

        if dt is None:
            dt = self._dt

        # Clamp desired rates to maximum
        desired_clamped = torch.clamp(desired_rates, -self._max_body_rates, self._max_body_rates)
        
        # Save intermediate values
        self._last_desired_rates[:] = desired_rates
        self._last_clamped_rates[:] = desired_clamped

        # Compute rate error
        rate_error = desired_clamped - current_rates
        self._last_rate_error[:] = rate_error

        # Compute or validate angular acceleration
        if angular_accel is None:
            if self._angular_accel_enabled:
                # Compute angular acceleration via numerical differentiation and filtering
                angular_accel = self._compute_angular_acceleration(current_rates)
            else:
                # No angular acceleration available, D-term will be zero
                angular_accel = torch.zeros_like(current_rates)

        # PID control with feedforward
        # torque = P * error + I - D * accel + FF * setpoint
        torque = self._rate_p_gains * rate_error + self._rate_integral
        
        # D-term: use angular acceleration if provided
        if angular_accel is not None:
            torque = torque - self._rate_d_gains * angular_accel
        
        # Feedforward term
        torque = torque + self._rate_ff_gains * desired_clamped

        # Optional gyroscopic term (currently disabled)
        # gyro_term = torch.cross(current_rates, self._inertia * current_rates, dim=-1)
        # torque = torque - gyro_term

        self._last_torque[:] = torque

        # Update integral term
        if update_integral:
            self._update_integral(rate_error, dt)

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
        rate_i = self._rate_integral + i_factor * self._rate_i_gains * error_for_integration * dt

        # Clamp integral
        rate_i = torch.clamp(rate_i, -self._rate_i_limits, self._rate_i_limits)

        # Check for finite values
        finite_mask = torch.isfinite(rate_i)
        rate_i = torch.where(finite_mask, rate_i, self._rate_integral)

        # Apply update mask if provided
        if update_mask is not None:
            rate_i = torch.where(update_mask, rate_i, self._rate_integral)

        self._rate_integral[:] = rate_i

    def reset_integral(self, env_ids: torch.Tensor | None = None) -> None:
        """
        Reset integral term to zero.

        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        if env_ids is None:
            self._rate_integral.zero_()
        else:
            self._rate_integral[env_ids] = 0.0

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
        
        # Reset angular acceleration filter if enabled
        if self._angular_accel_enabled:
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
        inverse_dt = 1.0 / self._dt
        self._angular_accel_raw[:] = (current_rates - self._angular_velocity_prev) * inverse_dt
        
        # Apply low-pass filter to reduce noise
        self._angular_accel_filtered[:] = self._angular_accel_filter.update(self._angular_accel_raw)
        
        # Update previous angular velocity for next iteration
        self._angular_velocity_prev[:] = current_rates
        
        return self._angular_accel_filtered

