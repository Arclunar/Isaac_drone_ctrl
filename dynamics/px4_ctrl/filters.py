# Copyright (c) 2025
# Low-pass filter implementations for PX4 control
# SPDX-License-Identifier: BSD-3-Clause

"""
Low-pass filters for sensor data processing.

Implements first-order and second-order low-pass filters
following PX4 sensor filtering approach.
"""

from __future__ import annotations
import torch
import math


class FirstOrderLowPassFilter:
    """
    First-order low-pass filter (Alpha filter).
    
    Transfer function: H(s) = 1 / (1 + s/wc)
    where wc = 2*pi*fc is the cutoff angular frequency.
    
    Discrete implementation using bilinear transform.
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

    def get_cutoff_freq(self) -> float:
        """Get current cutoff frequency [Hz]."""
        return self._cutoff_freq_hz

    def get_state(self) -> torch.Tensor:
        """Get current filter state."""
        return self._state.clone()


class SecondOrderLowPassFilter:
    """
    Second-order low-pass filter (Butterworth).
    
    More aggressive roll-off compared to first-order filter.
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
        Initialize second-order low-pass filter.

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

        # State: previous two output values and input values
        self._y1 = torch.zeros(num_envs, num_channels, dtype=dtype, device=device)
        self._y2 = torch.zeros(num_envs, num_channels, dtype=dtype, device=device)
        self._x1 = torch.zeros(num_envs, num_channels, dtype=dtype, device=device)
        self._x2 = torch.zeros(num_envs, num_channels, dtype=dtype, device=device)
        self._initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Compute filter coefficients
        self.set_cutoff_frequency(sample_rate_hz, cutoff_freq_hz)

    def set_cutoff_frequency(self, sample_rate_hz: float, cutoff_freq_hz: float) -> None:
        """
        Update filter cutoff frequency using bilinear transform.

        Args:
            sample_rate_hz: Sampling rate [Hz]
            cutoff_freq_hz: Cutoff frequency [Hz]
        """
        if cutoff_freq_hz <= 0:
            # Disable filtering
            self._a1 = torch.tensor(0.0, dtype=self.dtype, device=self.device)
            self._a2 = torch.tensor(0.0, dtype=self.dtype, device=self.device)
            self._b0 = torch.tensor(1.0, dtype=self.dtype, device=self.device)
            self._b1 = torch.tensor(0.0, dtype=self.dtype, device=self.device)
            self._b2 = torch.tensor(0.0, dtype=self.dtype, device=self.device)
        else:
            # Butterworth filter coefficients via bilinear transform
            omega_c = 2.0 * math.pi * cutoff_freq_hz
            omega_c_dt = omega_c / sample_rate_hz
            
            # Prewarping
            k = math.tan(omega_c_dt / 2.0)
            k2 = k * k
            sqrt2 = math.sqrt(2.0)
            
            # Normalized coefficients
            norm = k2 + sqrt2 * k + 1.0
            
            a0 = 1.0
            a1 = 2.0 * (k2 - 1.0) / norm
            a2 = (k2 - sqrt2 * k + 1.0) / norm
            
            b0 = k2 / norm
            b1 = 2.0 * k2 / norm
            b2 = k2 / norm
            
            # Store coefficients
            self._a1 = torch.tensor(a1, dtype=self.dtype, device=self.device)
            self._a2 = torch.tensor(a2, dtype=self.dtype, device=self.device)
            self._b0 = torch.tensor(b0, dtype=self.dtype, device=self.device)
            self._b1 = torch.tensor(b1, dtype=self.dtype, device=self.device)
            self._b2 = torch.tensor(b2, dtype=self.dtype, device=self.device)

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
            self._y1[not_initialized] = value[not_initialized]
            self._y2[not_initialized] = value[not_initialized]
            self._x1[not_initialized] = value[not_initialized]
            self._x2[not_initialized] = value[not_initialized]
            self._initialized[not_initialized] = True
            return value

        # Apply difference equation:
        # y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
        filtered = (
            self._b0 * value
            + self._b1 * self._x1
            + self._b2 * self._x2
            - self._a1 * self._y1
            - self._a2 * self._y2
        )

        # Update state
        self._x2[:] = self._x1
        self._x1[:] = value
        self._y2[:] = self._y1
        self._y1[:] = filtered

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
                self._y1[:] = value
                self._y2[:] = value
                self._x1[:] = value
                self._x2[:] = value
                self._initialized[:] = True
            else:
                self._y1.zero_()
                self._y2.zero_()
                self._x1.zero_()
                self._x2.zero_()
                self._initialized[:] = False
        else:
            if value is not None:
                self._y1[env_ids] = value
                self._y2[env_ids] = value
                self._x1[env_ids] = value
                self._x2[env_ids] = value
                self._initialized[env_ids] = True
            else:
                self._y1[env_ids] = 0.0
                self._y2[env_ids] = 0.0
                self._x1[env_ids] = 0.0
                self._x2[env_ids] = 0.0
                self._initialized[env_ids] = False

    def get_cutoff_freq(self) -> float:
        """Get current cutoff frequency [Hz]."""
        return self._cutoff_freq_hz

    def get_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get current filter state."""
        return self._y1.clone(), self._y2.clone()
