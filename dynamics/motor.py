# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import torch


class Motor:
    def __init__(self, num_envs, taus_up, taus_down, init, max_rate, min_rate, dt, use, device="cpu", dtype=torch.float32):
        """
        Initializes the motor model with separate time constants for acceleration and deceleration.

        Parameters:
        - num_envs: Number of envs.
        - taus_up: (4,) Tensor or list specifying time constants for increasing omega per motor (acceleration).
        - taus_down: (4,) Tensor or list specifying time constants for decreasing omega per motor (deceleration).
        - init: (4,) Tensor or list specifying the initial omega per motor. (rad/s)
        - max_rate: (4,) Tensor or list specifying max rate of change of omega per motor. (rad/s^2)
        - min_rate: (4,) Tensor or list specifying min rate of change of omega per motor. (rad/s^2)
        - dt: Time step for integration.
        - use: Boolean indicating whether to use motor dynamics.
        - device: 'cpu' or 'cuda' for tensor operations.
        - dtype: Data type for tensors.
        """
        self.num_envs = num_envs
        self.num_motors = len(taus_up)
        self.dt = dt
        self.use = use
        self.init = init
        self.device = device
        self.dtype = dtype

        self.omega = torch.tensor(init, device=device).expand(num_envs, -1).clone()  # (num_envs, num_motors)

        # Convert to tensors and expand for all drones
        self.tau_up = torch.tensor(taus_up, device=device).expand(num_envs, -1)  # (num_envs, num_motors)
        self.tau_down = torch.tensor(taus_down, device=device).expand(num_envs, -1)  # (num_envs, num_motors)
        self.max_rate = torch.tensor(max_rate, device=device).expand(num_envs, -1)  # (num_envs, num_motors)
        self.min_rate = torch.tensor(min_rate, device=device).expand(num_envs, -1)  # (num_envs, num_motors)

    def compute(self, omega_ref):
        """
        Computes the new omega values based on reference omega and motor dynamics.
        Uses different time constants for acceleration (omega increasing) and deceleration (omega decreasing).

        Parameters:
        - omega_ref: (num_envs, num_motors) Tensor of reference omega values.

        Returns:
        - omega: (num_envs, num_motors) Tensor of updated omega values.
        """

        if not self.use:
            self.omega = omega_ref
            return self.omega

        # Determine if each motor is accelerating or decelerating
        # accelerating: omega_ref > omega (use tau_up)
        # decelerating: omega_ref < omega (use tau_down)
        accelerating = omega_ref > self.omega
        
        # Select appropriate time constant based on direction
        tau = torch.where(accelerating, self.tau_up, self.tau_down)
        
        # Compute omega rate using first-order motor dynamics with direction-dependent tau
        omega_rate = (1.0 / tau) * (omega_ref - self.omega)  # (num_envs, num_motors)
        omega_rate = omega_rate.clamp(self.min_rate, self.max_rate)

        # Integrate
        self.omega += self.dt * omega_rate
        return self.omega

    def reset(self, env_ids):
        """
        Resets the motor model to initial conditions.
        """
        self.omega[env_ids] = torch.tensor(self.init, device=self.device, dtype=self.dtype).expand(len(env_ids), -1)
