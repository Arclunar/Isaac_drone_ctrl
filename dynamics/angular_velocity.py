# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

from __future__ import annotations

import torch


class AngularVelocityDynamics:
    """Second-order angular velocity dynamics for drone control.

    Implements transfer function:
        ang_vel / ang_vel_cmd = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)

    Corresponding differential equation:
        d2(ang_vel)/dt2 + 2*zeta*wn*d(ang_vel)/dt + wn^2*ang_vel = wn^2*ang_vel_cmd
    """

    def __init__(
        self,
        num_envs: int,
        omega_n: torch.Tensor | tuple[float, float, float],
        zeta: torch.Tensor | tuple[float, float, float],
        inertia: torch.Tensor | tuple[float, float, float] | None,
        dt: float,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_envs = num_envs
        self.dt = dt
        self.device = device
        self.dtype = dtype

        self.omega_n_nom = torch.as_tensor(omega_n, device=device, dtype=dtype)
        self.zeta_nom = torch.as_tensor(zeta, device=device, dtype=dtype)

        if inertia is None:
            inertia_tensor = torch.ones(3, device=device, dtype=dtype)
        else:
            inertia_tensor = torch.as_tensor(inertia, device=device, dtype=dtype)
        if inertia_tensor.ndim == 1:
            inertia_tensor = inertia_tensor.view(1, 3).expand(num_envs, -1).clone()
        elif inertia_tensor.shape != (num_envs, 3):
            raise ValueError("inertia must have shape (3,) or (num_envs, 3).")
        self._inertia = inertia_tensor

        self.omega_n = self.omega_n_nom.unsqueeze(0).expand(num_envs, -1).clone()
        self.zeta = self.zeta_nom.unsqueeze(0).expand(num_envs, -1).clone()

        self._ang_vel = torch.zeros(num_envs, 3, device=device, dtype=dtype)
        self._ang_vel_dot = torch.zeros(num_envs, 3, device=device, dtype=dtype)

    def compute(
        self,
        ang_vel_cmd: torch.Tensor,
        inertia: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute body torques from angular velocity commands."""
        if inertia is None:
            inertia_tensor = self._inertia
        else:
            inertia_tensor = inertia
            if inertia_tensor.device != self._ang_vel.device or inertia_tensor.dtype != self._ang_vel.dtype:
                inertia_tensor = inertia_tensor.to(device=self._ang_vel.device, dtype=self._ang_vel.dtype)
            if inertia_tensor.ndim == 1:
                inertia_tensor = inertia_tensor.view(1, 3).expand(self.num_envs, -1)

        omega_n_sq = self.omega_n**2
        two_zeta_omega_n = 2.0 * self.zeta * self.omega_n

        ang_vel_acc = (
            omega_n_sq * (ang_vel_cmd - self._ang_vel)
            - two_zeta_omega_n * self._ang_vel_dot
        )

        new_ang_vel_dot_half = self._ang_vel_dot + ang_vel_acc * self.dt / 2.0
        new_ang_vel = self._ang_vel + new_ang_vel_dot_half * self.dt
        new_ang_acc = (
            omega_n_sq * (ang_vel_cmd - new_ang_vel)
            - two_zeta_omega_n * new_ang_vel_dot_half
        )
        new_ang_vel_dot_full = new_ang_vel_dot_half + new_ang_acc * self.dt / 2.0

        self._ang_vel_dot = new_ang_vel_dot_full
        self._ang_vel = new_ang_vel

        torques = inertia_tensor * new_ang_vel_dot_full
        return torques

    @property
    def angular_velocity(self) -> torch.Tensor:
        return self._ang_vel

    @property
    def angular_acceleration(self) -> torch.Tensor:
        return self._ang_vel_dot

    def set_inertia(self, inertia: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        inertia_tensor = inertia.to(device=self._ang_vel.device, dtype=self._ang_vel.dtype)
        if inertia_tensor.ndim == 1:
            inertia_tensor = inertia_tensor.view(1, 3).expand(self.num_envs, -1)

        if env_ids is None:
            self._inertia[:] = inertia_tensor
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self._ang_vel.device)
            self._inertia[env_ids_tensor] = inertia_tensor[env_ids_tensor]

    def apply_domain_randomization(
        self,
        omega_n_offsets: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        zeta_offsets: tuple[float, float] | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self._ang_vel.device)
        num_envs_to_randomize = len(env_ids)

        if omega_n_offsets is not None:
            omega_n_rand_offsets = torch.stack(
                [
                    torch.rand(num_envs_to_randomize, device=self.device, dtype=self.dtype)
                    * (omega_n_offsets[axis][1] - omega_n_offsets[axis][0])
                    + omega_n_offsets[axis][0]
                    for axis in range(3)
                ],
                dim=1,
            )
            new_omega_n = (self.omega_n_nom.unsqueeze(0).clone() + omega_n_rand_offsets).clamp(min=0.1)
            self.omega_n[env_ids] = new_omega_n

        if zeta_offsets is not None:
            zeta_rand_offsets = (
                torch.rand(num_envs_to_randomize, 3, device=self.device, dtype=self.dtype)
                * (zeta_offsets[1] - zeta_offsets[0])
                + zeta_offsets[0]
            )
            self.zeta[env_ids] = (self.zeta_nom.unsqueeze(0).clone() + zeta_rand_offsets).clamp(min=0.1, max=2.0)

    def reset(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            self._ang_vel.zero_()
            self._ang_vel_dot.zero_()
        else:
            self._ang_vel[env_ids] = 0.0
            self._ang_vel_dot[env_ids] = 0.0
