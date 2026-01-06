# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObject

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def reset_after_prev_gate(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    gate_pose: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg_name: str = "robot",
):
    """Reset the asset right after a random gate."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg_name]

    # get default root state
    root_states = asset.data.default_root_state[env_ids].clone()

    # poses
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    gate_pos = gate_pose[env_ids, :3]
    gate_quat = gate_pose[env_ids, 3:7]
    offset = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(len(env_ids), 3)
    offset_world = math_utils.quat_apply(gate_quat, offset)
    pos_after_prev_gate = gate_pos + offset_world

    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + pos_after_prev_gate + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)

    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def randomize_body_mass_only(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg_name: str,
    mass_range: tuple[float, float],
    body_name: str = "body",
):
    """Randomize specific body component mass and inertia, not affecting other bodies.
    
    This function directly manipulates the mass and inertia arrays to avoid Isaac Lab's
    randomize_rigid_body_mass affecting all bodies despite body_names filter.
    
    The inertia is scaled proportionally to the mass change, following the physics relationship:
    I_new = I_default * (m_new / m_default)
    
    Args:
        env: The environment instance
        env_ids: Environment IDs to randomize (None = all envs)
        asset_cfg_name: Name of the asset (default: "robot")
        mass_range: Tuple of (min_mass, max_mass) in kg
        body_name: Name of the body to randomize (default: "body")
    """
    # Get the robot asset
    asset: Articulation = env.scene[asset_cfg_name]
    
    # Resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()
    
    # Find the body index by name
    try:
        body_idx = asset.body_names.index(body_name)
    except ValueError:
        print(f"[ERROR] Body name '{body_name}' not found in {asset.body_names}")
        return
    
    # Get current masses
    masses = asset.root_physx_view.get_masses()
    
    # Get default mass for computing inertia ratio
    default_masses = asset.data.default_mass
    
    # Sample random mass for the body component
    mass_min, mass_max = mass_range
    new_masses = torch.rand(len(env_ids), device="cpu") * (mass_max - mass_min) + mass_min
    
    # Only modify the specified body component
    for i, env_id in enumerate(env_ids):
        masses[env_id, body_idx] = new_masses[i]
    
    # Set masses back to simulation
    asset.root_physx_view.set_masses(masses, env_ids)
    
    # Recompute and set inertia tensors proportionally
    # Following Isaac Lab's approach: I_new = I_default * (m_new / m_default)
    inertias = asset.root_physx_view.get_inertias()
    default_inertias = asset.data.default_inertia
    
    for i, env_id in enumerate(env_ids):
        # Compute mass ratio for the body
        mass_ratio = new_masses[i] / default_masses[env_id, body_idx]
        
        # Scale inertia proportionally (inertia has shape: num_envs x num_bodies x 9)
        inertias[env_id, body_idx] = default_inertias[env_id, body_idx] * mass_ratio
    
    # Set inertias back to simulation
    asset.root_physx_view.set_inertias(inertias, env_ids)


# 导入域随机化函数
try:
    from .domain_randomization_events import (
        randomize_motor_params,
        randomize_drone_mass,
        randomize_drone_inertia,
        randomize_arm_length,
        randomize_motor_delay,
        randomize_thrust_limits,
        randomize_rate_gains,
        apply_all_domain_randomization,
    )
except ImportError:
    # 如果域随机化模块不可用，提供占位符函数
    def randomize_motor_params(*args, **kwargs):
        pass
    def randomize_drone_mass(*args, **kwargs):
        pass
    def randomize_drone_inertia(*args, **kwargs):
        pass
    def randomize_arm_length(*args, **kwargs):
        pass
    def randomize_motor_delay(*args, **kwargs):
        pass
    def randomize_thrust_limits(*args, **kwargs):
        pass
    def randomize_rate_gains(*args, **kwargs):
        pass
    def apply_all_domain_randomization(*args, **kwargs):
        pass
