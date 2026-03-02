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


def randomize_drone_mass_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg_name: str = "robot",
    body_name: str = "body",
    mass_scale_range: tuple[float, float] = (0.95, 1.05),
    physics_config = None,
):
    """Randomize drone body mass and inertia with sim2sim transfer in mind.
    
    Sets the base mass and inertia from a physics configuration, then applies
    small random scaling for domain randomization. Only modifies the specified body,
    not affecting other bodies like propellers.
    
    IMPORTANT: Inertia is scaled proportionally with mass (I ∝ m) to maintain
    physical correctness. Both mass and inertia use the same scaling factor from
    mass_scale_range.
    
    Args:
        env: The environment instance
        env_ids: Environment IDs to randomize (None = all envs)
        asset_cfg_name: Name of the asset (default: "robot")
        body_name: Name of the body to randomize (default: "body")
        mass_scale_range: Tuple of (min_scale, max_scale) for mass and inertia randomization
        physics_config: Physics configuration object with mass, ixx, iyy, izz attributes
                       If None, uses X500_CONFIG from config/x500_config.py
    """
    # Import default config if not provided
    if physics_config is None:
        from ..config.x500_config import X500_CONFIG
        physics_config = X500_CONFIG
    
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
    
    # Read base parameters from config
    base_mass = physics_config.mass  # kg
    base_inertia_diag = torch.tensor([
        physics_config.ixx,
        physics_config.iyy,
        physics_config.izz
    ], device="cpu")  # kg·m²
    
    # Sample random scales for mass (will be used for both mass and inertia to maintain I ∝ m)
    mass_min, mass_max = mass_scale_range
    mass_scales = torch.rand(len(env_ids), device="cpu") * (mass_max - mass_min) + mass_min
    
    # Get current masses and inertias
    masses = asset.root_physx_view.get_masses()
    inertias = asset.root_physx_view.get_inertias().clone()  # Clone to avoid modifying original
    
    # Set masses and inertias for each environment (only for the specified body)
    for i, env_id in enumerate(env_ids):
        # Set mass from config with random scale
        new_mass = base_mass * mass_scales[i]
        masses[env_id, body_idx] = new_mass
        
        # Set inertia from config with the same random scale (I ∝ m)
        # Apply the same scaling to maintain physical correctness
        new_inertia = base_inertia_diag * mass_scales[i]
        
        # Set the diagonal elements of the inertia tensor
        # Inertia tensor format: [Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz]
        inertias[env_id, body_idx, 0] = new_inertia[0]  # Ixx
        inertias[env_id, body_idx, 4] = new_inertia[1]  # Iyy
        inertias[env_id, body_idx, 8] = new_inertia[2]  # Izz
        # Off-diagonal elements remain 0 (assuming principal axes)
        inertias[env_id, body_idx, 1] = 0.0  # Ixy
        inertias[env_id, body_idx, 2] = 0.0  # Ixz
        inertias[env_id, body_idx, 3] = 0.0  # Iyx
        inertias[env_id, body_idx, 5] = 0.0  # Iyz
        inertias[env_id, body_idx, 6] = 0.0  # Izx
        inertias[env_id, body_idx, 7] = 0.0  # Izy
    
    # Set very small scale for non-body links (propellers etc.)
    # to make them negligible in the physics simulation
    propeller_scale = 0.001
    propeller_names = ["prop1", "prop2", "prop3", "prop4"]
    for prop_name in propeller_names:
        try:
            prop_idx = asset.body_names.index(prop_name)
            masses[env_ids, prop_idx] = masses[env_ids, prop_idx] * propeller_scale
            inertias[env_ids, prop_idx] = inertias[env_ids, prop_idx] * propeller_scale
        except ValueError:
            pass

    # Set only masses and inertias back to simulation (only for env_ids)
    asset.root_physx_view.set_masses(masses, env_ids)
    asset.root_physx_view.set_inertias(inertias, env_ids)
    
    # Print info for first environment only
    if 0 in env_ids:
        print(f"[Drone Domain Randomization] Body '{body_name}' mass set to {masses[0, body_idx]:.4f} kg")
        print(f"[Drone Domain Randomization] Inertia diag: [{inertias[0, body_idx, 0]:.6f}, "
              f"{inertias[0, body_idx, 4]:.6f}, {inertias[0, body_idx, 8]:.6f}] kg·m²")


# ============= L2F Motor Delay Randomization ============= #

def randomize_motor_delay_l2f(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg_name: str = "robot",
    tau_up_scale_range: tuple[float, float] = (0.8, 1.2),
    tau_down_scale_range: tuple[float, float] = (0.8, 1.2),
    physics_config=None,
):
    """Randomize motor time constants (tau_up, tau_down) for domain randomization.

    Scales the nominal motor time constants by a uniform random factor per-environment.
    Modifies the Motor object's tau_up and tau_down tensors directly.

    Args:
        env: The environment instance
        env_ids: Environment IDs to randomize (None = all envs)
        asset_cfg_name: Name of the asset (default: "robot")
        tau_up_scale_range: Scale range for motor spin-up time constant
        tau_down_scale_range: Scale range for motor spin-down time constant
        physics_config: Physics config with nominal motor_tau_up and motor_tau_down
    """
    if physics_config is None:
        from ..config.c5_lidar_config import C5_LIDAR_CONFIG
        physics_config = C5_LIDAR_CONFIG

    # Get the action term to access the motor model
    action_term_names = list(env.action_manager._terms.keys())
    if not action_term_names:
        return
    action_term = env.action_manager._terms[action_term_names[0]]
    motor = action_term._motor

    if not motor.use:
        return

    # Resolve env_ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=motor.device)
    else:
        env_ids = env_ids.to(motor.device)

    num_ids = len(env_ids)
    num_motors = motor.num_motors

    # Sample random scales
    tau_up_min, tau_up_max = tau_up_scale_range
    tau_down_min, tau_down_max = tau_down_scale_range

    tau_up_scales = (
        torch.rand(num_ids, num_motors, device=motor.device)
        * (tau_up_max - tau_up_min)
        + tau_up_min
    )
    tau_down_scales = (
        torch.rand(num_ids, num_motors, device=motor.device)
        * (tau_down_max - tau_down_min)
        + tau_down_min
    )

    # Apply to motor
    nominal_tau_up = physics_config.motor_tau_up
    nominal_tau_down = physics_config.motor_tau_down

    # Make tau_up/tau_down writable if they are expanded views
    if not motor.tau_up.is_contiguous() or motor.tau_up.stride(0) == 0:
        motor.tau_up = motor.tau_up.clone()
    if not motor.tau_down.is_contiguous() or motor.tau_down.stride(0) == 0:
        motor.tau_down = motor.tau_down.clone()

    motor.tau_up[env_ids] = nominal_tau_up * tau_up_scales
    motor.tau_down[env_ids] = nominal_tau_down * tau_down_scales

    if 0 in env_ids:
        print(
            f"[Motor Delay Randomization] tau_up[0]={motor.tau_up[0, 0]:.5f}s, "
            f"tau_down[0]={motor.tau_down[0, 0]:.5f}s"
        )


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
