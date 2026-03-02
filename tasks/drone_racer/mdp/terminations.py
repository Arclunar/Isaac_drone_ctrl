# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def flyaway(
    env: ManagerBasedRLEnv,
    distance: float,
    command_name: str | None = None,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the asset's is too far away from the target position."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command[:, :3]
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    # Compute distance
    distance_tensor = torch.linalg.norm(asset.data.root_pos_w - target_pos_tensor, dim=1)
    return distance_tensor > distance


def position_control_success(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float = 0.3,
    zero_vel_tolerance: float = 0.1,
    min_time: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Position control success condition.

    Terminates when drone reaches target position with near-zero velocity.

    Args:
        env: Environment
        command_name: Command name
        tolerance: Position tolerance (meters)
        zero_vel_tolerance: Velocity tolerance (m/s)
        min_time: Minimum time to stay at target (seconds)
        asset_cfg: Asset configuration

    Returns:
        True when successful, False otherwise
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position and current position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w
    current_vel = asset.data.root_lin_vel_b

    # calculate position distance
    pos_distance = torch.norm(current_pos - target_pos, dim=1)

    # calculate velocity magnitude
    vel_magnitude = torch.norm(current_vel, dim=1)

    # check if within tolerance
    pos_condition = pos_distance < tolerance
    vel_condition = vel_magnitude < zero_vel_tolerance

    # check if already at target for enough time
    if not hasattr(env, "success_timer"):
        env.success_timer = torch.zeros(env.num_envs, device=env.device)
    elif env.success_timer.shape[0] != env.num_envs:
        env.success_timer = torch.zeros(env.num_envs, device=env.device)

    # update success timer
    dt = env.step_dt
    currently_at_target = pos_condition & vel_condition
    env.success_timer[currently_at_target] += dt
    env.success_timer[~currently_at_target] = 0.0

    # check if held for sufficient time
    time_condition = env.success_timer >= min_time

    # success when all conditions are met
    success = (pos_condition & vel_condition & time_condition)

    return success


def flyaway_position_control(
    env: ManagerBasedRLEnv,
    target_xy_dis_max: float = 10.0,
    target_z_range: tuple[float, float] = (-1.0, 10.0),
    command_name: str = "position_command",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Flyaway area termination condition.

    Terminates when drone flies outside specified area from target position.

    Args:
        env: Environment
        target_xy_dis_max: Maximum horizontal distance from target (meters)
        target_z_range: Allowed height range relative to target (meters)
        command_name: Command name to get target position
        asset_cfg: Asset configuration

    Returns:
        True when outside area, False otherwise
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current position and target position
    current_pos = asset.data.root_pos_w
    target_pos = env.command_manager.get_term(command_name).command[:, :3]

    # check horizontal distance from target
    horizontal_distance = torch.norm(current_pos[:, :2] - target_pos[:, :2], dim=1)
    horizontal_condition = horizontal_distance > target_xy_dis_max

    # check height range from target
    height_condition = (current_pos[:, 2] - target_pos[:, 2] < target_z_range[0]) | (current_pos[:, 2] - target_pos[:, 2] > target_z_range[1])

    # terminate when any condition is met
    flyaway = horizontal_condition | height_condition

    return flyaway


def ter_excess_tilt(
    env: ManagerBasedRLEnv,
    max_tilt_degrees: float = 60.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Hard termination when drone tilt angle exceeds limit.

    Calculates tilt angle between body z-axis and world z-axis.

    Args:
        env: Environment
        max_tilt_degrees: Maximum tilt angle (degrees)
        asset_cfg: Asset configuration

    Returns:
        True when tilt exceeds limit, False otherwise
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w

    # Calculate tilt: angle between body z-axis and world z-axis
    body_z = torch.tensor([0.0, 0.0, 1.0], device=quat.device).unsqueeze(0).expand(quat.shape[0], -1)
    body_z_world = math_utils.quat_rotate(quat, body_z)
    tilt_angle = torch.acos(torch.clamp(body_z_world[:, 2], -1.0, 1.0))

    max_tilt_rad = max_tilt_degrees * torch.pi / 180.0
    return tilt_angle > max_tilt_rad


def position_yaw_control_success(
    env: ManagerBasedRLEnv,
    command_name: str,
    position_tolerance: float = 0.3,
    yaw_tolerance: float = 0.9,  # normalized threshold [0, 1], where 1 = perfect alignment, 0.9 = ~25 degrees
    zero_vel_tolerance: float = 0.1,
    min_time: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Position and yaw control success condition.

    Terminates when drone reaches target position AND yaw alignment with near-zero velocity.
    Uses dot product between x-axis projection vectors for yaw alignment.

    Args:
        env: Environment
        command_name: Command name
        position_tolerance: Position tolerance (meters)
        yaw_tolerance: Yaw tolerance as dot product threshold [0, 1], where 1 = perfect alignment
        zero_vel_tolerance: Velocity tolerance (m/s)
        min_time: Minimum time to stay at target (seconds)
        asset_cfg: Asset configuration

    Returns:
        True when successful, False otherwise
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position, yaw and current state
    command = env.command_manager.get_term(command_name).command
    target_pos = command[:, :3]
    target_yaw = command[:, 3]  # 4th element is yaw

    current_pos = asset.data.root_pos_w
    current_vel = asset.data.root_lin_vel_b
    current_quat = asset.data.root_quat_w

    # calculate position distance
    pos_distance = torch.norm(current_pos - target_pos, dim=1)

    # calculate velocity magnitude
    vel_magnitude = torch.norm(current_vel, dim=1)

    # calculate yaw alignment using dot product method
    # Convert target yaw to unit vector in horizontal plane
    cos_target = torch.cos(target_yaw)
    sin_target = torch.sin(target_yaw)
    target_yaw_vec = torch.stack([cos_target, sin_target], dim=-1)

    # extract current yaw from quaternion and convert to unit vector
    qw, qx, qy, qz = current_quat[:, 0], current_quat[:, 1], current_quat[:, 2], current_quat[:, 3]
    current_yaw = torch.atan2(2 * (qw * qy + qx * qz), 1 - 2 * (qy * qy + qz * qz))

    # Convert current yaw to unit vector in horizontal plane (x-axis projection)
    cos_current = torch.cos(current_yaw)
    sin_current = torch.sin(current_yaw)
    current_yaw_vec = torch.stack([cos_current, sin_current], dim=-1)

    # Calculate dot product as alignment measure and normalize to [0, 1]
    yaw_alignment = torch.sum(target_yaw_vec * current_yaw_vec, dim=-1)
    normalized_alignment = (yaw_alignment + 1.0) * 0.5  # Convert from [-1,1] to [0,1]

    # check conditions
    pos_condition = pos_distance < position_tolerance
    yaw_condition = normalized_alignment > yaw_tolerance  # use normalized threshold
    vel_condition = vel_magnitude < zero_vel_tolerance

    # check if already at target for enough time
    if not hasattr(env, "position_yaw_success_timer"):
        env.position_yaw_success_timer = torch.zeros(env.num_envs, device=env.device)
    elif env.position_yaw_success_timer.shape[0] != env.num_envs:
        env.position_yaw_success_timer = torch.zeros(env.num_envs, device=env.device)

    # update success timer
    dt = env.step_dt
    currently_successful = pos_condition & yaw_condition & vel_condition
    env.position_yaw_success_timer[currently_successful] += dt
    env.position_yaw_success_timer[~currently_successful] = 0.0

    # check if held for sufficient time
    time_condition = env.position_yaw_success_timer >= min_time

    # success when all conditions are met
    success = (pos_condition & yaw_condition & vel_condition & time_condition)

    return success


# ============= L2F Hover termination functions ============= #

def l2f_flyaway(
    env: ManagerBasedRLEnv,
    max_distance: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2F flyaway termination: terminate when distance from env_origin exceeds threshold.

    Args:
        env: Environment
        max_distance: Maximum allowed distance from env_origin (meters)
        asset_cfg: Asset configuration

    Returns:
        True when distance exceeds max_distance
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    pos_relative = asset.data.root_pos_w - env.scene.env_origins
    distance = torch.norm(pos_relative, dim=1)
    return distance > max_distance
