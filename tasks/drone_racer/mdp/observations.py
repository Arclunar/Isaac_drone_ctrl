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
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def root_lin_vel_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Asset root linear velocity in the body frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel = asset.data.root_lin_vel_b
    log(env, ["vx", "vy", "vz"], lin_vel)
    return lin_vel

def projected_gravity_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Projected gravity vector in the body frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    projected_gravity_b = asset.data.projected_gravity_b
    log(env, ["gx", "gy", "gz"], projected_gravity_b)
    return projected_gravity_b


def root_ang_vel_b(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Asset root angular velocity in the body frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel = asset.data.root_ang_vel_b
    log(env, ["wx", "wy", "wz"], ang_vel)
    return ang_vel


def root_quat_w(
    env: ManagerBasedRLEnv, make_quat_unique: bool = False, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Asset root orientation (w, x, y, z) in the environment frame."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    quat = asset.data.root_quat_w
    log(env, ["qw", "qx", "qy", "qz"], quat)
    return math_utils.quat_unique(quat) if make_quat_unique else quat


def root_rotmat_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Asset root orientation (3x3 flattened rotation matrix) in the world frame."""
    asset: RigidObject = env.scene[asset_cfg.name]

    quat = asset.data.root_quat_w
    rotmat = math_utils.matrix_from_quat(quat)
    flat_rotmat = rotmat.view(-1, 9)
    log(env, ["r11", "r12", "r13", "r21", "r22", "r23", "r31", "r32", "r33"], flat_rotmat)
    return flat_rotmat


def root_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Asset root position in the world frame."""
    asset: RigidObject = env.scene[asset_cfg.name]
    position = asset.data.root_pos_w
    log(env, ["px", "py", "pz"], position)
    return position


def root_pose_g(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Asset root position in the gate frame."""
    asset: RigidObject = env.scene[asset_cfg.name]

    gate_pose_w = env.command_manager.get_term(command_name).command  # (num_envs, 7)
    drone_pose_w = asset.data.root_state_w[:, :7]  # (num_envs, 7)

    # Extract positions and quaternions
    gate_pos_w = gate_pose_w[:, :3]
    gate_quat_w = gate_pose_w[:, 3:7]
    drone_pos_w = drone_pose_w[:, :3]
    drone_quat_w = drone_pose_w[:, 3:7]

    # Compute drone pose in gate frame
    # Inverse gate quaternion
    gate_quat_w_inv = math_utils.quat_inv(gate_quat_w)

    # Position of drone in gate frame
    rel_pos = drone_pos_w - gate_pos_w
    drone_pos_g = math_utils.quat_rotate(gate_quat_w_inv, rel_pos)

    # Orientation of drone in gate frame
    drone_quat_g = math_utils.quat_mul(gate_quat_w_inv, drone_quat_w)

    # Concatenate position and quaternion
    position = torch.cat([drone_pos_g, drone_quat_g], dim=-1)

    return position


def next_gate_pose_g(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Asset root position in the gate frame."""
    gate_pose_w = env.command_manager.get_term(command_name).command  # (num_envs, 7)
    next_gate_pose_w = env.command_manager.get_term(command_name).next_gate  # (num_envs, 7)

    # Extract positions and quaternions
    gate_pos_w = gate_pose_w[:, :3]
    gate_quat_w = gate_pose_w[:, 3:7]
    next_gate_pos_w = next_gate_pose_w[:, :3]
    next_gate_quat_w = next_gate_pose_w[:, 3:7]

    # Compute drone pose in gate frame
    # Inverse gate quaternion
    gate_quat_w_inv = math_utils.quat_inv(gate_quat_w)

    # Position of drone in gate frame
    rel_pos = next_gate_pos_w - gate_pos_w
    next_gate_pos_g = math_utils.quat_rotate(gate_quat_w_inv, rel_pos)

    # Orientation of drone in gate frame
    next_gate_quat_g = math_utils.quat_mul(gate_quat_w_inv, next_gate_quat_w)

    # Concatenate position and quaternion
    position = torch.cat([next_gate_pos_g, next_gate_quat_g], dim=-1)

    return position


def target_pos_b(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Position of target in body frame."""

    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command[:, :3]
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    pos_b, _ = math_utils.subtract_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, target_pos_tensor)

    return pos_b


def distance_to_target(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Distance to target position.

    Args:
        env: Environment
        command_name: Command name
        asset_cfg: Asset configuration

    Returns:
        Euclidean distance to target
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position and current position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w

    # calculate distance
    distance = torch.norm(current_pos - target_pos, dim=1)

    return distance.unsqueeze(-1)


def position_error_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Position error in body frame.

    Args:
        env: Environment
        command_name: Command name
        asset_cfg: Asset configuration

    Returns:
        Position error in body frame [x_err, y_err, z_err]
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position and current position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w
    current_quat = asset.data.root_quat_w

    # calculate position error in world frame
    pos_error_world = target_pos - current_pos

    # convert to body frame
    pos_error_body = math_utils.quat_rotate(math_utils.quat_inv(current_quat), pos_error_world)

    return pos_error_body


def velocity_magnitude(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocity magnitude.

    Args:
        env: Environment
        asset_cfg: Asset configuration

    Returns:
        Velocity magnitude
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current velocity
    current_vel = asset.data.root_lin_vel_b

    # calculate velocity magnitude
    vel_magnitude = torch.norm(current_vel, dim=1)

    return vel_magnitude.unsqueeze(-1)


def angular_velocity_magnitude(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Angular velocity magnitude.

    Args:
        env: Environment
        asset_cfg: Asset configuration

    Returns:
        Angular velocity magnitude
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current angular velocity
    current_ang_vel = asset.data.root_ang_vel_b

    # calculate angular velocity magnitude
    ang_vel_magnitude = torch.norm(current_ang_vel, dim=1)

    return ang_vel_magnitude.unsqueeze(-1)


def height_above_ground(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Height above ground.

    Args:
        env: Environment
        asset_cfg: Asset configuration

    Returns:
        Height above ground
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current position
    current_pos = asset.data.root_pos_w

    # assume ground is at z=0
    height = current_pos[:, 2]

    return height.unsqueeze(-1)


def target_distance_vector_b(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Distance vector to target in body frame.

    Args:
        env: Environment
        command_name: Command name
        asset_cfg: Asset configuration

    Returns:
        Distance vector in body frame [dx, dy, dz]
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position and current position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w
    current_quat = asset.data.root_quat_w

    # calculate vector to target
    to_target = target_pos - current_pos

    # convert to body frame
    to_target_body = math_utils.quat_rotate(math_utils.quat_inv(current_quat), to_target)

    return to_target_body


def last_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current action."""
    return env.action_manager.action


def action_diff(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Action difference (current action - previous action)."""
    current_action = env.action_manager.action
    if hasattr(env.action_manager, 'previous_action'):
        action_diff = current_action - env.action_manager.previous_action
    else:
        # If no previous action stored, return zeros
        action_diff = torch.zeros_like(current_action)
        env.action_manager.previous_action = current_action.clone()

    # Store current action for next step
    env.action_manager.previous_action = current_action.clone()
    return action_diff


def target_pos_w(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Target position in world frame.

    Args:
        env: Environment
        command_name: Command name
        asset_cfg: Asset configuration

    Returns:
        Target position in world frame [x, y, z]
    """
    # get target position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    return target_pos


def imu_ang_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """IMU angular velocity in body frame."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    # get IMU angular velocity
    if hasattr(asset.data, 'imu_ang_vel_b'):
        ang_vel = asset.data.imu_ang_vel_b
    else:
        # fallback to body angular velocity
        ang_vel = asset.data.root_ang_vel_b

    return ang_vel


def imu_lin_acc(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """IMU linear acceleration in body frame."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    # get IMU linear acceleration
    if hasattr(asset.data, 'imu_lin_acc_b'):
        lin_acc = asset.data.imu_lin_acc_b
    else:
        # fallback to zeros if IMU not available
        lin_acc = torch.zeros(asset.data.root_ang_vel_b.shape, device=asset.device)

    return lin_acc


def imu_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """IMU orientation quaternion (w, x, y, z)."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    # get IMU orientation (same as robot orientation)
    if hasattr(asset.data, 'imu_quat_w'):
        quat = asset.data.imu_quat_w
    else:
        # fallback to robot orientation
        quat = asset.data.root_quat_w

    return quat


def target_yaw_w(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Target yaw as unit vector in horizontal plane.

    Args:
        env: Environment
        command_name: Command name

    Returns:
        Target yaw unit vector in horizontal plane [cos(yaw), sin(yaw)]
    """
    # get target yaw from command (4th and 5th elements for 2D vector)
    command = env.command_manager.get_term(command_name).command
    target_yaw_vector = command[:, 3:5]  # yaw vector is in elements 3 and 4

    return target_yaw_vector


def current_yaw_direction_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Current drone yaw direction as unit vector in horizontal plane.

    This function computes the drone's current yaw direction by projecting the body x-axis
    onto the horizontal plane and normalizing it.

    Args:
        env: Environment
        asset_cfg: Asset configuration

    Returns:
        Current yaw direction unit vector in horizontal plane [x_proj, y_proj]
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current orientation quaternion
    quat = asset.data.root_quat_w

    # define body x-axis vector (forward direction)
    x_axis_body = torch.tensor([1.0, 0.0, 0.0], device=quat.device).unsqueeze(0).expand(quat.shape[0], -1)

    # rotate body x-axis to world frame
    x_axis_world = math_utils.quat_apply(quat, x_axis_body)

    # project onto horizontal plane (set z component to 0)
    x_axis_horizontal = x_axis_world
    x_axis_horizontal[:, 2] = 0.0

    # normalize to get unit vector
    norm = torch.norm(x_axis_horizontal, dim=-1, keepdim=True)
    # Avoid division by zero for drones that are pointing straight up/down
    norm = torch.clamp(norm, min=1e-6)
    yaw_direction = x_axis_horizontal / norm

    return yaw_direction[:, :2]  # Return only x and y components


# ============= L2F Hover observations ============= #

def root_pos_relative_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Asset root position relative to env_origin in world frame.

    This gives position relative to the environment origin (i.e., the "zero" target
    for the L2F hover task).

    Returns:
        Position relative to env_origin (num_envs, 3)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    pos_relative = asset.data.root_pos_w - env.scene.env_origins
    log(env, ["rel_px", "rel_py", "rel_pz"], pos_relative)
    return pos_relative


def root_lin_vel_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Asset root linear velocity in world frame.

    Returns:
        Linear velocity in world frame (num_envs, 3)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel = asset.data.root_lin_vel_w
    log(env, ["vx_w", "vy_w", "vz_w"], lin_vel)
    return lin_vel


def action_history(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Past N_H actions flattened as a single observation vector.

    Retrieves the action history buffer from the first action term in the action manager.
    The buffer stores the last N_H clamped actions in chronological order (oldest first).

    Returns:
        Flattened action history (num_envs, N_H * action_dim)
    """
    action_term_names = list(env.action_manager._terms.keys())
    if not action_term_names:
        raise RuntimeError("No action terms found in action manager.")
    action_term = env.action_manager._terms[action_term_names[0]]
    history = action_term.action_history
    if history is None:
        raise RuntimeError(
            "Action history not available. Set action_history_length > 0 in ControlActionCfg."
        )
    return history


def motor_omega_real_obs(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Actual motor angular velocities after motor model (privileged info for critic).

    Returns:
        Motor angular velocities (num_envs, 4)
    """
    action_term_names = list(env.action_manager._terms.keys())
    if not action_term_names:
        raise RuntimeError("No action terms found in action manager.")
    action_term = env.action_manager._terms[action_term_names[0]]
    return action_term.motor_omega_real
