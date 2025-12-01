# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def pos_error_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize asset pos from its target pos using L2 squared kernel."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    # Compute sum of squared errors
    return torch.sum(torch.square(asset.data.root_pos_w - target_pos_tensor), dim=1)


def pos_error_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str | None = None,
    target_pos: list | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize asset pos from its target pos using L2 squared kernel."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    if target_pos is None:
        target_pos = env.command_manager.get_term(command_name).command
        target_pos_tensor = target_pos[:, :3]
    else:
        target_pos_tensor = (
            torch.tensor(target_pos, dtype=torch.float32, device=asset.device).repeat(env.num_envs, 1)
            + env.scene.env_origins
        )

    distance = torch.norm(asset.data.root_pos_w - target_pos_tensor, dim=1)
    return 1 - torch.tanh(distance / std)


def progress(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize asset pos from its target pos using L2 squared kernel."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    previous_pos = env.command_manager.get_term(command_name).previous_pos
    current_pos = asset.data.root_pos_w

    prev_distance = torch.norm(previous_pos - target_pos, dim=1)
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    progress = prev_distance - current_distance

    return progress


def progress_weighted(
    env: ManagerBasedRLEnv,
    command_name: str,
    approach_weight: float = 1.0,
    retreat_penalty: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weighted progress reward with different weights for approaching and retreating.

    Provides asymmetric rewards for moving towards vs away from target:
    - Approaching target: reward = approach_weight * distance_reduction
    - Retreating from target: penalty = retreat_penalty * distance_increase

    Args:
        env: Environment
        command_name: Command name to get target position
        approach_weight: Weight for approaching target (positive reward)
        retreat_penalty: Weight for retreating from target (negative penalty)
        asset_cfg: Asset configuration

    Returns:
        Weighted progress reward (positive for approaching, negative for retreating)
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    previous_pos = env.command_manager.get_term(command_name).previous_pos
    current_pos = asset.data.root_pos_w

    prev_distance = torch.norm(previous_pos - target_pos, dim=1)
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    # Calculate raw progress (positive = approaching, negative = retreating)
    raw_progress = prev_distance - current_distance

    # Apply different weights based on direction
    # Use torch.where to apply different weights for positive vs negative progress
    weighted_progress = torch.where(
        raw_progress >= 0,  # Approaching target
        approach_weight * raw_progress,  # Positive reward
        retreat_penalty * raw_progress    # Negative penalty (retreat_penalty > 0 makes it more negative)
    )

    return weighted_progress


def gate_passed(
    env: ManagerBasedRLEnv,
    command_name: str | None = None,
) -> torch.Tensor:
    """Reward for passing a gate."""
    missed = (-1.0) * env.command_manager.get_term(command_name).gate_missed
    passed = (1.0) * env.command_manager.get_term(command_name).gate_passed
    return missed + passed


def lookat_next_gate(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for looking at the next gate."""

    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    drone_pos = asset.data.root_pos_w
    drone_att = asset.data.root_quat_w
    next_gate_pos = env.command_manager.get_term(command_name).command[:, :3]

    vec_to_gate = next_gate_pos - drone_pos
    vec_to_gate = math_utils.normalize(vec_to_gate)

    x_axis = torch.tensor([1.0, 0.0, 0.0], device=asset.device).expand(env.num_envs, 3)
    drone_x_axis = math_utils.quat_apply(drone_att, x_axis)
    drone_x_axis = math_utils.normalize(drone_x_axis)

    dot = (drone_x_axis * vec_to_gate).sum(dim=1).clamp(-1.0, 1.0)
    angle = torch.acos(dot)
    return torch.exp(-angle / std)


def ang_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize base angular velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1)


def distance_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Distance-based reward function. Closer to target yields higher reward.

    Args:
        env: Environment
        command_name: Command name
        asset_cfg: Asset configuration

    Returns:
        Reward value in range [0, 1], closer to 0 distance yields higher reward
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w

    # calculate distance
    distance = torch.norm(current_pos - target_pos, dim=1)

    # use negative exponential, smaller distance gives higher reward
    # when distance is 0, reward is 1, as distance increases reward approaches 0
    reward = torch.exp(-distance)

    return reward


def reach_target_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float = 1.5,
    progress_scale: float = 1.0,
    exponential_scale: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Improved reward for reaching target position with smooth transition.

    Phase 1 (outside tolerance): Rewards progress towards target (getting closer)
    Phase 2 (inside tolerance): Exponential reward that grows rapidly as drone gets closer
    The two phases smoothly connect at the tolerance boundary.

    Args:
        env: Environment
        command_name: Command name
        tolerance: Distance threshold to switch from progress to exponential reward (meters)
        progress_scale: Scaling factor for progress reward (default: 1.0)
        exponential_scale: Scaling factor for exponential reward, higher = faster growth (default: 3.0)
        asset_cfg: Asset configuration

    Returns:
        Reward value that encourages approaching and reaching target
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position and current/previous position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w
    previous_pos = env.command_manager.get_term(command_name).previous_pos

    # calculate distances
    current_distance = torch.norm(current_pos - target_pos, dim=1)
    previous_distance = torch.norm(previous_pos - target_pos, dim=1)

    # Phase 1: Progress reward (reward for getting closer)
    progress = previous_distance - current_distance  # positive when getting closer
    progress_reward = progress_scale * progress

    # Phase 2: Exponential reward (rapidly increasing as distance decreases)
    # Use exp(-k*d) where k is exponential_scale/tolerance for smooth connection
    exponential_reward = torch.exp(-exponential_scale * current_distance / tolerance)
    
    # Calculate the baseline value at tolerance boundary for smooth connection
    # At distance = tolerance, exponential reward = exp(-exponential_scale)
    baseline_at_boundary = torch.exp(torch.tensor(-exponential_scale, device=current_distance.device))
    
    # Shift exponential reward to start from 0 at tolerance boundary
    # and scale to match progress reward magnitude
    shifted_exponential = (exponential_reward - baseline_at_boundary) * progress_scale * tolerance

    # Combine: use progress reward outside tolerance, exponential inside
    in_tolerance = current_distance < tolerance
    reward = torch.where(
        in_tolerance,
        shifted_exponential,
        progress_reward
    )

    return reward


def velocity_penalty(
    env: ManagerBasedRLEnv,
    max_vel: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Velocity penalty function. Faster speed yields larger penalty.

    Args:
        env: Environment
        max_vel: Maximum speed (m/s)
        asset_cfg: Asset configuration

    Returns:
        Penalty value
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current velocity
    current_vel = asset.data.root_lin_vel_b
    vel_magnitude = torch.norm(current_vel, dim=1)

    # use ReLU function, penalty starts when speed exceeds max_vel
    penalty = torch.clamp(vel_magnitude - max_vel, min=0.0)

    return penalty



def action_change_penalty(
    env: ManagerBasedRLEnv,
    squared: bool = False,
) -> torch.Tensor:
    """Action change penalty to reduce jittering and encourage smooth control.

    Penalizes large changes between consecutive actions to reduce oscillations
    and encourage smoother control inputs.

    Args:
        env: Environment
        weight: Weight factor for the penalty (default: 1.0)

    Returns:
        Penalty based on the L2 norm of action changes
    """
    current_action = env.action_manager.action
    if hasattr(env.action_manager, 'previous_action'):
        action_change = current_action - env.action_manager.previous_action
        if squared:
            penalty = torch.sum(action_change ** 2, dim=1)
        else:
            penalty = torch.norm(action_change, dim=1)
    else:
        # If no previous action stored, return zero penalty
        penalty = torch.zeros(current_action.shape[0], device=current_action.device)
        env.action_manager.previous_action = current_action.clone()

    # Store current action for next step
    env.action_manager.previous_action = current_action.clone()
    return penalty


def excess_tilt_penalty(
    env: ManagerBasedRLEnv,
    max_tilt_degrees: float = 30.0,  # degrees
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Stability reward that penalizes excessive tilt using dot product.

    Calculates the dot product between the drone's body z-axis and world up vector (0,0,1).
    When tilt exceeds max_tilt_degrees, provides a penalty proportional to the excess.

    Args:
        env: Environment
        max_tilt_degrees: Maximum acceptable tilt angle in degrees
        asset_cfg: Asset configuration

    Returns:
        Stability score: positive reward when upright, negative penalty when excessive tilt
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get orientation quaternion
    quat = asset.data.root_quat_w

    # Define body z-axis vector (up direction in body frame) and world up vector
    body_z_axis = torch.tensor([0.0, 0.0, 1.0], device=quat.device).unsqueeze(0).expand(quat.shape[0], -1)
    world_up = torch.tensor([0.0, 0.0, 1.0], device=quat.device).unsqueeze(0).expand(quat.shape[0], -1)

    # Rotate body z-axis to world frame
    body_z_world = math_utils.quat_apply(quat, body_z_axis)

    # Calculate dot product: range [-1, 1]
    # 1 = perfectly aligned (upright), 0 = 90° tilt, -1 = upside down
    dot_product = torch.sum(body_z_world * world_up, dim=-1)

    # Convert dot product to tilt angle in radians
    tilt_angle = torch.acos(dot_product)

    # Convert max_tilt_degrees to radians
    max_tilt_radians = torch.tensor(math.radians(max_tilt_degrees), device=tilt_angle.device)

    # Calculate penalty for excessive tilt
    # No penalty when tilt_angle <= max_tilt_radians
    excess_tilt = torch.clamp(tilt_angle - max_tilt_radians, min=0.0)

    # Penalty increases quadratically with excess tilt
    penalty = excess_tilt * excess_tilt

    return penalty

def angular_acceleration_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalty based on angular acceleration (change in angular velocity).

    This penalizes sudden changes in rotation rate, encouraging smooth
    rotational movements and reducing jerkiness.

    Args:
        env: Environment
        asset_cfg: Asset configuration

    Returns:
        Penalty value based on angular acceleration magnitude
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get current and previous angular velocity
    current_ang_vel = asset.data.root_ang_vel_b

    # get previous angular velocity from history if available
    # Note: This requires the environment to store previous angular velocity
    # If not available, we can use a simple approximation
    if hasattr(env, '_prev_ang_vel'):
        prev_ang_vel = env._prev_ang_vel
    else:
        # Initialize storage for next step
        prev_ang_vel = torch.zeros_like(current_ang_vel)

    # Store current for next step
    env._prev_ang_vel = current_ang_vel.clone()

    # Calculate angular acceleration (change in angular velocity)
    dt = env.cfg.sim.dt * env.cfg.decimation
    ang_acceleration = (current_ang_vel - prev_ang_vel) / dt

    # Return L2 norm of angular acceleration
    return torch.norm(ang_acceleration, dim=1)


def yaw_alignment_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Yaw alignment reward using dot product between x-axis projection vectors.

    Rewards the drone for aligning its x-axis projection with the target yaw direction.
    The reward is normalized to [0, 1] range for better training stability.

    Args:
        env: Environment
        command_name: Command name to get target position and yaw
        asset_cfg: Asset configuration

    Returns:
        Yaw alignment reward in range [0, 1], where 1 = perfectly aligned, 0 = opposite direction
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target yaw vector from command (elements 3 and 4 for 2D vector)
    command = env.command_manager.get_term(command_name).command
    target_yaw_vec = command[:, 3:5]  # target yaw vector in horizontal plane

    # get current drone orientation
    current_quat = asset.data.root_quat_w

    # define body x-axis vector (forward direction)
    x_axis_body = torch.tensor([1.0, 0.0, 0.0], device=current_quat.device).unsqueeze(0).expand(current_quat.shape[0], -1)

    # rotate body x-axis to world frame
    x_axis_world = math_utils.quat_apply(current_quat, x_axis_body)

    # project onto horizontal plane (set z component to 0)
    x_axis_horizontal = x_axis_world
    x_axis_horizontal[:, 2] = 0.0

    # normalize to get unit vector
    norm = torch.norm(x_axis_horizontal, dim=-1, keepdim=True)
    # Avoid division by zero for drones that are pointing straight up/down
    norm = torch.clamp(norm, min=1e-6)
    current_yaw_vec = x_axis_horizontal / norm
    current_yaw_vec = current_yaw_vec[:, :2]  # Return only x and y components

    # Calculate dot product as alignment measure
    yaw_alignment = torch.sum(target_yaw_vec * current_yaw_vec, dim=-1)

    # square the value but keep the sign
    squared_value = yaw_alignment * torch.abs(yaw_alignment)

    return squared_value


def reach_target_yaw_combined_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float = 1.5,
    progress_scale: float = 1.0,
    exponential_scale: float = 3.0,
    use_yaw_error: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Combined reward that multiplies reach_target reward with simple yaw alignment reward.

    Combines the sophisticated distance-based reward from reach_target_reward
    with simple yaw alignment towards the target yaw.

    Args:
        env: Environment
        command_name: Command name to get target position and yaw
        tolerance: Distance threshold for exponential reward phase (meters)
        progress_scale: Scaling factor for progress reward
        exponential_scale: Scaling factor for exponential reward
        asset_cfg: Asset configuration

    Returns:
        Combined reward value (reach_target_reward * yaw_reward)
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get command and extract position and yaw
    command = env.command_manager.get_term(command_name).command
    target_pos = command[:, :3]

    # get current drone state
    current_pos = asset.data.root_pos_w

    # Calculate reach_target reward (from existing function)
    # Phase 1: Progress reward (reward for getting closer)
    previous_pos = env.command_manager.get_term(command_name).previous_pos
    previous_distance = torch.norm(previous_pos - target_pos, dim=1)
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    progress = previous_distance - current_distance  # positive when getting closer
    progress_reward = progress_scale * progress

    # Phase 2: Exponential reward (rapidly increasing as distance decreases)
    exponential_reward = torch.exp(-exponential_scale * current_distance / tolerance)
    baseline_at_boundary = torch.exp(torch.tensor(-exponential_scale, device=current_distance.device))
    shifted_exponential = (exponential_reward - baseline_at_boundary) * progress_scale * tolerance

    # Combine: use progress reward outside tolerance, exponential inside
    in_tolerance = current_distance < tolerance
    reach_target_reward = torch.where(
        in_tolerance,
        shifted_exponential,
        progress_reward
    )

    # Get simple yaw alignment reward
    yaw_reward = yaw_alignment_reward(env, command_name, asset_cfg=asset_cfg)

    # Combine rewards multiplicatively
    if use_yaw_error:
        combined_reward = reach_target_reward * yaw_reward
    else:
        combined_reward = reach_target_reward

    return combined_reward


def position_error_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    max_distance: float = 1.0,
    exponential: bool = True,
) -> torch.Tensor:
    """Penalty based on distance from target position.

    Args:
        env: Environment
        command_name: Command name for target position
        max_distance: Maximum distance for linear penalty scaling
        exponential: Whether to use exponential scaling for penalty

    Returns:
        Penalty value (higher when farther from target)
    """
    # extract the used quantities
    asset: RigidObject = env.scene[SceneEntityCfg("robot").name]

    # get target position and current position
    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w

    # calculate distance
    distance = torch.norm(current_pos - target_pos, dim=1)

    if exponential:
        # Exponential penalty that grows with distance
        penalty = torch.exp(distance / max_distance) - 1.0
    else:
        # Linear penalty scaled by max_distance
        penalty = distance / max_distance

    return penalty
