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


def ang_vel_b_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize base angular velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b), dim=1)


def lin_vel_b_l2(
    env: ManagerBasedRLEnv, 
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize base linear velocity using L2 squared kernel.
    
    Encourages the drone to minimize velocity (hover with near-zero velocity).
    
    Args:
        env: Environment
        asset_cfg: Asset configuration
    
    Returns:
        Penalty value (L2 squared norm), higher when velocity is large
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    # L2 squared norm of linear velocity: ||v||^2
    return torch.sum(torch.square(asset.data.root_lin_vel_b), dim=1)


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


def pen_excess_tilt(
    env: ManagerBasedRLEnv,
    max_tilt_degrees: float = 30.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize excessive tilt with quadratic penalty.

    Calculates tilt angle between body z-axis and world z-axis.
    When tilt exceeds max_tilt_degrees, penalty increases quadratically.

    Args:
        env: Environment
        max_tilt_degrees: Maximum acceptable tilt angle in degrees
        asset_cfg: Asset configuration

    Returns:
        Quadratic penalty for excess tilt (0 when within limit)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w

    # Calculate tilt: angle between body z-axis and world z-axis
    body_z = torch.tensor([0.0, 0.0, 1.0], device=quat.device).unsqueeze(0).expand(quat.shape[0], -1)
    body_z_world = math_utils.quat_rotate(quat, body_z)
    tilt_angle = torch.acos(torch.clamp(body_z_world[:, 2], -1.0, 1.0))

    # Quadratic penalty for excess tilt
    max_tilt_rad = max_tilt_degrees * torch.pi / 180.0
    excess_tilt = torch.clamp(tilt_angle - max_tilt_rad, min=0.0)
    penalty = excess_tilt * excess_tilt

    return penalty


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
    yaw_alignment = torch.sum(target_yaw_vec * current_yaw_vec, dim=-1).clamp(-1.0, 1.0)

    # Use acos to convert dot product to angle error, then normalize to [-1, 1]
    # acos shaping: d(reward)/d(dot) = 2/(π·√(1-dot²)) → ∞ as dot→1,
    # providing much stronger gradient near zero yaw error compared to dot²
    yaw_error_angle = torch.acos(yaw_alignment)  # [0, π]
    reward = 1.0 - 2.0 * yaw_error_angle / math.pi  # [1, -1]: 1=aligned, -1=opposite

    return reward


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


def reach_target_exponential_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float = 1.5,
    exponential_scale: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential reward that increases rapidly as the drone approaches the target.

    Uses only the exponential component: exp(-scale * distance / tolerance),
    shifted so that the reward is 0 at the tolerance boundary and approaches
    a maximum as distance approaches 0.

    Args:
        env: Environment
        command_name: Command name to get target position
        tolerance: Distance normalization factor (meters)
        exponential_scale: Controls how steeply reward rises near the target
        asset_cfg: Asset configuration

    Returns:
        Exponential proximity reward, 0 at tolerance boundary, max near target
    """
    asset: RigidObject = env.scene[asset_cfg.name]

    target_pos = env.command_manager.get_term(command_name).command[:, :3]
    current_pos = asset.data.root_pos_w
    current_distance = torch.norm(current_pos - target_pos, dim=1)

    exponential_reward = torch.exp(-exponential_scale * current_distance / tolerance)
    baseline_at_boundary = torch.exp(torch.tensor(-exponential_scale, device=current_distance.device))
    shifted_exponential = exponential_reward - baseline_at_boundary

    return shifted_exponential


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize large differences between consecutive actions using L2 norm.
    
    This encourages smooth control by penalizing rapid changes in action commands.
    Uses the tanh-mapped actions (clamped_actions) rather than raw MLP outputs
    to properly penalize changes in the actual control commands.
    
    Args:
        env: The RL environment.
        
    Returns:
        Penalty based on the squared L2 norm of action differences.
    """
    # Get the action term - assumes there's a control action term
    action_term_names = list(env.action_manager._terms.keys())
    if not action_term_names:
        return torch.zeros(env.num_envs, device=env.device)
    
    # Get the first action term (usually "control_action")
    action_term = env.action_manager._terms[action_term_names[0]]
    
    # Check if action term has previous_actions attribute
    if hasattr(action_term, 'has_previous_action') and action_term.has_previous_action:
        # Use clamped_actions (after tanh) instead of raw_actions
        # This penalizes changes in actual control commands, not raw MLP outputs
        current_action = action_term.clamped_actions
        previous_action = action_term.previous_actions
        action_diff = current_action - previous_action
        # Return squared L2 norm: sum of squared differences
        return torch.sum(torch.square(action_diff), dim=1)
    else:
        # First step: no previous action, return zero penalty
        return torch.zeros(env.num_envs, device=env.device)


def action_limit_penalty(env: ManagerBasedRLEnv, threshold: float = 1.0) -> torch.Tensor:
    """Penalize actions that exceed the specified threshold.
    
    This encourages the policy to keep actions within the valid range [-threshold, threshold].
    The penalty is based on how much the action exceeds the threshold.
    
    Args:
        env: The RL environment.
        threshold: The maximum allowed absolute value for actions (default: 1.0).
        
    Returns:
        Penalty based on how much actions exceed the threshold.
    """
    # Get the action term
    action_term_names = list(env.action_manager._terms.keys())
    if not action_term_names:
        return torch.zeros(env.num_envs, device=env.device)
    
    # Get the first action term (usually "control_action")
    action_term = env.action_manager._terms[action_term_names[0]]
    
    # Get raw actions before clamping
    actions = action_term.raw_actions
    
    # Calculate how much each action exceeds the threshold
    # For actions > threshold: (action - threshold)^2
    # For actions < -threshold: (action + threshold)^2
    # For actions within [-threshold, threshold]: 0
    excess = torch.clamp(torch.abs(actions) - threshold, min=0.0)
    
    # Return sum of squared excesses
    return torch.sum(torch.square(excess), dim=1)

# ============= L2F Hover reward functions ============= #

def l2f_pos_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2F position penalty: ||p||_2^2 relative to env_origin.

    Returns:
        Squared L2 norm of position relative to env_origin (num_envs,)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    pos_relative = asset.data.root_pos_w - env.scene.env_origins
    return torch.sum(torch.square(pos_relative), dim=1)


def l2f_att_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2F attitude penalty: (1 - q_w^2).

    Penalizes deviation from upright orientation. When q_w = ±1 (identity rotation),
    penalty is 0. Maximum penalty of 1 when q_w = 0 (90° tilt).

    Returns:
        Attitude penalty (num_envs,)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    quat = asset.data.root_quat_w  # (num_envs, 4) with (w, x, y, z) convention
    q_w = quat[:, 0]  # scalar component
    return 1.0 - q_w * q_w


def l2f_vel_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2F linear velocity penalty: ||v||_2^2 in world frame.

    Returns:
        Squared L2 norm of linear velocity (num_envs,)
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_w), dim=1)


def l2f_survival(env: ManagerBasedRLEnv) -> torch.Tensor:
    """L2F survival reward: constant +1 per step (scaled by weight in RewardsCfg).

    Returns:
        Ones tensor (num_envs,)
    """
    return torch.ones(env.num_envs, device=env.device)