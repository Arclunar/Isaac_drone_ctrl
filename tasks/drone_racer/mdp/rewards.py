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
    # Range: [-1, 1], where 1 = aligned, -1 = opposite
    yaw_alignment = torch.sum(target_yaw_vec * current_yaw_vec, dim=-1)

    # Normalize to [0, 1] range:
    # When dot_product = 1 (perfectly aligned): reward = 1
    # When dot_product = -1 (opposite): reward = 0
    # When dot_product = 0 (perpendicular): reward = 0.5
    # normalized_reward = (yaw_alignment + 1.0) * 0.5

    # cube the value
    # cubic_value = yaw_alignment * yaw_alignment * yaw_alignment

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
    # target yaw vector is in elements 3 and 4 (not needed here since yaw_alignment_reward handles it)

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
    yaw_reward = yaw_alignment_reward(env, command_name, asset_cfg)

    # Combine rewards multiplicatively
    if use_yaw_error:
        combined_reward = reach_target_reward * yaw_reward
    else:
        combined_reward = reach_target_reward

    return combined_reward


def yaw_error_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Simple penalty for yaw error.

    Penalizes yaw misalignment from the target yaw.

    Args:
        env: Environment
        command_name: Command name to get target position and yaw
        asset_cfg: Asset configuration

    Returns:
        Yaw error penalty (higher values mean worse alignment)
    """
    # Get yaw alignment reward and convert to penalty
    yaw_reward = yaw_alignment_reward(env, command_name, asset_cfg)

    # Convert reward to penalty: 0 penalty when perfectly aligned, 1 penalty when completely misaligned
    yaw_penalty = 1.0 - yaw_reward

    return yaw_penalty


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


def position_yaw_success_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    position_tolerance: float = 0.1,
    yaw_tolerance: float = 0.9,  # normalized threshold [0, 1], where 1 = perfect alignment
    zero_vel_tolerance: float = 0.1,
    min_time: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward for successfully reaching target position and yaw alignment.

    Provides a large reward when the drone reaches the termination condition
    for successful position and yaw control. Uses dot product for yaw alignment.

    Args:
        env: Environment
        command_name: Command name to get target position and yaw
        position_tolerance: Position tolerance (meters)
        yaw_tolerance: Yaw tolerance as dot product threshold [0, 1], where 1 = perfect alignment
        zero_vel_tolerance: Velocity tolerance (m/s)
        min_time: Minimum time to stay at target (seconds)
        reward_value: Reward value to give when successful
        asset_cfg: Asset configuration

    Returns:
        Reward value when success condition is met, 0 otherwise
    """
    # extract the used quantities
    asset: RigidObject = env.scene[asset_cfg.name]

    # get target position, yaw and current state
    command = env.command_manager.get_term(command_name).command
    target_pos = command[:, :3]
    target_yaw_vec = command[:, 3:5]  # target yaw vector in horizontal plane

    current_pos = asset.data.root_pos_w
    current_vel = asset.data.root_lin_vel_b
    current_quat = asset.data.root_quat_w

    # calculate position distance
    pos_distance = torch.norm(current_pos - target_pos, dim=1)

    # calculate velocity magnitude
    vel_magnitude = torch.norm(current_vel, dim=1)

    # calculate yaw alignment
    yaw_align_value = yaw_alignment_reward(env, command_name, asset_cfg)
    normalized_alignment = (yaw_align_value + 1.0) * 0.5

    # check conditions
    pos_condition = pos_distance < position_tolerance
    yaw_condition = normalized_alignment > yaw_tolerance  # use normalized threshold
    vel_condition = vel_magnitude < zero_vel_tolerance

    # check if already at target for enough time (reuse the timer from termination function)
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

    # give reward only when first achieving success (to avoid repeated rewards)
    if not hasattr(env, "position_yaw_success_given"):
        env.position_yaw_success_given = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    elif env.position_yaw_success_given.shape[0] != env.num_envs:
        env.position_yaw_success_given = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # give reward only once per episode when success is first achieved
    reward = torch.where(success & ~env.position_yaw_success_given,
                        torch.ones_like(success, dtype=torch.float32),
                        torch.zeros_like(success, dtype=torch.float32))

    # mark that reward has been given
    env.position_yaw_success_given = env.position_yaw_success_given | success

    return reward


def stable_hovering_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    distance_threshold: float = 1.0,
    use_yaw_alignment: bool = True,
    yaw_weight: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """稳定悬停奖励：在目标附近时给予基于距离、角速度和yaw对齐的综合奖励。

    当无人机接近目标位置时，此奖励函数会：
    1. 计算与目标的距离（距离越小奖励越高）
    2. 计算角速度大小（角速度越小奖励越高）
    3. 计算yaw对齐程度（朝向越正确奖励越高）
    4. 在目标附近时（distance < distance_threshold），给予更高的综合奖励

    Args:
        env: 环境
        command_name: 指令名称，用于获取目标位置和yaw
        distance_threshold: 距离阈值（米），小于此值时启用高奖励模式
        reward_factor: 奖励缩放因子
        use_yaw_alignment: 是否使用yaw对齐奖励
        yaw_weight: yaw对齐奖励的权重
        asset_cfg: 资产配置

    Returns:
        稳定悬停奖励值（包含yaw对齐）
    """
    # 提取所需量
    asset: RigidObject = env.scene[asset_cfg.name]

    # 获取目标位置
    target_pos = env.command_manager.get_term(command_name).command[:, :3]

    # 获取当前状态
    current_pos = asset.data.root_pos_w
    current_ang_vel = asset.data.root_ang_vel_b

    # 计算距离和角速度
    position_distance = torch.norm(current_pos - target_pos, dim=1)
    angular_vel_magnitude = torch.norm(current_ang_vel, dim=1)

    # 基础奖励：距离越近奖励越高
    distance_reward = torch.exp(-position_distance)

    # 稳定性奖励：角速度越小奖励越高
    stability_reward = torch.exp(-angular_vel_magnitude)

    # 计算yaw对齐奖励（如果启用）
    if use_yaw_alignment:
        yaw_reward = yaw_alignment_reward(env, command_name, asset_cfg)
        # 将yaw奖励从[-1,1]范围映射到[0,1]范围，作为乘法因子
        # yaw_reward已经是立方值，范围仍在[-1,1]
        yaw_alignment_factor = (yaw_reward + 1.0) * 0.5  # 映射到[0,1]
        # 应用权重，确保因子不会为0（避免完全消除其他奖励）
        yaw_alignment_factor = yaw_weight * yaw_alignment_factor + (1.0 - yaw_weight)
    else:
        yaw_alignment_factor = 1.0  # 不使用yaw对齐时因子为1

    # 判断是否在目标附近
    near_target = position_distance < distance_threshold

    # 在目标附近时，给予包含yaw对齐的高奖励
    combined_reward = torch.where(
        near_target,
        distance_reward * stability_reward * yaw_alignment_factor,  # 目标附近：包含yaw的高奖励
        distance_reward * 0.0  # 远离目标：低奖励，主要鼓励接近目标
    )

    return combined_reward

