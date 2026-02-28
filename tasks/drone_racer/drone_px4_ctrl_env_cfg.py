# Copyright (c) 2024, Ziwen Zhuang and Your Name
# SPDX-License-Identifier: Apache-2.0

"""
Configuration for drone racing environment using PX4-style rate controller and control allocation.

This configuration uses the PX4 control pipeline including:
- Rate controller (PID with anti-windup)
- Control allocation (rotor geometry-based)
- Motor model (first-order dynamics)
- Force/torque computation

The action space is [throttle, roll_rate, pitch_rate, yaw_rate] normalized to [-1, 1].
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp.events import randomize_rigid_body_mass

from . import mdp
from assets.five_in_drone import FIVE_IN_DRONE


##
# Scene Configuration
##


@configclass
class DronePositionControlSceneCfg(InteractiveSceneCfg):
    """Scene configuration for drone control environment."""

    robot: ArticulationCfg = FIVE_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        debug_vis=True
    )
    
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0
        ),
    )


##
# MDP Configuration
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP using PX4 control pipeline.
    
    Actions are [throttle, roll_rate, pitch_rate, yaw_rate]:
    - throttle: normalized thrust [0, 1]
    - roll_rate: desired roll rate (rad/s), scaled by max_rate
    - pitch_rate: desired pitch rate (rad/s), scaled by max_rate
    - yaw_rate: desired yaw rate (rad/s), scaled by max_rate
    """
    px4_control_action = mdp.PX4ControlActionCfg(
        asset_name="robot",
        robot_config_name="generic_quad",  # Options: "generic_quad", "crazyflie", "racing", "large_quad"
        debug_vis=False,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""
    
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        projed_gravity_b = ObsTerm(func=mdp.projected_gravity_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        position = ObsTerm(func=mdp.root_pos_w)
        attitude = ObsTerm(func=mdp.root_quat_w)
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        height = ObsTerm(func=mdp.height_above_ground)

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        target_pos_w = ObsTerm(
            func=mdp.target_pos_w,
            params={"command_name": "position_command"}
        )

        velocity_magnitude = ObsTerm(func=mdp.velocity_magnitude)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""
    
    position_command = mdp.PositionControlCommandCfg(
        asset_name="robot",
        target_position_range=(
            (-3.0, 3.0),  # x 
            (-3.0, 3.0),  # y 
            (0.5, 3.0)    # z 
        ),
        resampling_time_range=(30.0, 60.0),  
        debug_vis=True,
    )


@configclass
class EventCfg:
    """Event specifications for the MDP."""
    
    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-2.0, 2.0),
                "y": (-2.0, 2.0),
                "z": (0.5, 2.0),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-2.0, 2.0),
                "y": (-2.0, 2.0),
                "z": (-1.0, 1.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    push_robot = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(5.0, 10.0),  
        params={
            "force_range": (-0.2, 0.2),
            "torque_range": (-0.05, 0.05),
        },
    )

    randomize_rigid_body_mass_event = EventTerm(
        func=randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (0.4, 0.6),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )


@configclass
class EventCfg_PLAY:
    """Event specifications for the MDP in play mode."""
    
    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.5, 1.5),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (0, 0),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP using PX4 control."""

    # 角速度惩罚：鼓励无人机保持稳定的角速度
    ang_vel_l2 = RewTerm(func=mdp.ang_vel_l2, weight=-0.1)

    # Action变化率惩罚：鼓励平滑的控制
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)

    # 远离目标惩罚：当远离目标时施加惩罚
    away_from_target_penalty = RewTerm(
        func=mdp.flyaway_position_control,
        weight=-50.0,  # 增加远离目标惩罚
        params={"target_xy_dis_max": 10.0, 
                "target_z_range": (-10.0, 10.0), 
                "command_name": "position_command"
        }
    )

    # 改进的到达目标奖励与yaw奖励相乘
    reach_target_yaw_combined = RewTerm(
        func=mdp.reach_target_yaw_combined_reward,
        weight=5.0,
        params={
            "command_name": "position_command",
            "tolerance": 5.0,  # 切换到指数奖励的距离阈值（米）
            "progress_scale": 1.0,  # 进步奖励的缩放因子
            "exponential_scale": 3.0,  # 指数奖励的增长速度
            "use_yaw_error": False
        }
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    flyaway = DoneTerm(
        func=mdp.flyaway_position_control,
        params={"target_xy_dis_max": 12, 
                "target_z_range": (-10.0, 12.0), 
                "command_name": "position_command"
        }
    )


@configclass
class DronePX4ControlEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the drone racing environment using PX4 control pipeline."""

    scene: DronePositionControlSceneCfg = DronePositionControlSceneCfg(
        num_envs=4096, env_spacing=2.5
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:

        self.scene.imu = None

        self.decimation = 4
        self.episode_length_s = 60.0 

        self.viewer.eye = (-15.0, -15.0, 15.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)

        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation


@configclass
class DronePX4ControlEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """Configuration for playing/testing the drone racing environment using PX4 control pipeline."""

    scene: DronePositionControlSceneCfg = DronePositionControlSceneCfg(
        num_envs=1, env_spacing=2.5
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg_PLAY()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:

        self.scene.imu = None

        self.events.push_robot = None
        self.decimation = 4
        self.episode_length_s = 10.0

        self.viewer.eye = (-15.0, -15.0, 15.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)

        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation

        self.commands.position_command.target_position_range = (
            (-3.0, 3.0),  # x 
            (-3.0, 3.0),  # y 
            (0.5, 3.0)    # z 
        )

        self.commands.position_command.resampling_time_range = (15.0, 15.0)
