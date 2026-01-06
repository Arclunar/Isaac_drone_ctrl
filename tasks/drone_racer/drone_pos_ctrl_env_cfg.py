# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""无人机位置控制环境配置。

这个模块定义了用于无人机位置控制任务的环境配置。
主要目标是训练无人机飞到指定目标位置并保持悬停（速度接近0）。
"""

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
from isaaclab.envs.mdp.events import randomize_rigid_body_mass  # 域随机化官方实现

from . import mdp
from assets.five_in_drone import FIVE_IN_DRONE  # isort:skip


@configclass
class DronePositionControlSceneCfg(InteractiveSceneCfg):

    # ground = AssetBaseCfg(
    #     prim_path="/World/Ground",
    #     spawn=sim_utils.GroundPlaneCfg(),
    # )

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


@configclass
class ActionsCfg:
    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(
        use_motor_model=True
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        projed_gravity_b = ObsTerm(func=mdp.projected_gravity_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        # current_yaw_direction = ObsTerm(func=mdp.current_yaw_direction_w)

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        # target_yaw_w = ObsTerm(
        #     func=mdp.target_yaw_w,
        #     params={"command_name": "position_command"}
        # )

        actions = ObsTerm(func=mdp.last_action)
        # attitude = ObsTerm(func=mdp.root_quat_w)
        # height = ObsTerm(func=mdp.height_above_ground)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        position = ObsTerm(func=mdp.root_pos_w)
        attitude = ObsTerm(func=mdp.root_quat_w)
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        # current_yaw_direction = ObsTerm(func=mdp.current_yaw_direction_w)
        height = ObsTerm(func=mdp.height_above_ground)

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        target_pos_w = ObsTerm(
            func=mdp.target_pos_w,
            params={"command_name": "position_command"}
        )

        # target_yaw_w = ObsTerm(
        #     func=mdp.target_yaw_w,
        #     params={"command_name": "position_command"}
        # )

        velocity_magnitude = ObsTerm(func=mdp.velocity_magnitude)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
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

    # 使用自定义质量随机化函数，避免官方实现影响 props 组件
    # randomize_rigid_body_mass_event = EventTerm(
    #     func=mdp.randomize_body_mass_only,
    #     mode="startup",
    #     params={
    #         "asset_cfg_name": "robot",
    #         "mass_range": (0.4, 0.6),
    #         "body_name": "body",  # Only randomize the main body, not props
    #     },
    # )
    
    # 官方实现
    randomize_rigid_body_mass_event = EventTerm(
        func=randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

@configclass
class EventCfg_PLAY:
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

    push_robot = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(5.0, 10.0),  
        params={
            "force_range": (-0.2, 0.2),
            "torque_range": (-0.05, 0.05),
        },
    )

    # randomize_rigid_body_mass = EventTerm(
    #     func= randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="body"),
    #         "mass_distribution_params": (1.0, 1.0),
    #         "operation": "abs",
    #         "recompute_inertia" : True,
    #         },
    # )


@configclass
class CommandsCfg:
    position_command = mdp.PositionControlCommandCfg(
        asset_name="robot",
        
        # x, y ,z , yaw (radians)
        # fixed_target_positions = [0.0, 0.0, 1.5 , 0.0], 

        target_position_range=(
            (-3.0, 3.0),  # x 
            (-3.0, 3.0),  # y 
            (0.5, 3.0)    # z 
        ),
        resampling_time_range=(30.0, 60.0),  
        debug_vis=True,
    )


@configclass
class RewardsCfg:

    # Progress奖励：鼓励比上一次更接近目标
    # progress_reward = RewTerm(
    #     func=mdp.progress,
    #     weight=40.0, 
    #     params={"command_name": "position_command"}
    # )

    # 靠近和远离赋予不同的权重
    # progress_reward = RewTerm(
    #     func=mdp.progress_weighted,
    #     weight=40.0,  
    #     params={"command_name": "position_command",
    #             "approach_weight":1.0,
    #             "retreat_penalty":3.0
    #     }
    # )

    # 速度惩罚：鼓励平稳飞行
    # velocity_penalty = RewTerm(
    #     func=mdp.velocity_penalty,
    #     weight=-5,  # 降低惩罚权重
    #     params={"max_vel": 1.0}
    # )

    # 碰撞惩罚
    # collision_penalty = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-500.0,  # 保持较高的碰撞惩罚
    #     params={"sensor_cfg": SceneEntityCfg("collision_sensor"), 
    #     "threshold": 0.01
    #     }
    # )



    # 角速度惩罚：鼓励无人机保持稳定的角速度
    ang_vel_l2 = RewTerm(func=mdp.ang_vel_l2, weight=-0.01)

    # Action变化率惩罚：鼓励平滑的控制
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # Action限制惩罚：惩罚超出 [-1, 1] 范围的action
    action_limit_penalty = RewTerm(
        func=mdp.action_limit_penalty, 
        weight=-50.0,
        params={"threshold": 1.0}
    )

    # 远离目标惩罚：当远离目标时施加惩罚
    away_from_target_penalty = RewTerm(
        func=mdp.flyaway_position_control,
        weight=-50.0,  # 增加远离目标惩罚
        params={"distance": 10.0, 
                "height_range": (-10.0, 10.0), 
                "command_name": "position_command"
        }
    )

    # 单独的yaw对齐奖励
    # yaw_alignment_reward = RewTerm(
    #     func=mdp.yaw_alignment_reward,
    #     weight=20.0,  
    #     params={"command_name": "position_command"}
    # )

    # 改进的到达目标奖励与yaw奖励相乘
    reach_target_yaw_combined = RewTerm(
        func=mdp.reach_target_yaw_combined_reward,
        weight=1.0,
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

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    flyaway = DoneTerm(
        func=mdp.flyaway_position_control,
        params={"distance": 12, 
                "height_range": (-10.0, 12.0), 
                "command_name": "position_command"
        }
    )

    # collision = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={"sensor_cfg": SceneEntityCfg("collision_sensor"), 
    #             "threshold": 0.01
    #     }
    # )


@configclass
class DronePositionControlEnvCfg(ManagerBasedRLEnvCfg):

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
class DronePositionControlEnvCfg_PLAY(ManagerBasedRLEnvCfg):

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