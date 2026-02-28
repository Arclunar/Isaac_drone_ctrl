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
from isaaclab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg
from isaaclab.envs.mdp.events import randomize_rigid_body_mass

from . import mdp
from assets.five_in_drone import FIVE_IN_DRONE  # isort:skip
from .config.x500_config import X500_CONFIG, X500_RATE_CONTROLLER_CONFIG  # isort:skip
from .config.c5_lidar_config import C5_LIDAR_CONFIG, C5_LIDAR_RATE_CONTROLLER_CONFIG  # isort:skip  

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
        # physics_config=X500_CONFIG,
        # rate_controller_config=X500_RATE_CONTROLLER_CONFIG,
        physics_config=C5_LIDAR_CONFIG,
        rate_controller_config=C5_LIDAR_RATE_CONTROLLER_CONFIG,
        # control_mode="ang_vel_dynamics",
        control_mode="body_rate",
        ang_vel_domain_randomization=False
    )


@configclass
class ActionsCfg_PLAY:
    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(
        # physics_config=X500_CONFIG,
        # rate_controller_config=X500_RATE_CONTROLLER_CONFIG,
        physics_config=C5_LIDAR_CONFIG,
        rate_controller_config=C5_LIDAR_RATE_CONTROLLER_CONFIG,
        # control_mode="ang_vel_dynamics",
        control_mode="body_rate",
        ang_vel_domain_randomization=False
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel_b = ObsTerm(
            func=mdp.root_lin_vel_b,
            noise=GaussianNoiseCfg(mean=0.0, std=0.01)
        )
        proj_gravity_b = ObsTerm(
            func=mdp.projected_gravity_b,
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01)
        )
        ang_vel_b = ObsTerm(
            func=mdp.root_ang_vel_b,
            noise=GaussianNoiseCfg(mean=0.0, std=0.01)
        )

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"},
            noise=GaussianNoiseCfg(mean=0.0, std=0.01)
        )

        # current_yaw_direction = ObsTerm(
        #     func=mdp.current_yaw_direction_w,
        #     noise=GaussianNoiseCfg(mean=0.0, std=0.01)
        # )

        # target_yaw_w = ObsTerm(
        #     func=mdp.target_yaw_w,
        #     params={"command_name": "position_command"},
        # )

        last_actions = ObsTerm(func=mdp.last_action)
        # attitude = ObsTerm(func=mdp.root_quat_w)
        # height = ObsTerm(func=mdp.height_above_ground)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        lin_vel_b = ObsTerm(func=mdp.root_lin_vel_b)
        proj_gravity_b = ObsTerm(func=mdp.projected_gravity_b)
        ang_vel_b = ObsTerm(func=mdp.root_ang_vel_b)

        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        # current_yaw_direction = ObsTerm(func=mdp.current_yaw_direction_w)

        # target_yaw_w = ObsTerm(
        #     func=mdp.target_yaw_w,
        #     params={"command_name": "position_command"}
        # )

        last_actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False  # Critic 不需要噪声
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ObservationsCfg_PLAY(ObservationsCfg):
    """Observation configuration for PLAY mode without noise.
    
    Inherits from ObservationsCfg and disables noise by setting enable_corruption=False.
    All observation terms are inherited, only the noise flag is changed.
    """
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        """Policy observations without noise for clean testing."""
        
        def __post_init__(self) -> None:
            self.enable_corruption = True  
            self.concatenate_terms = True

    # CriticCfg 自动继承，不需要任何修改
    policy: PolicyCfg = PolicyCfg()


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
                # "x": (-2.0, 2.0),
                # "y": (-2.0, 2.0),
                # "z": (-1.0, 1.0),
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
                # "roll": (-2.0, 2.0),
                # "pitch": (-2.0, 2.0),
                # "yaw": (-0.5, 0.5),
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

    # 无人机质量和惯量域随机化 (匹配目标平台 + 轻微随机化)
    # 注意: 惯量会随质量同步缩放以保持物理正确性 (I ∝ m)
    randomize_drone_physics = EventTerm(
        func=mdp.randomize_drone_mass_inertia,
        mode="startup",
        params={
            "asset_cfg_name": "robot",
            "body_name": "body",
            "mass_scale_range": (0.95, 1.05), 
            "physics_config": C5_LIDAR_CONFIG, 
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

    # 无人机质量和惯量设置 (无随机化，用于测试)
    # 评估时使用固定的无人机物理参数 (无域随机化)
    # 注意: 惯量会随质量同步缩放以保持物理正确性 (I ∝ m)
    set_drone_physics = EventTerm(
        func=mdp.randomize_drone_mass_inertia,
        mode="reset",
        params={
            "asset_cfg_name": "robot",
            "body_name": "body",
            "mass_scale_range": (0.95, 1.05),  # 固定质量和惯量
            "physics_config": C5_LIDAR_CONFIG, 
        },
    )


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

    # 线速度惩罚：鼓励无人机保持低速（悬停时速度接近0）
    # lin_vel_b_l2 = RewTerm(
    #     func=mdp.lin_vel_b_l2, 
    #     weight=-0.5
    # )

    # 角速度惩罚：鼓励无人机保持稳定的角速度
    ang_vel_b_l2 = RewTerm(func=mdp.ang_vel_b_l2, weight=-0.1)

    # Action变化率惩罚：鼓励平滑的控制
    action_rate_l2_clamped = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.5)

    # Action限制惩罚：惩罚超出 [-1, 1] 范围的action
    # 已禁用：改用 tanh 激活函数在 action 层自然地将输出限制在 [-1, 1]
    # action_limit_penalty = RewTerm(
    #     func=mdp.action_limit_penalty, 
    #     weight=-10.0,
    #     params={"threshold": 1.0}
    # )

    # 远离目标惩罚：当远离目标时施加惩罚
    # away_from_target_penalty = RewTerm(
    #     func=mdp.flyaway_position_control,
    #     weight=-5.0,  # 增加远离目标惩罚
    #     params={"target_xy_dis_max": 10.0, 
    #             "target_z_range": (-10.0, 10.0), 
    #             "command_name": "position_command"
    #     }
    # )

    # 单独的yaw对齐奖励
    # yaw_alignment_reward = RewTerm(
    #     func=mdp.yaw_alignment_reward,
    #     weight=2.0,  
    #     params={"command_name": "position_command"}
    # )

    # 改进的到达目标奖励与yaw奖励相乘
    # reach_target_yaw_combined = RewTerm(
    #     func=mdp.reach_target_yaw_combined_reward,
    #     weight=1.0,
    #     params={
    #         "command_name": "position_command",
    #         "tolerance": 10.0,  # 切换到指数奖励的距离阈值（米）
    #         "progress_scale": 1.0,  # 进步奖励的缩放因子
    #         "exponential_scale": 3.0,  # 指数奖励的增长速度
    #         "use_yaw_error": False
    #     }
    # )

    # 纯指数接近奖励：越接近目标奖励越大，无progress/yaw
    reach_target_reward = RewTerm(
        func=mdp.reach_target_exponential_reward,
        weight=10.0,
        params={
            "command_name": "position_command",
            "tolerance": 5.0,  # 距离归一化因子（米）
            "exponential_scale": 3.0,  # 指数增长速度
        }
    )

    # 过度倾斜软惩罚：超过35°后二次递增惩罚，提供连续梯度信号
    pen_excess_tilt = RewTerm(
        func=mdp.pen_excess_tilt,
        weight=-2.0,
        params={"max_tilt_degrees": 35.0}
    )

    # 硬终止惩罚：倾角超过60°时给一次性大惩罚（配合ter_excess_tilt终止条件）
    pen_ter_excess_tilt = RewTerm(
        func=mdp.ter_excess_tilt,
        weight=-200.0,
        params={"max_tilt_degrees": 60.0}
    )



@configclass
class TerminationsCfg:

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    flyaway = DoneTerm(
        func=mdp.flyaway_position_control,
        params={"target_xy_dis_max": 10, 
                "target_z_range": (-10.0, 10.0), 
                "command_name": "position_command"
        }
    )

    # 硬终止：倾角超过60°直接结束episode（安全兜底）
    ter_excess_tilt = DoneTerm(
        func=mdp.ter_excess_tilt,
        params={"max_tilt_degrees": 60.0}
    )

    # collision = DoneTerm(
    #     func=mdp.illegal_contact,
    #     params={"sensor_cfg": SceneEntityCfg("collision_sensor"), 
    #             "threshold": 0.01
    #     }
    # )


@configclass
class RewardsCfg_PLAY:
    """Empty reward configuration for PLAY mode.
    
    Rewards are not needed during inference/testing since:
    - No training/learning occurs
    - Policy output only depends on observations
    - Saves computation by skipping reward calculations
    """
    pass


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
        control_mode = self.actions.control_action.control_mode.lower()
        self.scene.robot.spawn.rigid_props.enable_gyroscopic_forces = (
            control_mode != "ang_vel_dynamics"
        )

        self.decimation = 4 # 100hz control rate / default : 4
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

    observations: ObservationsCfg = ObservationsCfg()  # 使用无噪声的观测配置
    actions: ActionsCfg_PLAY = ActionsCfg_PLAY()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg_PLAY()
    rewards: RewardsCfg_PLAY = RewardsCfg_PLAY()  # 使用空的奖励配置
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:

        self.scene.imu = None
        control_mode = self.actions.control_action.control_mode.lower()
        self.scene.robot.spawn.rigid_props.enable_gyroscopic_forces = (
            control_mode != "ang_vel_dynamics"
        )

        self.events.push_robot = None
        self.decimation = 4 # default : 4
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
