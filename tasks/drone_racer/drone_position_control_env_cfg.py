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

# 导入现有的MDP组件
from . import mdp
from assets.five_in_drone import FIVE_IN_DRONE  # isort:skip

# 位置控制相关函数现在已经在mdp模块中定义了


@configclass
class DronePositionControlSceneCfg(InteractiveSceneCfg):
    """无人机位置控制环境的场景配置。"""

    # 地面
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # 机器人
    robot: ArticulationCfg = FIVE_IN_DRONE.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 传感器
    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        debug_vis=True
    )
    imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/body", debug_vis=False)

    # 灯光
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0
        ),
    )

    # 目标位置可视化标记
    target_marker = AssetBaseCfg(
        prim_path="/World/TargetMarker",
        spawn=sim_utils.SphereCfg(radius=0.2),
    )


@configclass
class ActionsCfg:
    """MDP的动作规范。"""

    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(use_motor_model=False)


@configclass
class ObservationsCfg:
    """MDP的观察规范 - 包含Policy和Critic观察。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略组的观察 - 包含必要的yaw控制信息。"""

        # 基本状态信息
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        attitude = ObsTerm(func=mdp.root_quat_w)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)
        height = ObsTerm(func=mdp.height_above_ground)

        # 位置控制特定观察 - 机体系下的目标位置
        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        # Yaw控制特定观察
        target_yaw_w = ObsTerm(
            func=mdp.target_yaw_w,
            params={"command_name": "position_command"}
        )
        current_yaw_direction = ObsTerm(func=mdp.current_yaw_direction_w)

        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic组的观察 - 包含完整的状态信息用于价值评估。"""

        # 世界坐标系位置 - 用于全局定位
        position = ObsTerm(func=mdp.root_pos_w)

        # 姿态信息 - 用于稳定性评估
        attitude = ObsTerm(func=mdp.root_quat_w)

        # 机体速度和角速度
        lin_vel = ObsTerm(func=mdp.root_lin_vel_b)
        ang_vel = ObsTerm(func=mdp.root_ang_vel_b)

        # 位置控制信息
        target_pos_b = ObsTerm(
            func=mdp.target_distance_vector_b,
            params={"command_name": "position_command"}
        )

        # 世界坐标系下的目标位置 - 用于距离计算
        target_pos_w = ObsTerm(
            func=mdp.target_pos_w,
            params={"command_name": "position_command"}
        )

        # Yaw控制信息
        target_yaw_w = ObsTerm(
            func=mdp.target_yaw_w,
            params={"command_name": "position_command"}
        )
        current_yaw_direction = ObsTerm(func=mdp.current_yaw_direction_w)

        # 当前高度信息
        height = ObsTerm(func=mdp.height_above_ground)

        # 速度大小
        velocity_magnitude = ObsTerm(func=mdp.velocity_magnitude)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # 观察组
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """事件的配置。"""

    # 重置（episode开始时）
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
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    # 训练期间的扰动 - 减少频率和强度以便学习
    push_robot = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(5.0, 10.0),  # 降低扰动频率
        params={
            "force_range": (-0.2, 0.2),  # 降低扰动强度
            "torque_range": (-0.05, 0.05),
        },
    )


@configclass
class CommandsCfg:
    """MDP的命令规范。"""

    position_command = mdp.PositionControlCommandCfg(
        asset_name="robot",
        target_position_range=(
            (-3.0, 3.0),  # x 范围
            (-3.0, 3.0),  # y 范围
            (0.5, 3.0)    # z 范围
        ),
        resampling_time_range=(5.0, 10.0),  # 每5-10秒生成新目标
        debug_vis=True,
        # 对于测试，可以使用固定目标位置：
        # fixed_target_positions=[0.0, 0.0, 1.0]  # 固定在(0,0,1)位置
    )


@configclass
class RewardsCfg:

    # Progress奖励：鼓励比上一次更接近目标
    # progress_reward = RewTerm(
    #     func=mdp.progress,
    #     weight=5.0,  # 较高的权重鼓励持续进步
    #     params={"command_name": "position_command"}
    # )

    # 主要奖励：距离目标越近奖励越高
    # distance_reward = RewTerm(
    #     func=mdp.distance_reward,
    #     weight=40.0,  # 增加权重
    #     params={"command_name": "position_command"}
    # )

    # 稳定性奖励：倾斜超过阈值时施加惩罚
    excess_tilt_penalty = RewTerm(
        func=mdp.excess_tilt_penalty,
        weight=-10.0,  # 增加稳定性权重
        params={"max_tilt_degrees": 60.0} 
    )

    # 速度惩罚：鼓励平稳飞行
    # velocity_penalty = RewTerm(
    #     func=mdp.velocity_penalty,
    #     weight=-5,  # 降低惩罚权重
    #     params={"max_vel": 0.5}
    # )

    # 碰撞惩罚
    collision_penalty = RewTerm(
        func=mdp.undesired_contacts,
        weight=-500.0,  # 保持较高的碰撞惩罚
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01}
    )

    # 时间惩罚：鼓励快速完成任务
    # time_penalty = RewTerm(
    #     func=mdp.time_penalty,
    #     weight=-0.1,  # 降低时间惩罚权重
    #     params={
    #         "command_name": "position_command",
    #         "penalty_rate": 0.01,
    #         "tolerance": 0.2
    #     }
    # )

    # 角速度积分惩罚：惩罚累积旋转，鼓励最小化不必要的旋转
    angular_velocity_integral_penalty = RewTerm(
        func=mdp.angular_velocity_integral_penalty,
        weight=-5.0,  # 惩罚权重，可根据需要调整
        params={}
    )

    # angular_acceleration_penalty = RewTerm(
    #     func=mdp.angular_acceleration_penalty,
    #     weight=-1,  # 惩罚权重，可根据需要调整
    #     params={}
    # )

    # 远离目标惩罚：当远离目标时施加惩罚
    away_from_target_penalty = RewTerm(
        func=mdp.flyaway_position_control,
        weight=-500.0,  # 增加远离目标惩罚
        params={"distance": 10.0, "height_range": (-1.0, 10.0)}
    )

    # 单独的yaw对齐奖励 - 鼓励无人机对齐到目标yaw方向
    # yaw_alignment_reward = RewTerm(
    #     func=mdp.yaw_alignment_reward,
    #     weight=20.0,  # 适中的权重，鼓励yaw对齐但不过度影响其他任务
    #     params={
    #         "command_name": "position_command"
    #     }
    # )

    # 改进的到达目标奖励与yaw奖励相乘
    reach_target_yaw_combined = RewTerm(
        func=mdp.reach_target_yaw_combined_reward,
        weight=100.0, 
        params={
            "command_name": "position_command",
            "tolerance": 1.5,  # 切换到指数奖励的距离阈值（米）
            "progress_scale": 1.0,  # 进步奖励的缩放因子
            "exponential_scale": 3.0  # 指数奖励的增长速度
        }
    )

    

@configclass
class TerminationsCfg:

    # 超时终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # 飞离区域终止
    flyaway = DoneTerm(
        func=mdp.flyaway_position_control,
        params={"distance": 10.0, "height_range": (-1.0, 10.0)}
    )

    # 碰撞终止
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("collision_sensor"), "threshold": 0.01}
    )

    
    # 姿态超限终止
    # orientation_exceeded = DoneTerm(
    #     func=mdp.orientation_limit_exceeded,
    #     params={"max_tilt_angle": 1.047}  # 60度
    # )


@configclass
class DronePositionControlEnvCfg(ManagerBasedRLEnvCfg):

    # 场景设置
    scene: DronePositionControlSceneCfg = DronePositionControlSceneCfg(num_envs=4096, env_spacing=0.0)

    # MDP设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # 后初始化设置
    def __post_init__(self) -> None:

        # 默认禁用IMU以简化观察空间
        self.scene.imu = None

        # 通用设置
        self.decimation = 4
        self.episode_length_s = 30.0  # 位置控制需要更长的episode

        # 查看器设置
        self.viewer.eye = (-15.0, -15.0, 15.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)

        # 仿真设置
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
        


@configclass
class DronePositionControlEnvCfg_PLAY(ManagerBasedRLEnvCfg):

    # 场景设置
    scene: DronePositionControlSceneCfg = DronePositionControlSceneCfg(num_envs=1, env_spacing=0.0)

    # MDP设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # 后初始化设置
    def __post_init__(self) -> None:

        # 播放模式下禁用IMU
        self.scene.imu = None

        # 播放模式下禁用扰动以便观察
        self.events.push_robot = None

        # 通用设置
        self.decimation = 4
        self.episode_length_s = 60.0  # 播放模式下更长的episode

        # 查看器设置
        self.viewer.eye = (-15.0, -15.0, 15.0)
        self.viewer.lookat = (0.0, 0.0, 1.0)

        # 仿真设置
        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation

        # 播放模式下也使用随机命令生成，以便测试不同目标位置
        # 不设置fixed_target_positions，让系统随机生成
        # 可以通过修改target_position_range来调整测试范围
        self.commands.position_command.target_position_range = (
            (-3.0, 3.0),  # x 范围 -3到3米
            (-3.0, 3.0),  # y 范围 -3到3米
            (0.5, 3.0)    # z 范围 0.5到3米
        )

        # 设置较短的重新采样时间以便更频繁地更新目标
        self.commands.position_command.resampling_time_range = (3.0, 8.0)  # 每3-8秒更新目标