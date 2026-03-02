"""L2F Hover 环境配置。

借鉴 "Learning to Fly in Seconds" 论文，训练无人机悬停任务。
目标：飞到 env_origin（原点），速度为0。

观测：位置 + 旋转矩阵 + 线速度(世界系) + 角速度(体系) + 32步动作历史
奖励：论文式负平方代价 + 生存激励，动作变化率惩罚替代论文的动作绝对值惩罚
输出：油门 + 3轴角速度 (CTBR)，与论文的电机RPM输出不同
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

from . import mdp
from assets.five_in_drone import FIVE_IN_DRONE  # isort:skip
from .config.c5_lidar_config import C5_LIDAR_CONFIG, C5_LIDAR_RATE_CONTROLLER_CONFIG  # isort:skip


# ======================== Scene ======================== #

@configclass
class L2FHoverSceneCfg(InteractiveSceneCfg):

    robot: ArticulationCfg = FIVE_IN_DRONE.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )

    collision_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        debug_vis=False
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            color=(0.75, 0.75, 0.75),
            intensity=3000.0
        ),
    )


# ======================== Actions ======================== #

@configclass
class ActionsCfg:
    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(
        physics_config=C5_LIDAR_CONFIG,
        rate_controller_config=C5_LIDAR_RATE_CONTROLLER_CONFIG,
        control_mode="body_rate",
        action_history_length=32,  # L2F paper: N_H = 32
    )


@configclass
class ActionsCfg_PLAY:
    control_action: mdp.ControlActionCfg = mdp.ControlActionCfg(
        physics_config=C5_LIDAR_CONFIG,
        rate_controller_config=C5_LIDAR_RATE_CONTROLLER_CONFIG,
        control_mode="body_rate",
        action_history_length=32,
    )


# ======================== Observations ======================== #

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observation: o_a = {p, R, v, ω, H}  (146 dims)"""

        # Position relative to env_origin (3)
        pos_relative = ObsTerm(
            func=mdp.root_pos_relative_w,
            noise=GaussianNoiseCfg(mean=0.0, std=0.001),
        )
        # Rotation matrix flattened (9)
        rotmat = ObsTerm(
            func=mdp.root_rotmat_w,
            noise=GaussianNoiseCfg(mean=0.0, std=0.001),
        )
        # Linear velocity in world frame (3)
        lin_vel_w = ObsTerm(
            func=mdp.root_lin_vel_w,
            noise=GaussianNoiseCfg(mean=0.0, std=0.002),
        )
        # Angular velocity in body frame (3)
        ang_vel_b = ObsTerm(
            func=mdp.root_ang_vel_b,
            noise=GaussianNoiseCfg(mean=0.0, std=0.002),
        )
        # Action history (32 * 4 = 128)
        act_history = ObsTerm(func=mdp.action_history)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic observation: {p, R, v, ω, ω_m}  (22 dims, privileged)"""

        pos_relative = ObsTerm(func=mdp.root_pos_relative_w)
        rotmat = ObsTerm(func=mdp.root_rotmat_w)
        lin_vel_w = ObsTerm(func=mdp.root_lin_vel_w)
        ang_vel_b = ObsTerm(func=mdp.root_ang_vel_b)
        motor_omega = ObsTerm(func=mdp.motor_omega_real_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ObservationsCfg_PLAY:
    """Observation configuration for PLAY mode (no noise)."""

    @configclass
    class PolicyCfg(ObsGroup):
        pos_relative = ObsTerm(func=mdp.root_pos_relative_w)
        rotmat = ObsTerm(func=mdp.root_rotmat_w)
        lin_vel_w = ObsTerm(func=mdp.root_lin_vel_w)
        ang_vel_b = ObsTerm(func=mdp.root_ang_vel_b)
        act_history = ObsTerm(func=mdp.action_history)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ======================== Events ======================== #

@configclass
class EventCfg:
    """L2F Hover event configuration.

    Initial state distribution from L2F paper Appendix Table 3:
    - Position: uniform (-0.2, 0.2) m
    - Attitude: random rotation, tilt ≤ 90°
    - Linear velocity: uniform (-1, 1) m/s
    - Angular velocity: uniform (-1, 1) rad/s
    - 10% probability: spawn at origin with zero attitude
    """

    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-1.57, 1.57),   # ≤ 90° tilt
                "pitch": (-1.57, 1.57),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (-1.0, 1.0),
                "roll": (-1.0, 1.0),
                "pitch": (-1.0, 1.0),
                "yaw": (-1.0, 1.0),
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

    # Mass and inertia domain randomization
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

    # Motor delay randomization
    randomize_motor_delay = EventTerm(
        func=mdp.randomize_motor_delay_l2f,
        mode="startup",
        params={
            "asset_cfg_name": "robot",
            "tau_up_scale_range": (0.8, 1.2),
            "tau_down_scale_range": (0.8, 1.2),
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
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (-0.2, 0.2),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )

    # Mass/inertia: fixed for evaluation
    set_drone_physics = EventTerm(
        func=mdp.randomize_drone_mass_inertia,
        mode="reset",
        params={
            "asset_cfg_name": "robot",
            "body_name": "body",
            "mass_scale_range": (1.0, 1.0),
            "physics_config": C5_LIDAR_CONFIG,
        },
    )


# ======================== Commands ======================== #

@configclass
class CommandsCfg:
    """Target: fixed at origin (env_origin)."""

    position_command = mdp.PositionControlCommandCfg(
        asset_name="robot",
        fixed_target_positions=[0.0, 0.0, 0.0, 0.0],  # x, y, z, yaw
        target_position_range=(
            (-0.0, 0.0),
            (-0.0, 0.0),
            (0.0, 0.0),
        ),
        resampling_time_range=(1000.0, 1000.0),
        debug_vis=False,
    )


# ======================== Rewards ======================== #

@configclass
class RewardsCfg:
    """L2F-style rewards: negative quadratic cost + survival bonus.

    r = -C_rp * ||p||^2 - C_rq * (1-q_w^2) - C_rv * ||v||^2
        - C_rw * ||ω||^2 - C_rda * ||Δa||^2 + C_rs

    Using target weights from L2F paper (no curriculum).
    Action rate penalty replaces L2F's action absolute value penalty.
    """

    # Position penalty: -20 * ||p||^2
    pos_penalty = RewTerm(func=mdp.l2f_pos_penalty, weight=-20.0)

    # Attitude penalty: -2.5 * (1 - q_w^2)
    att_penalty = RewTerm(func=mdp.l2f_att_penalty, weight=-2.5)

    # Linear velocity penalty: -0.5 * ||v||^2
    vel_penalty = RewTerm(func=mdp.l2f_vel_penalty, weight=-0.5)

    # Angular velocity penalty (论文中始终为0，保留但不启用)
    # ang_vel_penalty = RewTerm(func=mdp.ang_vel_b_l2, weight=0.0)

    # Action rate penalty: -0.5 * ||Δa||^2 (替代论文的 action absolute value)
    action_rate = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.5)

    # Survival bonus: +2.0 per step
    survival = RewTerm(func=mdp.l2f_survival, weight=2.0)


@configclass
class RewardsCfg_PLAY:
    """Empty rewards for play mode."""
    pass


# ======================== Terminations ======================== #

@configclass
class TerminationsCfg:
    # Timeout
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # L2F flyaway: distance from origin > 0.6m
    flyaway = DoneTerm(
        func=mdp.l2f_flyaway,
        params={"max_distance": 0.6},
    )


# ======================== Main Env Config ======================== #

@configclass
class L2FHoverEnvCfg(ManagerBasedRLEnvCfg):
    """L2F Hover environment configuration (training)."""

    scene: L2FHoverSceneCfg = L2FHoverSceneCfg(
        num_envs=4096, env_spacing=2.5
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        # Disable IMU (not used)
        self.scene.imu = None

        # Control rate: 100Hz (decimation=4 with sim dt=1/400)
        self.decimation = 4
        self.episode_length_s = 5.0  # 500 steps at 100Hz (论文中 episode 为500步)

        self.viewer.eye = (-5.0, -5.0, 5.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)

        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation


@configclass
class L2FHoverEnvCfg_PLAY(ManagerBasedRLEnvCfg):
    """L2F Hover environment configuration (play/evaluation)."""

    scene: L2FHoverSceneCfg = L2FHoverSceneCfg(
        num_envs=1, env_spacing=2.5
    )

    observations: ObservationsCfg_PLAY = ObservationsCfg_PLAY()
    actions: ActionsCfg_PLAY = ActionsCfg_PLAY()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg_PLAY = EventCfg_PLAY()
    rewards: RewardsCfg_PLAY = RewardsCfg_PLAY()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.scene.imu = None

        self.decimation = 4
        self.episode_length_s = 20.0

        self.viewer.eye = (-5.0, -5.0, 5.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)

        self.sim.dt = 1 / 400
        self.sim.render_interval = self.decimation
