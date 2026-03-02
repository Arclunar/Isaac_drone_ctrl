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
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from dynamics import Allocation, AngularVelocityDynamics, BodyRateController, Motor
from utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ControlAction(ActionTerm):
    r"""Body torque control action term.

    This action term applies a wrench to the drone body frame based on action commands

    """

    cfg: ControlActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: ControlActionCfg, env: ManagerBasedRLEnv) -> None:
        # 初始化父类
        super().__init__(cfg, env)

        # Load physics config if not provided
        if self.cfg.physics_config is None:
            from ..config.x500_config import X500_CONFIG
            physics_config = X500_CONFIG
        else:
            physics_config = self.cfg.physics_config
        
        # Load rate controller config if not provided
        if self.cfg.rate_controller_config is None:
            from ..config.x500_config import X500_RATE_CONTROLLER_CONFIG
            rate_controller_config = X500_RATE_CONTROLLER_CONFIG
        else:
            rate_controller_config = self.cfg.rate_controller_config
        
        # Initialize all parameters from physics config
        self.cfg.arm_length = physics_config.arm_length
        self.cfg.thrust_coeff = physics_config.thrust_coeff
        self.cfg.moment_constant = physics_config.moment_constant
        self.cfg.motor_omega_max = physics_config.motor_omega_max
        self.cfg.motor_taus_up = (physics_config.motor_tau_up,) * 4
        self.cfg.motor_taus_down = (physics_config.motor_tau_down,) * 4
        self.cfg.motor_omega_init = (physics_config.motor_omega_max * 0.5,) * 4
        # Use motor_omega_max to derive max and min rates (large enough to not limit in practice)
        self.cfg.motor_omega_max_rate = (physics_config.motor_omega_max * 50.0,) * 4
        self.cfg.motor_omega_min_rate = (-physics_config.motor_omega_max * 50.0,) * 4
        self.cfg.body_inertia = (physics_config.ixx, physics_config.iyy, physics_config.izz)
        
        # Initialize rate controller parameters from rate controller config
        self.cfg.rate_p_gains = rate_controller_config.rate_p_gains
        self.cfg.rate_i_gains = rate_controller_config.rate_i_gains
        self.cfg.rate_d_gains = rate_controller_config.rate_d_gains
        self.cfg.rate_i_limits = rate_controller_config.rate_i_limits
        self.cfg.rate_ff_gains = rate_controller_config.rate_ff_gains
        self.cfg.max_rate_error_for_i_reduction = rate_controller_config.max_rate_error_for_i_reduction
        self.cfg.angular_accel_filter_enabled = rate_controller_config.angular_accel_filter_enabled
        self.cfg.angular_accel_cutoff_freq_hz = rate_controller_config.angular_accel_cutoff_freq_hz
        self.cfg.max_body_rate = rate_controller_config.max_body_rate
        self.cfg.throttle_limits = rate_controller_config.throttle_limits
        self.cfg.use_motor_model = rate_controller_config.use_motor_model

        # 保存配置
        self.cfg = cfg

        # 获取机器人实体和机体ID
        self._robot: Articulation = env.scene[self.cfg.asset_name]
        self._body_id = self._robot.find_bodies("body")[0]



        # 初始化各种张量变量
        self._elapsed_time = torch.zeros(self.num_envs, 1, device=self.device)  # 经过的时间
        self._raw_actions = torch.zeros(self.num_envs, 4, device=self.device)  # 原始动作 (未clamp)
        self._clamped_actions = torch.zeros(self.num_envs, 4, device=self.device)  # Clamped actions
        self._processed_actions = torch.zeros(self.num_envs, 4, device=self.device)  # 处理后的动作
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)  # 推力
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)  # 力矩
        self._body_inertia_nominal = torch.tensor(
            self.cfg.body_inertia, dtype=self._raw_actions.dtype, device=self.device
        ).view(1, 3)
        self._body_inertia_current = self._body_inertia_nominal.expand(self.num_envs, -1).clone()

        # 初始化分配器和电机模型
        self._allocation = Allocation(
            num_envs=self.num_envs,
            arm_length=self.cfg.arm_length,
            thrust_coeff=self.cfg.thrust_coeff,
            moment_constant=self.cfg.moment_constant,
            device=self.device,
            dtype=self._raw_actions.dtype,
        )
        self._motor = Motor(
            num_envs=self.num_envs,
            taus_up=self.cfg.motor_taus_up,
            taus_down=self.cfg.motor_taus_down,
            init=self.cfg.motor_omega_init,
            max_rate=self.cfg.motor_omega_max_rate,
            min_rate=self.cfg.motor_omega_min_rate,
            dt=env.physics_dt,
            use=self.cfg.use_motor_model,
            device=self.device,
            dtype=self._raw_actions.dtype,
        )
        # 设置控制模式
        self._control_mode = self.cfg.control_mode.lower()
        max_motor_thrust = self.cfg.thrust_coeff * (self.cfg.motor_omega_max**2)
        self._max_motor_thrust = torch.tensor(max_motor_thrust, dtype=self._raw_actions.dtype, device=self.device)
        self._max_motor_thrust_value = float(max_motor_thrust)
        self._total_thrust_max = self._max_motor_thrust * 4.0
        self._max_body_rate = torch.tensor(
            self.cfg.max_body_rate, dtype=self._raw_actions.dtype, device=self.device
        ).view(1, 3)
        # 初始化机体角速度控制器
        self._body_rate_controller: BodyRateController | None = None
        self._ang_vel_dynamics: AngularVelocityDynamics | None = None
        if self._control_mode == "body_rate":
            self._body_rate_controller = BodyRateController(
                num_envs=self.num_envs,
                rate_p_gains=self.cfg.rate_p_gains,
                rate_i_gains=self.cfg.rate_i_gains,
                rate_d_gains=self.cfg.rate_d_gains,
                rate_i_limits=self.cfg.rate_i_limits,
                rate_ff_gains=self.cfg.rate_ff_gains,
                inertia=self.cfg.body_inertia,
                max_body_rates=self.cfg.max_body_rate,
                max_rate_error_for_i_reduction=self.cfg.max_rate_error_for_i_reduction,
                angular_accel_filter_enabled=self.cfg.angular_accel_filter_enabled,
                angular_accel_cutoff_freq_hz=self.cfg.angular_accel_cutoff_freq_hz,
                dt=env.physics_dt,
                device=self.device,
                dtype=self._raw_actions.dtype,
            )
        elif self._control_mode == "ang_vel_dynamics":
            self._ang_vel_dynamics = AngularVelocityDynamics(
                num_envs=self.num_envs,
                omega_n=self.cfg.omega_n,
                zeta=self.cfg.zeta,
                inertia=self.cfg.body_inertia,
                dt=env.physics_dt,
                device=self.device,
                dtype=self._raw_actions.dtype,
            )
            if self.cfg.ang_vel_domain_randomization:
                self.apply_domain_randomization(env_ids=self._robot._ALL_INDICES)
        elif self._control_mode != "motor":
            raise ValueError(f"Unsupported control_mode '{self.cfg.control_mode}'.")
        # 设置油门限制
        self._throttle_min = float(self.cfg.throttle_limits[0])
        self._throttle_max = float(self.cfg.throttle_limits[1])
        
        # Store intermediate values for debugging/monitoring
        self._throttle_frac = torch.zeros(self.num_envs, 1, dtype=self._raw_actions.dtype, device=self.device)
        self._total_thrust = torch.zeros(self.num_envs, 1, dtype=self._raw_actions.dtype, device=self.device)
        self._desired_rates = torch.zeros(self.num_envs, 3, dtype=self._raw_actions.dtype, device=self.device)
        
        # Store wrench and motor speed information (expected vs actual)
        self._wrench_cmd = torch.zeros(self.num_envs, 4, dtype=self._raw_actions.dtype, device=self.device)  # [thrust, roll_torque, pitch_torque, yaw_torque]
        self._omega_ref = torch.zeros(self.num_envs, 4, dtype=self._raw_actions.dtype, device=self.device)  # Expected motor speeds
        self._omega_real = torch.zeros(self.num_envs, 4, dtype=self._raw_actions.dtype, device=self.device)  # Actual motor speeds after motor model
        
        # Store previous actions for action rate penalty
        self._previous_actions = torch.zeros_like(self._raw_actions)
        self._has_previous_action = False

        # Action history buffer for L2F-style observation
        self._action_history_length = getattr(self.cfg, 'action_history_length', 0)
        if self._action_history_length > 0:
            # Ring buffer: (num_envs, N_H, action_dim)
            self._action_history_buf = torch.zeros(
                self.num_envs, self._action_history_length, 4,
                dtype=self._raw_actions.dtype, device=self.device
            )
            self._action_history_idx = 0  # Current write index in ring buffer
        else:
            self._action_history_buf = None
            self._action_history_idx = 0

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        # TODO: make more explicit (thrust = 6, rates = 6, attitude = 6) all happen to be 6, but they represent different things
        return self._raw_actions.shape[1]

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions
    
    @property
    def clamped_actions(self) -> torch.Tensor:
        """Actions after clamping to [-1, 1]."""
        return self._clamped_actions
    
    @property
    def throttle_frac(self) -> torch.Tensor:
        """Throttle fraction [0, 1] after processing."""
        return self._throttle_frac
    
    @property
    def total_thrust(self) -> torch.Tensor:
        """Total thrust command in Newtons."""
        return self._total_thrust
    
    @property
    def desired_rates(self) -> torch.Tensor:
        """Desired body rates in rad/s (only for body_rate mode)."""
        return self._desired_rates
    
    @property
    def rate_error(self) -> torch.Tensor:
        """Body rate error in rad/s (current - desired, only for body_rate mode)."""
        if self._body_rate_controller is not None and hasattr(self._body_rate_controller, '_last_rate_error'):
            return self._body_rate_controller._last_rate_error
        return torch.zeros(self.num_envs, 3, dtype=self._raw_actions.dtype, device=self.device)
    
    @property
    def wrench_applied(self) -> torch.Tensor:
        """Applied wrench vector in body frame [thrust, Tx, Ty, Tz].
        
        Returns:
            Tensor of shape (num_envs, 4) containing [thrust(N), roll_torque, pitch_torque, yaw_torque] (N·m)
        """
        # Combine thrust (Z-component of force) and torques
        thrust = self._thrust[:, 0, 2:3]  # Shape: (num_envs, 1)
        torques = self._moment[:, 0, :]   # Shape: (num_envs, 3)
        return torch.cat([thrust, torques], dim=1)  # Shape: (num_envs, 4)
    
    @property
    def wrench_cmd(self) -> torch.Tensor:
        """Commanded wrench before motor model [thrust, Tx, Ty, Tz].
        
        Returns:
            Tensor of shape (num_envs, 4) containing [thrust(N), roll_torque, pitch_torque, yaw_torque] (N·m)
        """
        return self._wrench_cmd
    
    @property
    def motor_omega_ref(self) -> torch.Tensor:
        """Expected motor speeds before motor model in rad/s.
        
        Returns:
            Tensor of shape (num_envs, 4) containing expected motor speeds [motor1, motor2, motor3, motor4]
        """
        return self._omega_ref
    
    @property
    def motor_omega_real(self) -> torch.Tensor:
        """Actual motor speeds after motor model in rad/s.
        
        Returns:
            Tensor of shape (num_envs, 4) containing actual motor speeds [motor1, motor2, motor3, motor4]
        """
        return self._omega_real
    
    @property
    def previous_actions(self) -> torch.Tensor:
        """Previous actions (for action rate penalty)."""
        return self._previous_actions
    
    @property
    def has_previous_action(self) -> bool:
        """Whether previous action is available."""
        return self._has_previous_action

    @property
    def action_history(self) -> torch.Tensor | None:
        """Flattened action history (num_envs, N_H * action_dim).
        
        Returns the history in chronological order (oldest first).
        Returns None if action_history_length == 0.
        """
        if self._action_history_buf is None:
            return None
        # Roll so oldest entry is first: indices [idx, idx+1, ..., N_H-1, 0, ..., idx-1]
        ordered = torch.roll(self._action_history_buf, -self._action_history_idx, dims=1)
        return ordered.reshape(self.num_envs, -1)

    @property
    def has_debug_vis_implementation(self) -> bool:
        return False

    def apply_domain_randomization(self, env_ids=None) -> None:
        if self._ang_vel_dynamics is None:
            return
        if env_ids is None:
            env_ids = self._robot._ALL_INDICES
        self._ang_vel_dynamics.apply_domain_randomization(
            omega_n_offsets=getattr(self.cfg, "omega_n_offsets", None),
            zeta_offsets=getattr(self.cfg, "zeta_offsets", None),
            env_ids=env_ids,
        )

    def _refresh_body_inertia(self, env_ids: torch.Tensor | None = None) -> None:
        inertias = self._robot.root_physx_view.get_inertias()
        body_inertia = inertias[:, self._body_id, [0, 4, 8]]
        body_inertia = body_inertia.to(device=self.device, dtype=self._raw_actions.dtype)

        if env_ids is None:
            self._body_inertia_current[:] = body_inertia
            return

        env_ids_tensor = torch.as_tensor(env_ids, device=self._body_inertia_current.device)
        self._body_inertia_current[env_ids_tensor] = body_inertia[env_ids_tensor]

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):

        # 应用 tanh 激活函数将 MLP 输出自然地映射到 [-1, 1]
        # 这比硬截断 (clamp) 更平滑，梯度更友好
        self._raw_actions[:] = actions  # 保存原始 MLP 输出
        clamped = torch.tanh(actions)  # 使用 tanh 代替 clamp
        
        # 保存上一次的 clamped action（在更新之前）
        # 用于 action_rate_l2 惩罚，计算实际控制指令的变化率
        if self._has_previous_action:
            self._previous_actions[:] = self._clamped_actions.clone()
        else:
            # 第一次调用时，previous_actions 初始化为当前 clamped actions
            self._previous_actions[:] = clamped
            self._has_previous_action = True
        
        self._clamped_actions[:] = clamped

        # Update action history buffer
        if self._action_history_buf is not None:
            self._action_history_buf[:, self._action_history_idx, :] = clamped
            self._action_history_idx = (self._action_history_idx + 1) % self._action_history_length

        # 根据控制模式处理动作
        if self._control_mode == "motor":
            # 直接映射到电机转速
            mapped = (clamped + 1.0) / 2.0
            omega_ref = self.cfg.motor_omega_max * mapped
            # Store wrench_cmd as zeros for motor mode (no wrench command in this mode)
            self._wrench_cmd[:] = 0.0
            # Store expected motor speeds (before motor model)
            self._omega_ref[:] = omega_ref
            omega_real = self._motor.compute(omega_ref)
            # Store actual motor speeds (after motor model)
            self._omega_real[:] = omega_real
            self._processed_actions = self._allocation.compute(omega_real)
        elif self._control_mode == "body_rate":
            throttle_cmd = clamped[:, 0]
            throttle_frac = (throttle_cmd + 1.0) * 0.5
            throttle_frac = throttle_frac.clamp(0.0, 1.0)
            throttle_frac_scaled = self._throttle_min + throttle_frac * (self._throttle_max - self._throttle_min)
            self._throttle_frac[:] = throttle_frac_scaled.unsqueeze(-1) if throttle_frac_scaled.dim() == 1 else throttle_frac_scaled

            total_thrust = throttle_frac_scaled * self._total_thrust_max
            self._total_thrust[:] = total_thrust.unsqueeze(-1) if total_thrust.dim() == 1 else total_thrust

            desired_rates = clamped[:, 1:] * self._max_body_rate
            self._desired_rates[:] = desired_rates

            current_rates = self._robot.data.root_ang_vel_b
            if self._body_rate_controller is None:
                raise RuntimeError("Body-rate controller not initialised.")
            torque_cmd = self._body_rate_controller.compute(current_rates, desired_rates)
            wrench_cmd = torch.cat([total_thrust.unsqueeze(1), torque_cmd], dim=1)

            # Store wrench command (before motor model)
            self._wrench_cmd[:] = wrench_cmd
            omega_ref = self._allocation.omega_from_wrench(
                wrench_cmd, clamp=(0.0, self._max_motor_thrust_value)
            )
            # Store expected motor speeds (before motor model)
            self._omega_ref[:] = omega_ref
            omega_real = self._motor.compute(omega_ref)
            # Store actual motor speeds (after motor model)
            self._omega_real[:] = omega_real
            self._processed_actions = self._allocation.compute(omega_real)

            log(self._env, ["throttle_cmd"], total_thrust.unsqueeze(1))
            log(self._env, ["rate_cmd_x", "rate_cmd_y", "rate_cmd_z"], desired_rates)
            log(self._env, ["torque_cmd_x", "torque_cmd_y", "torque_cmd_z"], torque_cmd)
        elif self._control_mode == "ang_vel_dynamics":
            throttle_cmd = clamped[:, 0]
            throttle_frac = (throttle_cmd + 1.0) * 0.5
            throttle_frac = throttle_frac.clamp(0.0, 1.0)
            throttle_frac_scaled = self._throttle_min + throttle_frac * (self._throttle_max - self._throttle_min)
            self._throttle_frac[:] = throttle_frac_scaled.unsqueeze(-1) if throttle_frac_scaled.dim() == 1 else throttle_frac_scaled

            total_thrust = throttle_frac_scaled * self._total_thrust_max
            self._total_thrust[:] = total_thrust.unsqueeze(-1) if total_thrust.dim() == 1 else total_thrust

            desired_rates = clamped[:, 1:] * self._max_body_rate
            self._desired_rates[:] = desired_rates

            if self._ang_vel_dynamics is None:
                raise RuntimeError("Angular velocity dynamics not initialised.")
            torque_out = self._ang_vel_dynamics.compute(
                desired_rates, inertia=self._body_inertia_current
            )
            wrench_cmd = torch.cat([total_thrust.unsqueeze(1), torque_out], dim=1)

            # Store wrench command (before motor model)
            self._wrench_cmd[:] = wrench_cmd
            self._omega_ref.zero_()
            self._omega_real.zero_()
            self._processed_actions[:, 0] = total_thrust
            self._processed_actions[:, 1:] = torque_out

            log(self._env, ["throttle_cmd"], total_thrust.unsqueeze(1))
            log(self._env, ["rate_cmd_x", "rate_cmd_y", "rate_cmd_z"], desired_rates)
            log(self._env, ["torque_cmd_x", "torque_cmd_y", "torque_cmd_z"], torque_out)
        else:
            raise RuntimeError(f"Unsupported control_mode '{self.cfg.control_mode}'.")

        # 记录调试信息
        log(self._env, ["a1", "a2", "a3", "a4"], self._raw_actions)
        log(self._env, ["w1", "w2", "w3", "w4"], self._omega_real)

    def apply_actions(self):
        # 应用处理后的动作到机器人
        if self._control_mode == "ang_vel_dynamics":
            self._thrust[:, 0, 2] = self._processed_actions[:, 0]
            self._moment.zero_()
            self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)

            if self._ang_vel_dynamics is None:
                raise RuntimeError("Angular velocity dynamics not initialised.")
            ang_vel_b = self._ang_vel_dynamics.angular_velocity
            root_quat_w = self._robot.data.root_quat_w
            ang_vel_w = math_utils.quat_apply(root_quat_w, ang_vel_b)
            root_lin_vel_w = self._robot.data.root_lin_vel_w
            root_vel_w = torch.cat([root_lin_vel_w, ang_vel_w], dim=1)
            self._robot.write_root_velocity_to_sim(root_vel_w)
        else:
            self._thrust[:, 0, 2] = self._processed_actions[:, 0]
            self._moment[:, 0, :] = self._processed_actions[:, 1:]
            self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)

        self._elapsed_time += self._env.physics_dt
        log(self._env, ["time"], self._elapsed_time)

    def reset(self, env_ids):
        # 重置指定环境ID的状态
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._elapsed_time[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        
        # Reset previous action flag for all envs if resetting all
        if len(env_ids) == self.num_envs:
            self._has_previous_action = False

        # Reset action history buffer
        if self._action_history_buf is not None:
            self._action_history_buf[env_ids] = 0.0

        self._motor.reset(env_ids)
        self._robot.reset(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        # default_root_state = self._robot.data.default_root_state[env_ids]
        # default_root_state[:, :3] += self._env.scene.env_origins[env_ids]
        # self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        # self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        if self._ang_vel_dynamics is not None:
            self._ang_vel_dynamics.reset(env_ids)
            self._refresh_body_inertia(env_ids)


@configclass
class ControlActionCfg(ActionTermCfg):
    """
    See :class:`ControlAction` for more details.
    """

    class_type: type[ActionTerm] = ControlAction
    """ Class of the action term."""

    asset_name: str = "robot"
    """Name of the asset in the environment for which the commands are generated."""
    physics_config = None
    """Physics configuration object. If None, uses X500_CONFIG from config/x500_config.py.
    All physical parameters (arm_length, thrust_coeff, moment_constant, omega_max, motor time constants, 
    body_inertia) are automatically loaded from this config."""
    rate_controller_config = None
    """Rate controller configuration object. If None, uses X500_RATE_CONTROLLER_CONFIG from config/x500_config.py.
    All PID gains, integral limits, and angular acceleration filter parameters are automatically loaded from this config."""
    use_motor_model: bool = False
    """Flag to determine if motor delay is bypassed (ignored in ang_vel_dynamics). Auto-loaded from rate_controller_config."""
    control_mode: str = "body_rate"
    """Control strategy: 'motor' for direct rotor commands, 'body_rate' for throttle + rate commands,
    'ang_vel_dynamics' for second-order angular velocity dynamics."""
    
    # PID rate controller gains (automatically set from rate_controller_config)
    rate_p_gains: tuple[float, float, float] = (0.5, 0.5, 0.05)
    """Proportional gains for body-rate controller [roll, pitch, yaw]. Auto-loaded from rate_controller_config."""
    rate_i_gains: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Integral gains for body-rate controller [roll, pitch, yaw]. Auto-loaded from rate_controller_config."""
    rate_d_gains: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Derivative gains for body-rate controller [roll, pitch, yaw]. Auto-loaded from rate_controller_config."""
    rate_i_limits: tuple[float, float, float] = (0.3, 0.3, 0.4)
    """Maximum absolute integral values [roll, pitch, yaw]. Auto-loaded from rate_controller_config."""
    rate_ff_gains: tuple[float, float, float] | None = None
    """Feedforward gains for body-rate controller [roll, pitch, yaw]. Auto-loaded from rate_controller_config."""
    max_rate_error_for_i_reduction: float = 400.0
    """Rate error threshold (degrees) for I-term reduction. Auto-loaded from rate_controller_config."""
    angular_accel_filter_enabled: bool = True
    """Enable angular acceleration filtering for D-term. Auto-loaded from rate_controller_config."""
    angular_accel_cutoff_freq_hz: float = 50.0
    """Low-pass filter cutoff frequency for angular acceleration [Hz]. Auto-loaded from rate_controller_config."""
    max_body_rate: tuple[float, float, float] = (3.0, 3.0, 1.0)
    """Maximum absolute commanded body rates in rad/s. Auto-loaded from rate_controller_config."""
    throttle_limits: tuple[float, float] = (0.0, 1.0)
    """Throttle fraction limits applied after action mapping. Auto-loaded from rate_controller_config."""

    omega_n: tuple[float, float, float] = (100.0, 100.0, 10.0)
    """Natural frequencies [rad/s] for angular velocity dynamics (ang_vel_dynamics mode)."""
    zeta: tuple[float, float, float] = (0.7, 0.7, 2.0)
    """Damping ratios for angular velocity dynamics (ang_vel_dynamics mode)."""
    omega_n_offsets: tuple = ((-10.0, 10.0), (-10.0, 10.0), (-1.0, 1.0))
    """Domain randomization offsets for omega_n in ang_vel_dynamics mode."""
    zeta_offsets: tuple[float, float] = (0.0, 0.0)
    """Domain randomization offsets for zeta in ang_vel_dynamics mode."""
    ang_vel_domain_randomization: bool = False
    """Enable domain randomization for ang_vel_dynamics parameters."""
    
    action_history_length: int = 0
    """Number of past actions to store for observation (L2F paper uses 32). 0 = disabled."""

    # The following parameters are automatically set from physics_config during initialization
    # They are defined here for type hinting and documentation purposes only
    arm_length: float = None  # type: ignore
    """Length of the arms of the drone in meters. Automatically set from physics_config."""
    thrust_coeff: float = None  # type: ignore
    """Thrust coefficient. Automatically set from physics_config.
    Converts motor angular velocity squared to thrust force: thrust = thrust_coeff * omega^2"""
    moment_constant: float = None  # type: ignore
    """Moment constant for yaw torque calculation. Automatically set from physics_config.
    Converts thrust force to yaw torque: yaw_torque = moment_constant * thrust"""
    motor_omega_max: float = None  # type: ignore
    """Maximum motor rotor angular velocity in rad/s. Automatically set from physics_config."""
    motor_taus_up: list[float] = None  # type: ignore
    """Motor time constants for acceleration. Automatically set from physics_config."""
    motor_taus_down: list[float] = None  # type: ignore
    """Motor time constants for deceleration. Automatically set from physics_config."""
    motor_omega_init: list[float] = None  # type: ignore
    """Initial motor angular velocities. Automatically set from physics_config."""
    motor_omega_max_rate: list[float] = None  # type: ignore
    """Maximum rate of change of motor angular velocities. Automatically set from physics_config."""
    motor_omega_min_rate: list[float] = None  # type: ignore
    """Minimum rate of change of motor angular velocities. Automatically set from physics_config."""
