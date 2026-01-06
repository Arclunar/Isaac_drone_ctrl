# Copyright (c) 2025
# SPDX-License-Identifier: BSD-3-Clause

"""
PX4-style control action for drone control.

Integrates PX4 rate controller, control allocation, motor model, and force/torque computation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from dynamics.px4_ctrl import PX4ControlPipeline
from dynamics.px4_ctrl.config import get_robot_config
from utils.logger import log

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class PX4ControlAction(ActionTerm):
    """
    PX4-style control action term for drones.
    
    This action term uses the complete PX4 control pipeline:
    1. Rate Controller: PID angular rate control
    2. Control Allocation: Rotor geometry-based allocation
    3. Motor Model: First-order motor dynamics
    4. Force/Torque Computation: From motor thrusts
    
    Action input: [throttle, roll_rate, pitch_rate, yaw_rate]
    - throttle: normalized thrust command [-1, 1]
    - roll_rate, pitch_rate, yaw_rate: normalized body rate commands [-1, 1]
    """

    cfg: PX4ControlActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: PX4ControlActionCfg, env: ManagerBasedRLEnv) -> None:
        # Initialize parent class
        super().__init__(cfg, env)

        # Save configuration
        self.cfg = cfg

        # Get robot entity and body ID
        self._robot: Articulation = env.scene[self.cfg.asset_name]
        self._body_id = self._robot.find_bodies("body")[0]

        # Initialize action tensors
        self._raw_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._clamped_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # Elapsed time
        self._elapsed_time = torch.zeros(self.num_envs, 1, device=self.device)

        # Create PX4 control pipeline from configuration
        self._control_pipeline = PX4ControlPipeline.from_config(
            num_envs=self.num_envs,
            dt=env.physics_dt,
            robot_config_name=self.cfg.robot_config_name,
            device=self.device,
            dtype=self._raw_actions.dtype,
        )

        # Get robot config for parameters
        self._robot_cfg = get_robot_config(self.cfg.robot_config_name)

        # Set action limits
        self._max_body_rate = torch.tensor(
            self.cfg.max_body_rate,
            dtype=self._raw_actions.dtype,
            device=self.device
        ).view(1, 3)
        
        self._throttle_min = float(self.cfg.throttle_limits[0])
        self._throttle_max = float(self.cfg.throttle_limits[1])
        
        # Total max thrust
        self._total_thrust_max = torch.tensor(
            self._robot_cfg.get_total_max_thrust(),
            dtype=self._raw_actions.dtype,
            device=self.device
        )

        # Store intermediate values for debugging/monitoring
        self._throttle_frac = torch.zeros(self.num_envs, 1, dtype=self._raw_actions.dtype, device=self.device)
        self._total_thrust_cmd = torch.zeros(self.num_envs, 1, dtype=self._raw_actions.dtype, device=self.device)
        self._desired_rates = torch.zeros(self.num_envs, 3, dtype=self._raw_actions.dtype, device=self.device)
        
        # Store previous actions for action rate penalty
        self._previous_actions = torch.zeros_like(self._raw_actions)
        self._has_previous_action = False

    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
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
        return self._total_thrust_cmd
    
    @property
    def desired_rates(self) -> torch.Tensor:
        """Desired body rates in rad/s."""
        return self._desired_rates
    
    @property
    def rate_error(self) -> torch.Tensor:
        """Body rate error in rad/s (desired - current)."""
        debug_info = self._control_pipeline.get_debug_info()
        return debug_info['rate_error']
    
    @property
    def motor_thrusts(self) -> torch.Tensor:
        """Current motor thrusts in Newtons after motor dynamics."""
        debug_info = self._control_pipeline.get_debug_info()
        return debug_info['actual_motor_thrust']
    
    @property
    def motor_commands(self) -> torch.Tensor:
        """Motor thrust commands (normalized) from allocator."""
        debug_info = self._control_pipeline.get_debug_info()
        return debug_info['motor_commands_normalized']
    
    @property
    def controller_integral(self) -> torch.Tensor:
        """Integral term from rate controller."""
        debug_info = self._control_pipeline.get_debug_info()
        return debug_info['controller_integral']
    
    @property
    def previous_actions(self) -> torch.Tensor:
        """Previous actions (for action rate penalty)."""
        return self._previous_actions
    
    @property
    def has_previous_action(self) -> bool:
        """Whether previous action is available."""
        return self._has_previous_action

    @property
    def has_debug_vis_implementation(self) -> bool:
        return False

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        """
        Process actions through the PX4 control pipeline.
        
        Args:
            actions: (num_envs, 4) tensor with [throttle, roll_rate, pitch_rate, yaw_rate]
                     All values are normalized in [-1, 1]
        """
        # Save previous action
        if self._has_previous_action:
            self._previous_actions[:] = self._raw_actions.clone()
        else:
            self._previous_actions[:] = actions
            self._has_previous_action = True

        # Save raw actions and clamp to [-1, 1]
        self._raw_actions[:] = actions
        clamped = self._raw_actions.clamp_(-1.0, 1.0)
        self._clamped_actions[:] = clamped

        # Extract throttle and rate commands
        throttle_cmd = clamped[:, 0]  # [-1, 1]
        rate_cmd = clamped[:, 1:]     # (num_envs, 3), [-1, 1]

        # Process throttle: map from [-1, 1] to [throttle_min, throttle_max]
        throttle_frac = (throttle_cmd + 1.0) * 0.5  # [0, 1]
        throttle_frac = throttle_frac.clamp(0.0, 1.0)
        throttle_frac_scaled = self._throttle_min + throttle_frac * (self._throttle_max - self._throttle_min)
        self._throttle_frac[:] = throttle_frac_scaled.unsqueeze(-1)
        
        # Compute total thrust command
        total_thrust = throttle_frac_scaled * self._total_thrust_max
        self._total_thrust_cmd[:] = total_thrust.unsqueeze(-1)

        # Process rate commands: map from [-1, 1] to actual rate limits
        desired_rates = rate_cmd * self._max_body_rate  # (num_envs, 3)
        self._desired_rates[:] = desired_rates
        
        # Get current state
        current_rates = self._robot.data.root_ang_vel_b  # (num_envs, 3)
        
        # Estimate angular acceleration (simple finite difference)
        # In a real implementation, you might use IMU data or a better estimator
        angular_accel = torch.zeros_like(current_rates)
        
        # Run PX4 control pipeline
        forces, torques = self._control_pipeline.compute(
            desired_rates=desired_rates,
            current_rates=current_rates,
            angular_accel=angular_accel,
            desired_thrust=total_thrust,
        )
        
        # Store processed actions (thrust + torques)
        self._processed_actions[:, 0] = forces[:, 2]  # Z-axis thrust (upward)
        self._processed_actions[:, 1:] = torques       # [roll, pitch, yaw] torques

        # Logging
        log(self._env, ["throttle_cmd"], total_thrust.unsqueeze(1))
        log(self._env, ["rate_cmd_x", "rate_cmd_y", "rate_cmd_z"], desired_rates)
        log(self._env, ["torque_cmd_x", "torque_cmd_y", "torque_cmd_z"], torques)
        log(self._env, ["a1", "a2", "a3", "a4"], self._raw_actions)
        
        # Log motor thrusts
        motor_thrusts = self.motor_thrusts
        log(self._env, ["motor_thrust_1", "motor_thrust_2", "motor_thrust_3", "motor_thrust_4"], motor_thrusts)

    def apply_actions(self):
        """Apply computed forces and torques to the robot."""
        # Apply thrust (Z-axis)
        self._thrust[:, 0, 2] = self._processed_actions[:, 0]
        
        # Apply torques (roll, pitch, yaw)
        self._moment[:, 0, :] = self._processed_actions[:, 1:]
        
        # Set external forces and torques
        self._robot.set_external_force_and_torque(
            self._thrust,
            self._moment,
            body_ids=self._body_id
        )

        # Update elapsed time
        self._elapsed_time += self._env.physics_dt
        log(self._env, ["time"], self._elapsed_time)

    def reset(self, env_ids):
        """Reset the action term for specified environments."""
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # Reset action tensors
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._elapsed_time[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        
        # Reset previous action flag if resetting all
        if len(env_ids) == self.num_envs:
            self._has_previous_action = False

        # Reset PX4 control pipeline
        self._control_pipeline.reset(env_ids)
        
        # Reset robot
        self._robot.reset(env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)


@configclass
class PX4ControlActionCfg(ActionTermCfg):
    """
    Configuration for PX4ControlAction.
    
    See :class:`PX4ControlAction` for more details.
    """

    class_type: type[ActionTerm] = PX4ControlAction
    """Class of the action term."""

    asset_name: str = "robot"
    """Name of the asset in the environment."""
    
    robot_config_name: str = "generic_quad"
    """Name of robot configuration from config files.
    Options: "generic_quad", "crazyflie", "racing", "large_quad"
    """
    
    max_body_rate: tuple[float, float, float] = (10.0, 10.0, 5.0)
    """Maximum absolute commanded body rates in rad/s [roll, pitch, yaw]."""
    
    throttle_limits: tuple[float, float] = (0.0, 1.0)
    """Throttle fraction limits applied after action mapping [min, max]."""
