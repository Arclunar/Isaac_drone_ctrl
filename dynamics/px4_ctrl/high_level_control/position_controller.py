"""
PX4-style Position Controller.

Implements a cascaded position-velocity controller following PX4's approach:
- Position P-controller: position error -> velocity setpoint
- Velocity PID-controller: velocity error -> thrust and attitude setpoint

Reference:
- PX4-Autopilot/src/modules/mc_pos_control/PositionControl/PositionControl.cpp
- PX4 control documentation
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PositionControllerConfig:
    """Configuration for position controller."""
    
    # Position control gains (P-controller)
    pos_p_gains: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])  # [x, y, z]
    
    # Velocity control gains (PID-controller)
    vel_p_gains: List[float] = field(default_factory=lambda: [3.0, 3.0, 4.0])  # [x, y, z]
    vel_i_gains: List[float] = field(default_factory=lambda: [0.4, 0.4, 0.5])  # [x, y, z]
    vel_d_gains: List[float] = field(default_factory=lambda: [0.2, 0.2, 0.0])  # [x, y, z]
    
    # Velocity limits [m/s]
    max_vel_horizontal: float = 10.0
    max_vel_up: float = 3.0
    max_vel_down: float = 2.0
    
    # Thrust limits (normalized)
    min_thrust: float = 0.1
    max_thrust: float = 0.9
    hover_thrust: float = 0.5  # Normalized hover thrust
    
    # Tilt limit [rad]
    max_tilt: float = 1.0  # ~57 degrees
    
    # Integral limits
    vel_i_limit: float = 0.4


class PositionController:
    """
    PX4-style cascaded position-velocity controller.
    
    Implements:
    1. Position P-controller: generates velocity setpoint from position error
    2. Velocity PID-controller: generates thrust and tilt setpoint from velocity error
    
    The output is:
    - Desired thrust (normalized)
    - Desired tilt angles (roll, pitch) for attitude controller
    - Desired yaw angle
    """
    
    def __init__(
        self,
        num_envs: int,
        config: Optional[PositionControllerConfig] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        """
        Initialize position controller.
        
        Args:
            num_envs: Number of parallel environments
            config: Controller configuration
            device: Torch device
            dtype: Torch data type
        """
        self.num_envs = num_envs
        self.device = device
        self.dtype = dtype
        
        if config is None:
            config = PositionControllerConfig()
        self.config = config
        
        # Convert gains to tensors
        self.pos_p = torch.tensor(config.pos_p_gains, device=device, dtype=dtype)
        self.vel_p = torch.tensor(config.vel_p_gains, device=device, dtype=dtype)
        self.vel_i = torch.tensor(config.vel_i_gains, device=device, dtype=dtype)
        self.vel_d = torch.tensor(config.vel_d_gains, device=device, dtype=dtype)
        
        # Integral state
        self.vel_int = torch.zeros(num_envs, 3, device=device, dtype=dtype)
        self.prev_vel_error = torch.zeros(num_envs, 3, device=device, dtype=dtype)
        
        # Constants
        self.gravity = 9.81
        
    def compute(
        self,
        position: torch.Tensor,
        velocity: torch.Tensor,
        position_target: torch.Tensor,
        velocity_target: torch.Tensor,
        yaw: torch.Tensor,
        yaw_target: torch.Tensor,
        dt: float,
    ) -> tuple:
        """
        Compute control output.
        
        Args:
            position: Current position [num_envs, 3] (x, y, z in world frame)
            velocity: Current velocity [num_envs, 3] (vx, vy, vz in world frame)
            position_target: Target position [num_envs, 3]
            velocity_target: Target velocity [num_envs, 3] (feed-forward)
            yaw: Current yaw angle [num_envs]
            yaw_target: Target yaw angle [num_envs]
            dt: Time step [s]
            
        Returns:
            thrust_normalized: Desired total thrust (normalized) [num_envs]
            desired_attitude: Desired roll, pitch, yaw [num_envs, 3]
            vel_setpoint: Velocity setpoint for logging [num_envs, 3]
        """
        # Ensure all inputs are correct dtype
        position = position.to(dtype=self.dtype)
        velocity = velocity.to(dtype=self.dtype)
        position_target = position_target.to(dtype=self.dtype)
        velocity_target = velocity_target.to(dtype=self.dtype)
        yaw = yaw.to(dtype=self.dtype)
        yaw_target = yaw_target.to(dtype=self.dtype)
        
        # Position P-controller
        pos_error = position_target - position
        vel_setpoint_pos = pos_error * self.pos_p.unsqueeze(0)
        
        # Combine with feed-forward velocity
        vel_setpoint = vel_setpoint_pos + velocity_target
        
        # Limit velocity setpoint
        vel_setpoint_limited = self._limit_velocity(vel_setpoint)
        
        # Velocity PID-controller
        vel_error = vel_setpoint_limited - velocity
        
        # P-term
        accel_p = vel_error * self.vel_p.unsqueeze(0)
        
        # I-term
        self.vel_int += vel_error * dt * self.vel_i.unsqueeze(0)
        self.vel_int = torch.clamp(
            self.vel_int,
            -self.config.vel_i_limit,
            self.config.vel_i_limit
        )
        accel_i = self.vel_int
        
        # D-term
        vel_error_derivative = (vel_error - self.prev_vel_error) / dt
        accel_d = vel_error_derivative * self.vel_d.unsqueeze(0)
        self.prev_vel_error = vel_error.clone()
        
        # Total desired acceleration
        accel_desired = accel_p + accel_i + accel_d
        
        # Add gravity compensation
        accel_desired[:, 2] += self.gravity
        
        # Convert acceleration to thrust and attitude
        thrust_normalized, roll_desired, pitch_desired = self._accel_to_attitude(
            accel_desired, yaw
        )
        
        # Limit thrust
        thrust_normalized = torch.clamp(
            thrust_normalized,
            self.config.min_thrust,
            self.config.max_thrust
        )
        
        # Combine attitude
        desired_attitude = torch.stack([
            roll_desired,
            pitch_desired,
            yaw_target
        ], dim=1)
        
        return thrust_normalized, desired_attitude, vel_setpoint_limited
    
    def _limit_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        """
        Limit velocity setpoint.
        
        Args:
            velocity: Velocity vector [num_envs, 3]
            
        Returns:
            Limited velocity [num_envs, 3]
        """
        vel_limited = velocity.clone()
        
        # Horizontal velocity limit (x, y)
        vel_horizontal = torch.sqrt(velocity[:, 0]**2 + velocity[:, 1]**2)
        scale_horizontal = torch.where(
            vel_horizontal > self.config.max_vel_horizontal,
            self.config.max_vel_horizontal / (vel_horizontal + 1e-6),
            torch.ones_like(vel_horizontal)
        )
        vel_limited[:, 0] = velocity[:, 0] * scale_horizontal
        vel_limited[:, 1] = velocity[:, 1] * scale_horizontal
        
        # Vertical velocity limits
        vel_limited[:, 2] = torch.clamp(
            velocity[:, 2],
            -self.config.max_vel_down,
            self.config.max_vel_up
        )
        
        return vel_limited
    
    def _accel_to_attitude(
        self,
        accel: torch.Tensor,
        yaw: torch.Tensor
    ) -> tuple:
        """
        Convert desired acceleration to thrust and attitude.
        
        This follows PX4's approach of computing the desired body z-axis
        from the acceleration vector, then decomposing into thrust and tilt.
        
        Args:
            accel: Desired acceleration [num_envs, 3] in world frame
            yaw: Current yaw angle [num_envs]
            
        Returns:
            thrust_normalized: Normalized thrust [num_envs]
            roll: Desired roll angle [num_envs]
            pitch: Desired pitch angle [num_envs]
        """
        # Thrust magnitude (normalized by hover thrust)
        thrust_magnitude = torch.norm(accel, dim=1)
        thrust_normalized = thrust_magnitude / self.gravity * self.config.hover_thrust
        
        # Desired body z-axis (points in direction of thrust)
        body_z = accel / (thrust_magnitude.unsqueeze(1) + 1e-6)
        
        # Limit tilt
        body_z[:, 2] = torch.clamp(body_z[:, 2], torch.cos(torch.tensor(self.config.max_tilt)), 1.0)
        body_z = body_z / torch.norm(body_z, dim=1, keepdim=True)
        
        # Compute roll and pitch from body z-axis and yaw
        # This is a simplified version - full version would preserve yaw heading
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        
        # Desired roll and pitch
        # pitch = asin(-body_z_x)
        # roll = atan2(body_z_y, body_z_z)
        pitch = torch.asin(-torch.clamp(body_z[:, 0], -1.0, 1.0))
        roll = torch.atan2(body_z[:, 1], body_z[:, 2])
        
        return thrust_normalized, roll, pitch
    
    def reset(self, env_ids: Optional[torch.Tensor] = None):
        """
        Reset controller state.
        
        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        if env_ids is None:
            self.vel_int.zero_()
            self.prev_vel_error.zero_()
        else:
            self.vel_int[env_ids] = 0.0
            self.prev_vel_error[env_ids] = 0.0
