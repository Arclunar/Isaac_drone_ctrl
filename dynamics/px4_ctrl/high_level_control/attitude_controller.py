"""
PX4-style Attitude Controller.

Implements quaternion-based attitude control following PX4's approach:
- Converts attitude error (quaternion) to rate setpoint
- Proportional controller with yaw prioritization option

Reference:
- PX4-Autopilot/src/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp
- "Nonlinear Quadrocopter Attitude Control" by Brescianini, Hehn, D'Andrea (2013)
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional
import math


@dataclass
class AttitudeControllerConfig:
    """Configuration for attitude controller."""
    
    # Proportional gains for attitude control
    p_gains: List[float] = field(default_factory=lambda: [6.0, 6.0, 3.0])  # [roll, pitch, yaw]
    
    # Rate limits [rad/s]
    rate_limit: List[float] = field(default_factory=lambda: [3.0, 3.0, 1.5])  # [roll, pitch, yaw]
    
    # Yaw weight (deprioritize yaw compared to roll/pitch)
    yaw_weight: float = 0.4


class AttitudeController:
    """
    PX4-style quaternion-based attitude controller.
    
    Implements proportional attitude control that converts attitude error
    (represented as quaternion) into body rate setpoints.
    
    Reference paper:
    "Nonlinear Quadrocopter Attitude Control" (2013)
    by Dario Brescianini, Markus Hehn, Raffaello D'Andrea
    ETH Zurich
    """
    
    def __init__(
        self,
        num_envs: int,
        config: Optional[AttitudeControllerConfig] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        """
        Initialize attitude controller.
        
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
            config = AttitudeControllerConfig()
        self.config = config
        
        # Convert gains to tensors
        self.p_gains = torch.tensor(config.p_gains, device=device, dtype=dtype)
        self.rate_limit = torch.tensor(config.rate_limit, device=device, dtype=dtype)
        
        # Apply yaw weight
        self.p_gains[2] *= config.yaw_weight
        
    def compute(
        self,
        attitude_current: torch.Tensor,
        attitude_target: torch.Tensor,
        yaw_rate_feedforward: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute rate setpoint from attitude error using PX4's tilt-yaw separation.
        
        This implements PX4's approach:
        1. Separate tilt (roll/pitch) and yaw components
        2. Prioritize tilt control over yaw (yaw_weight)
        3. Compute error quaternion and convert to rates
        4. Add yaw rate feedforward in world frame
        
        Args:
            attitude_current: Current attitude as quaternion [num_envs, 4] (w, x, y, z)
                             or Euler angles [num_envs, 3] (roll, pitch, yaw)
            attitude_target: Target attitude as quaternion [num_envs, 4] (w, x, y, z)
                            or Euler angles [num_envs, 3] (roll, pitch, yaw)
            yaw_rate_feedforward: Optional yaw rate feed-forward [num_envs] (in world Z-axis)
            
        Returns:
            rate_setpoint: Desired body rates [num_envs, 3] (roll rate, pitch rate, yaw rate)
        """
        # Check if input is Euler angles or quaternion
        if attitude_current.shape[1] == 3:
            # Convert Euler to quaternion
            q_current = self._euler_to_quaternion(attitude_current)
            q_target = self._euler_to_quaternion(attitude_target)
        else:
            q_current = attitude_current
            q_target = attitude_target
        
        # Ensure quaternions are normalized
        q_current = q_current / torch.norm(q_current, dim=1, keepdim=True)
        q_target = q_target / torch.norm(q_target, dim=1, keepdim=True)
        
        # PX4's tilt-yaw separation approach
        # Step 1: Calculate reduced desired attitude neglecting vehicle's yaw to prioritize roll and pitch
        e_z = self._quaternion_to_dcm_z(q_current)  # Current body Z-axis
        e_z_d = self._quaternion_to_dcm_z(q_target)  # Desired body Z-axis
        
        # Reduced desired quaternion (only represents tilt, no yaw)
        q_red = self._quaternion_from_two_vectors(e_z, e_z_d)
        
        # Check for singularity (vehicle and thrust in opposite directions)
        singularity = (torch.abs(q_red[:, 1]) > (1.0 - 1e-5)) | (torch.abs(q_red[:, 2]) > (1.0 - 1e-5))
        
        # Transform to world frame reduced desired attitude
        # q_red = q_red * q_current (if not in singularity)
        q_red_world = torch.where(
            singularity.unsqueeze(1).expand(-1, 4),
            q_target,  # Use full attitude in singularity case
            self._quaternion_multiply(q_red, q_current)
        )
        
        # Step 2: Extract delta yaw component
        # qd = qd_red * qd_dyaw, so qd_dyaw = qd_red^-1 * qd
        q_dyaw = self._quaternion_multiply(self._quaternion_conjugate(q_red_world), q_target)
        q_dyaw = self._canonicalize_quaternion(q_dyaw)
        
        # Scale the delta yaw by yaw_weight and recombine
        # qd_dyaw has form (cos(angle/2), 0, 0, sin(angle/2))
        # Scale: (cos(w*angle/2), 0, 0, sin(w*angle/2))
        w = self.config.yaw_weight
        yaw_angle_half = torch.acos(torch.clamp(q_dyaw[:, 0], -1.0, 1.0))
        yaw_sign = torch.sign(q_dyaw[:, 3])
        yaw_sign = torch.where(yaw_sign == 0, torch.ones_like(yaw_sign), yaw_sign)
        
        scaled_yaw_half = w * yaw_angle_half
        q_dyaw_scaled = torch.stack([
            torch.cos(scaled_yaw_half),
            torch.zeros_like(scaled_yaw_half),
            torch.zeros_like(scaled_yaw_half),
            yaw_sign * torch.sin(scaled_yaw_half),
        ], dim=1)
        
        # Recombine: qd = qd_red * qd_dyaw_scaled
        q_desired_final = self._quaternion_multiply(q_red_world, q_dyaw_scaled)
        
        # Step 3: Compute error quaternion
        # qe = q_current^-1 * qd
        q_error = self._quaternion_multiply(self._quaternion_conjugate(q_current), q_desired_final)
        q_error = self._canonicalize_quaternion(q_error)
        
        # Step 4: Convert to rate setpoint
        # eq = 2 * sin(alpha/2) * axis = 2 * qe.imag (for canonical quaternion)
        eq = 2.0 * q_error[:, 1:4]
        
        # Apply proportional gain (element-wise multiplication)
        rate_setpoint = eq * self.p_gains.unsqueeze(0)
        
        # Step 5: Add yaw rate feed-forward in world frame
        # yawspeed_setpoint is rotation around world Z-axis
        # Transform to body frame: world_z_in_body = R^T * [0, 0, 1] = q^-1 * [0,0,1]
        if yaw_rate_feedforward is not None:
            world_z_in_body = self._quaternion_to_dcm_z(self._quaternion_conjugate(q_current))
            rate_setpoint += world_z_in_body * yaw_rate_feedforward.unsqueeze(1)
        
        # Step 6: Apply rate limits
        rate_setpoint = torch.clamp(
            rate_setpoint,
            -self.rate_limit.unsqueeze(0),
            self.rate_limit.unsqueeze(0)
        )
        
        return rate_setpoint
    
    def _euler_to_quaternion(self, euler: torch.Tensor) -> torch.Tensor:
        """
        Convert Euler angles (roll, pitch, yaw) to quaternion (w, x, y, z).
        
        Args:
            euler: Euler angles [num_envs, 3] (roll, pitch, yaw)
            
        Returns:
            Quaternion [num_envs, 4] (w, x, y, z)
        """
        roll = euler[:, 0]
        pitch = euler[:, 1]
        yaw = euler[:, 2]
        
        cy = torch.cos(yaw * 0.5)
        sy = torch.sin(yaw * 0.5)
        cp = torch.cos(pitch * 0.5)
        sp = torch.sin(pitch * 0.5)
        cr = torch.cos(roll * 0.5)
        sr = torch.sin(roll * 0.5)
        
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        
        return torch.stack([w, x, y, z], dim=1)
    
    def _quaternion_multiply(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """
        Multiply two quaternions: q1 * q2.
        
        Args:
            q1: First quaternion [num_envs, 4] (w, x, y, z)
            q2: Second quaternion [num_envs, 4] (w, x, y, z)
            
        Returns:
            Result quaternion [num_envs, 4] (w, x, y, z)
        """
        w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
        w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
        
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        
        return torch.stack([w, x, y, z], dim=1)
    
    def _quaternion_conjugate(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute quaternion conjugate (inverse for unit quaternions).
        
        Args:
            q: Quaternion [num_envs, 4] (w, x, y, z)
            
        Returns:
            Conjugate quaternion [num_envs, 4] (w, -x, -y, -z)
        """
        return torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=1)
    
    def _quaternion_to_dcm_z(self, q: torch.Tensor) -> torch.Tensor:
        """
        Extract Z column of DCM from quaternion (body Z-axis in world frame).
        
        Args:
            q: Quaternion [num_envs, 4] (w, x, y, z)
            
        Returns:
            Z-axis vector [num_envs, 3]
        """
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        
        # Third column of rotation matrix
        dcm_z_x = 2.0 * (x * z + w * y)
        dcm_z_y = 2.0 * (y * z - w * x)
        dcm_z_z = 1.0 - 2.0 * (x * x + y * y)
        
        return torch.stack([dcm_z_x, dcm_z_y, dcm_z_z], dim=1)
    
    def _quaternion_from_two_vectors(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        """
        Compute quaternion that rotates from v1 to v2.
        
        Args:
            v1: First vector [num_envs, 3]
            v2: Second vector [num_envs, 3]
            
        Returns:
            Quaternion [num_envs, 4] (w, x, y, z)
        """
        # Normalize inputs
        v1_norm = v1 / (torch.norm(v1, dim=1, keepdim=True) + 1e-8)
        v2_norm = v2 / (torch.norm(v2, dim=1, keepdim=True) + 1e-8)
        
        # Cross product and dot product
        cross = torch.cross(v1_norm, v2_norm, dim=1)
        dot = torch.sum(v1_norm * v2_norm, dim=1)
        
        # Quaternion construction
        # w = sqrt((|v1||v2| + v1·v2) / 2) = sqrt((1 + dot) / 2)
        # xyz = cross / (2 * w)
        w = torch.sqrt((1.0 + dot) / 2.0)
        xyz = cross / (2.0 * w.unsqueeze(1) + 1e-8)
        
        q = torch.cat([w.unsqueeze(1), xyz], dim=1)
        
        return q
    
    def _canonicalize_quaternion(self, q: torch.Tensor) -> torch.Tensor:
        """
        Ensure quaternion has positive w (shortest rotation).
        
        Args:
            q: Quaternion [num_envs, 4] (w, x, y, z)
            
        Returns:
            Canonical quaternion with w >= 0
        """
        sign = torch.sign(q[:, 0])
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        return q * sign.unsqueeze(1)
    
    def _quaternion_to_rate(self, q_error: torch.Tensor) -> torch.Tensor:
        """
        Convert attitude error quaternion to rate setpoint.
        
        Following PX4's implementation:
        - Sign of quaternion is chosen such that w >= 0
        - Rate = 2 * sign(w) * [x, y, z]
        
        Args:
            q_error: Error quaternion [num_envs, 4] (w, x, y, z)
            
        Returns:
            Rate vector [num_envs, 3]
        """
        # Ensure w is positive (choose shortest rotation)
        sign = torch.sign(q_error[:, 0])
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)  # Handle w=0 case
        
        # Extract vector part and apply sign
        rate = 2.0 * sign.unsqueeze(1) * q_error[:, 1:4]
        
        return rate
    
    def reset(self, env_ids: Optional[torch.Tensor] = None):
        """
        Reset controller state.
        
        Args:
            env_ids: Environment indices to reset. If None, reset all.
        """
        # Attitude controller is stateless (no integrators)
        pass
