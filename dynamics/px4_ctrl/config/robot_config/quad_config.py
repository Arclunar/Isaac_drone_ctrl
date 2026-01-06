# Copyright (c) 2025
# SPDX-License-Identifier: BSD-3-Clause

"""
Base configuration for quadrotor robots.

This file contains physical parameters for different quadrotor platforms.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class BaseQuadRotorConfig:
    """Base configuration for a standard quadrotor."""
    
    # Robot identification
    name: str = "base_quadrotor"
    
    # Physical parameters
    mass: float = 1.0  # kg
    arm_length: float = 0.17  # m, distance from center to motor
    
    # Inertia tensor [Ixx, Iyy, Izz] in kg*m^2
    inertia: List[float] = field(default_factory=lambda: [0.01, 0.01, 0.02])
    
    # Motor/Rotor configuration
    num_motors: int = 4
    rotor_configuration: str = "quad_x"  # "quad_x" or "quad_plus"
    
    # Rotor thrust parameters
    thrust_coef: float = 1.0  # Normalized thrust coefficient
    moment_ratio: float = 0.016  # Torque/thrust ratio (typically 0.005-0.02)
    
    # Motor parameters
    max_thrust_per_motor: float = 5.0  # N
    min_thrust_per_motor: float = 0.0  # N
    max_motor_thrust_rate: float = 250.0  # N/s
    
    # Motor dynamics
    motor_time_constant_increasing: float = 0.02  # s
    motor_time_constant_decreasing: float = 0.01  # s
    motor_thrust_constant: float = 1e-5  # F = k_t * omega^2 (for RPM mode)
    
    # Motor rotation directions (for quad-X: [CCW, CW, CCW, CW])
    motor_directions: List[int] = field(default_factory=lambda: [-1, 1, -1, 1])
    
    def get_total_max_thrust(self) -> float:
        """Get total maximum thrust."""
        return self.max_thrust_per_motor * self.num_motors
    
    def get_hover_thrust(self) -> float:
        """Get approximate hover thrust (assuming g=9.81)."""
        return self.mass * 9.81


@dataclass
class GenericQuadConfig(BaseQuadRotorConfig):
    """Configuration for a generic 1kg quadrotor (similar to racing drone)."""
    
    name: str = "generic_quad_1kg"
    mass: float = 1.0
    arm_length: float = 0.17
    inertia: List[float] = field(default_factory=lambda: [0.01, 0.01, 0.02])
    
    thrust_coef: float = 1.0
    moment_ratio: float = 0.016
    
    max_thrust_per_motor: float = 5.0
    motor_time_constant_increasing: float = 0.02
    motor_time_constant_decreasing: float = 0.01


@dataclass
class CrazyflieConfig(BaseQuadRotorConfig):
    """Configuration for Crazyflie 2.x nano quadrotor."""
    
    name: str = "crazyflie_2x"
    mass: float = 0.027  # kg
    arm_length: float = 0.046 / 2.0  # m (motor-to-motor distance is 46mm)
    
    # Crazyflie inertia from literature
    inertia: List[float] = field(default_factory=lambda: [1.66e-5, 1.66e-5, 2.92e-5])
    
    thrust_coef: float = 1.0
    moment_ratio: float = 0.005964  # Crazyflie-specific value
    
    max_thrust_per_motor: float = 0.16  # N (total ~0.64N for 4 motors)
    motor_time_constant_increasing: float = 0.015  # Fast motors
    motor_time_constant_decreasing: float = 0.008
    motor_thrust_constant: float = 2.3e-8  # Crazyflie motor constant


@dataclass
class RacingDroneConfig(BaseQuadRotorConfig):
    """Configuration for a 250mm racing drone."""
    
    name: str = "racing_drone_250"
    mass: float = 0.5  # kg
    arm_length: float = 0.125  # m (250mm diagonal / 2)
    inertia: List[float] = field(default_factory=lambda: [0.003, 0.003, 0.006])
    
    thrust_coef: float = 1.0
    moment_ratio: float = 0.014
    
    max_thrust_per_motor: float = 3.0  # N
    motor_time_constant_increasing: float = 0.012  # Very fast motors
    motor_time_constant_decreasing: float = 0.006
    motor_thrust_constant: float = 5e-6


@dataclass
class LargeQuadConfig(BaseQuadRotorConfig):
    """Configuration for a large 3kg quadrotor (similar to DJI F550)."""
    
    name: str = "large_quad_3kg"
    mass: float = 3.0  # kg
    arm_length: float = 0.275  # m (550mm diagonal / 2)
    inertia: List[float] = field(default_factory=lambda: [0.05, 0.05, 0.08])
    
    thrust_coef: float = 1.0
    moment_ratio: float = 0.018
    
    max_thrust_per_motor: float = 10.0  # N
    motor_time_constant_increasing: float = 0.035  # Slower, larger motors
    motor_time_constant_decreasing: float = 0.020
    motor_thrust_constant: float = 3e-5


@dataclass
class X500Config(BaseQuadRotorConfig):
    """
    Configuration for PX4 X500 quadrotor.
    
    Based on the Holybro X500 V2 platform with PX4 flight controller.
    This configuration matches the parameters used in aerial_gym_simulator
    and PX4 Gazebo simulations for consistent sim2sim transfer.
    
    Reference:
    - aerial_gym/config/robot_config/x500_config.py
    - PX4 SITL X500 model
    """
    
    name: str = "x500"
    
    # Physical parameters from PX4 Gazebo model
    # Reference: PX4-Autopilot/Tools/simulation/gz/models/x500_base/model.sdf
    mass: float = 1.0  # kg (from Gazebo SDF inertial mass)
    arm_length: float = 0.13  # m (nominal, actual motor position is 0.174m from center)
    
    # Inertia tensor [Ixx, Iyy, Izz] in kg*m^2
    # From PX4 Gazebo x500_base model.sdf inertial parameters
    inertia: List[float] = field(default_factory=lambda: [0.0108, 0.0108, 0.0200])
    
    # Motor/Rotor configuration
    num_motors: int = 4
    rotor_configuration: str = "quad_x"
    
    # Rotor parameters
    thrust_coef: float = 1.0
    moment_ratio: float = 0.016  # From momentConstant/motorConstant in PX4 Gazebo
    
    # Motor thrust parameters from PX4 Gazebo configuration
    # motorConstant = 8.54858e-06, maxRotVelocity = 1000 rad/s
    # Max thrust per motor = motorConstant * (maxRotVelocity)^2 = 8.5486 N
    max_thrust_per_motor: float = 8.55  # N (calculated from PX4 Gazebo params)
    min_thrust_per_motor: float = 0.0  # N
    max_motor_thrust_rate: float = 100000.0  # N/s
    
    # Motor dynamics from PX4 Gazebo timeConstants
    motor_time_constant_increasing: float = 0.0125  # s
    motor_time_constant_decreasing: float = 0.025  # s
    
    # Motor thrust constant from PX4 Gazebo
    motor_thrust_constant: float = 8.54858e-6  # N/(rad/s)^2
    
    # Motor rotation directions for quad-X
    # From aerial_gym application_mask and motor_directions:
    # [front_right, back_left, front_left, back_right] = [4, 1, 3, 2]
    # motor_directions = [1, 1, -1, -1] (CCW, CCW, CW, CW)
    # Standard quad-X: [CW, CCW, CW, CCW] for [FR, FL, BL, BR]
    motor_directions: List[int] = field(default_factory=lambda: [-1, 1, -1, 1])
    
    def get_max_rpm(self) -> float:
        """
        Calculate maximum RPM from thrust constant.
        
        Returns:
            Maximum motor RPM
        """
        # F_max = k_t * (rpm/60)^2
        # rpm_max = 60 * sqrt(F_max / k_t)
        import math
        rps_max = math.sqrt(self.max_thrust_per_motor / self.motor_thrust_constant)
        return rps_max * 60.0  # Convert RPS to RPM
    
    def get_motor_constant_rpm_mode(self) -> float:
        """
        Get motor thrust constant in RPM mode.
        
        Returns:
            Thrust constant for RPM: F = k_t_rpm * RPM^2
        """
        # k_t_rps * (RPM/60)^2 = k_t_rpm * RPM^2
        # k_t_rpm = k_t_rps / 3600
        return self.motor_thrust_constant / 3600.0


# Helper function to get configuration by name
def get_robot_config(config_name: str) -> BaseQuadRotorConfig:
    """
    Get robot configuration by name.
    
    Args:
        config_name: Name of the configuration
            - "generic_quad" or "generic"
            - "crazyflie" or "cf2"
            - "racing" or "racing_drone"
            - "large_quad" or "large"
            - "x500"
    
    Returns:
        Robot configuration dataclass
    """
    config_map = {
        "generic_quad": GenericQuadConfig,
        "generic": GenericQuadConfig,
        "crazyflie": CrazyflieConfig,
        "cf2": CrazyflieConfig,
        "racing": RacingDroneConfig,
        "racing_drone": RacingDroneConfig,
        "large_quad": LargeQuadConfig,
        "large": LargeQuadConfig,
        "x500": X500Config,
    }
    
    if config_name not in config_map:
        raise ValueError(
            f"Unknown robot config: {config_name}. "
            f"Available configs: {list(config_map.keys())}"
        )
    
    return config_map[config_name]()


# Dictionary of all available configurations
ALL_CONFIGS = {
    "generic_quad": GenericQuadConfig(),
    "crazyflie": CrazyflieConfig(),
    "racing": RacingDroneConfig(),
    "large_quad": LargeQuadConfig(),
    "x500": X500Config(),
}


# Export all config classes
__all__ = [
    "BaseQuadRotorConfig",
    "GenericQuadConfig",
    "CrazyflieConfig",
    "RacingDroneConfig",
    "LargeQuadConfig",
    "X500Config",
    "get_robot_config",
    "ALL_CONFIGS",
]
