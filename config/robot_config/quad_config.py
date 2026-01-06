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
    }
    
    if config_name not in config_map:
        raise ValueError(
            f"Unknown robot config: {config_name}. "
            f"Available configs: {list(config_map.keys())}"
        )
    
    return config_map[config_name]()
