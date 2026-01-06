# Copyright (c) 2025
# SPDX-License-Identifier: BSD-3-Clause

"""
PX4-style control configuration.

This file contains controller gains and parameters for the PX4-style control system.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RateControllerConfig:
    """Configuration for PX4 rate controller (PID angular rate control)."""
    
    # PID gains [roll, pitch, yaw]
    p_gains: List[float] = field(default_factory=lambda: [0.15, 0.15, 0.30])
    i_gains: List[float] = field(default_factory=lambda: [0.20, 0.20, 0.10])
    d_gains: List[float] = field(default_factory=lambda: [0.003, 0.003, 0.001])
    
    # Integral limits [roll, pitch, yaw]
    i_limits: List[float] = field(default_factory=lambda: [0.3, 0.3, 0.4])
    
    # Feedforward gains [roll, pitch, yaw] (optional)
    ff_gains: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    
    # I-term reduction parameter (degrees)
    max_rate_error_for_i_reduction: float = 400.0
    
    def scale_by_inertia(self, inertia: List[float]) -> 'RateControllerConfig':
        """
        Scale gains by inertia for better tuning transfer.
        
        Args:
            inertia: [Ixx, Iyy, Izz] in kg*m^2
        
        Returns:
            New config with scaled gains
        """
        return RateControllerConfig(
            p_gains=[self.p_gains[i] * inertia[i] for i in range(3)],
            i_gains=[self.i_gains[i] * inertia[i] for i in range(3)],
            d_gains=[self.d_gains[i] * inertia[i] for i in range(3)],
            i_limits=self.i_limits.copy(),
            ff_gains=self.ff_gains.copy(),
            max_rate_error_for_i_reduction=self.max_rate_error_for_i_reduction,
        )


@dataclass
class MotorModelConfig:
    """Configuration for motor dynamics model."""
    
    # Enable motor dynamics
    use_motor_model: bool = True
    
    # Use RPM-based dynamics (vs direct thrust)
    use_rps: bool = True
    
    # Integration scheme: 'euler' or 'rk4'
    integration_scheme: str = 'rk4'
    
    # Discrete approximation for mixing factor
    use_discrete_approximation: bool = True
    
    # Motor limits (set from robot config)
    min_thrust: float = 0.0
    max_thrust: float = 5.0
    max_thrust_rate: float = 250.0
    
    # Motor time constants
    motor_time_constant_increasing: float = 0.02
    motor_time_constant_decreasing: float = 0.01
    
    # Thrust constant for RPM mode (F = k_t * omega^2)
    motor_thrust_constant: float = 1e-5


@dataclass
class ControlAllocationConfig:
    """Configuration for control allocation."""
    
    # Rotor configuration type
    rotor_type: str = "quad_x"  # "quad_x" or "quad_plus"
    
    # Physical parameters (set from robot config)
    arm_length: float = 0.17
    thrust_coef: float = 1.0
    moment_ratio: float = 0.016
    
    # Thrust normalization (total max thrust)
    thrust_normalization: float = 20.0


@dataclass
class AngularAccelFilterConfig:
    """Configuration for angular acceleration filtering (PX4-style D-term)."""
    
    # Enable internal angular acceleration calculation and filtering
    enabled: bool = True
    
    # Low-pass filter cutoff frequency [Hz]
    # PX4 default (IMU_DGYRO_CUTOFF): 30-80 Hz
    # - Lower values: better noise rejection, slower response
    # - Higher values: faster response, more noise
    # Typical values:
    #   - Smooth flight: 30 Hz
    #   - Standard: 50 Hz
    #   - Racing: 60-80 Hz
    cutoff_freq_hz: float = 50.0
    
    # Sample rate [Hz] (usually 1/dt from simulation)
    # If not specified, will use 1/dt from pipeline
    sample_rate_hz: Optional[float] = None
    
    def get_sample_rate(self, dt: float) -> float:
        """Get effective sample rate."""
        return self.sample_rate_hz if self.sample_rate_hz is not None else 1.0 / dt


@dataclass
class PX4ControlPipelineConfig:
    """Complete configuration for PX4 control pipeline."""
    
    # Sub-configurations
    rate_controller: RateControllerConfig = field(default_factory=RateControllerConfig)
    motor_model: MotorModelConfig = field(default_factory=MotorModelConfig)
    allocation: ControlAllocationConfig = field(default_factory=ControlAllocationConfig)
    angular_accel_filter: AngularAccelFilterConfig = field(default_factory=AngularAccelFilterConfig)
    
    @classmethod
    def from_robot_config(cls, robot_config) -> 'PX4ControlPipelineConfig':
        """
        Create control configuration from robot configuration.
        
        Args:
            robot_config: Robot configuration (from quad_config.py)
        
        Returns:
            Complete control pipeline configuration
        """
        # Create base rate controller config
        base_rate_config = RateControllerConfig()
        
        # Scale by inertia
        rate_config = base_rate_config.scale_by_inertia(robot_config.inertia)
        
        # Motor model config
        motor_config = MotorModelConfig(
            min_thrust=robot_config.min_thrust_per_motor,
            max_thrust=robot_config.max_thrust_per_motor,
            max_thrust_rate=robot_config.max_motor_thrust_rate,
            motor_time_constant_increasing=robot_config.motor_time_constant_increasing,
            motor_time_constant_decreasing=robot_config.motor_time_constant_decreasing,
            motor_thrust_constant=robot_config.motor_thrust_constant,
        )
        
        # Allocation config
        allocation_config = ControlAllocationConfig(
            rotor_type=robot_config.rotor_configuration,
            arm_length=robot_config.arm_length,
            thrust_coef=robot_config.thrust_coef,
            moment_ratio=robot_config.moment_ratio,
            thrust_normalization=robot_config.get_total_max_thrust(),
        )
        
        # Angular acceleration filter config
        # Use default for most robots, racing drones may want higher cutoff
        angular_accel_filter_config = AngularAccelFilterConfig(
            enabled=True,
            cutoff_freq_hz=50.0,  # Standard PX4 value
        )
        
        return cls(
            rate_controller=rate_config,
            motor_model=motor_config,
            allocation=allocation_config,
            angular_accel_filter=angular_accel_filter_config,
        )


# Predefined configurations for common robots
@dataclass
class GenericQuadControlConfig(PX4ControlPipelineConfig):
    """Control configuration for generic 1kg quadrotor."""
    pass


@dataclass
class CrazyflieControlConfig(PX4ControlPipelineConfig):
    """Control configuration for Crazyflie 2.x."""
    
    def __post_init__(self):
        # Crazyflie-specific tuning
        self.rate_controller = RateControllerConfig(
            p_gains=[0.00025, 0.00025, 0.0005],
            i_gains=[0.0005, 0.0005, 0.0003],
            d_gains=[1e-6, 1e-6, 0.0],
            i_limits=[0.5, 0.5, 0.5],
            ff_gains=[0.0, 0.0, 0.0],
        )


@dataclass
class RacingDroneControlConfig(PX4ControlPipelineConfig):
    """Control configuration for racing drone (aggressive tuning)."""
    
    def __post_init__(self):
        # Racing drone tuning (more aggressive)
        self.rate_controller = RateControllerConfig(
            p_gains=[0.001, 0.001, 0.002],
            i_gains=[0.002, 0.002, 0.001],
            d_gains=[5e-6, 5e-6, 2e-6],
            i_limits=[0.4, 0.4, 0.5],
            ff_gains=[0.0, 0.0, 0.0],
        )
        # Higher cutoff for racing (faster response)
        self.angular_accel_filter = AngularAccelFilterConfig(
            enabled=True,
            cutoff_freq_hz=70.0,
        )


def get_control_config(robot_config_name: str):
    """
    Get control configuration for a specific robot.
    
    Args:
        robot_config_name: Name of robot configuration
    
    Returns:
        Control pipeline configuration
    """
    from ..robot_config.quad_config import get_robot_config
    
    robot_config = get_robot_config(robot_config_name)
    return PX4ControlPipelineConfig.from_robot_config(robot_config)
