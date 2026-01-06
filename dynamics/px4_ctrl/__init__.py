"""
PX4 Control Module for Isaac Drone Control.

This module provides PX4-style flight control components including:
- Rate controller (PID with anti-windup)
- Control allocation (rotor geometry-based)
- Motor model (first-order dynamics)
- Complete control pipeline

The implementation is based on PX4 Autopilot source code and aerial_gym_simulator.
"""

from .px4_rate_controller import PX4RateController
from .px4_allocation import PX4ControlAllocation
from .px4_motor import PX4MotorModel
from .px4_control_pipeline import PX4ControlPipeline
from .filters import FirstOrderLowPassFilter, SecondOrderLowPassFilter

# Configuration utilities
from .config.robot_config.quad_config import (
    BaseQuadRotorConfig as QuadrotorConfig,
    GenericQuadConfig,
    CrazyflieConfig,
    RacingDroneConfig,
    LargeQuadConfig,
    X500Config,
    ALL_CONFIGS,
)
from .config.control_config.px4_control_cfg import (
    RateControllerConfig,
    MotorModelConfig,
    ControlAllocationConfig,
    AngularAccelFilterConfig,
    PX4ControlPipelineConfig,
)

__all__ = [
    # Core classes
    "PX4RateController",
    "PX4ControlAllocation",
    "PX4MotorModel",
    "PX4ControlPipeline",
    # Filters
    "FirstOrderLowPassFilter",
    "SecondOrderLowPassFilter",
    # Config classes
    "RateControllerConfig",
    "MotorModelConfig",
    "ControlAllocationConfig",
    "AngularAccelFilterConfig",
    "PX4ControlPipelineConfig",
    # Robot configs
    "QuadrotorConfig",
    "GenericQuadConfig",
    "CrazyflieConfig",
    "RacingDroneConfig",
    "LargeQuadConfig",
    "X500Config",
    "ALL_CONFIGS",
]

__version__ = "1.0.0"
