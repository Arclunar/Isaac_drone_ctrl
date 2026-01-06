# Copyright (c) 2025
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration module for PX4-style control in isaac_drone_ctrl."""

from .robot_config.quad_config import (
    BaseQuadRotorConfig,
    GenericQuadConfig,
    CrazyflieConfig,
    RacingDroneConfig,
    LargeQuadConfig,
    get_robot_config,
)

from .control_config.px4_control_cfg import (
    RateControllerConfig,
    MotorModelConfig,
    ControlAllocationConfig,
    PX4ControlPipelineConfig,
    GenericQuadControlConfig,
    CrazyflieControlConfig,
    RacingDroneControlConfig,
    get_control_config,
)

__all__ = [
    # Robot configs
    "BaseQuadRotorConfig",
    "GenericQuadConfig",
    "CrazyflieConfig",
    "RacingDroneConfig",
    "LargeQuadConfig",
    "get_robot_config",
    # Control configs
    "RateControllerConfig",
    "MotorModelConfig",
    "ControlAllocationConfig",
    "PX4ControlPipelineConfig",
    "GenericQuadControlConfig",
    "CrazyflieControlConfig",
    "RacingDroneControlConfig",
    "get_control_config",
]
