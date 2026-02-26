# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration files for drone racing environment."""


from .x500_config import X500PhysicsConfig, X500_CONFIG, X500RateControllerConfig, X500_RATE_CONTROLLER_CONFIG
from .c5_lidar_config import C5LidarPhysicsConfig, C5_LIDAR_CONFIG, C5LidarRateControllerConfig, C5_LIDAR_RATE_CONTROLLER_CONFIG

__all__ = [
    "X500PhysicsConfig", "X500_CONFIG",
    "X500RateControllerConfig", "X500_RATE_CONTROLLER_CONFIG",
    "C5LidarPhysicsConfig", "C5_LIDAR_CONFIG",
    "C5LidarRateControllerConfig", "C5_LIDAR_RATE_CONTROLLER_CONFIG",
]