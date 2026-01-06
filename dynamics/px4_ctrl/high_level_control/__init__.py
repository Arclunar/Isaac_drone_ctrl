"""
High-level control modules for PX4-style cascade control.

This module implements position and attitude controllers that sit above
the rate controller, forming a complete cascade control system.

Structure:
- Position Controller: position error -> velocity setpoint
- Velocity Controller: velocity error -> attitude setpoint
- Attitude Controller: attitude error -> rate setpoint
- Rate Controller: rate error -> motor commands (already implemented in px4_ctrl)
"""

from .position_controller import PositionController, PositionControllerConfig
from .attitude_controller import AttitudeController, AttitudeControllerConfig

__all__ = [
    'PositionController',
    'PositionControllerConfig',
    'AttitudeController',
    'AttitudeControllerConfig',
]
