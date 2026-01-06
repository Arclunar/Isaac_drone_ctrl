# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import cv2
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation, RigidObjectCollection
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import TiledCamera
from isaaclab.utils import configclass
from pathlib import Path
import numpy as np

from .events import reset_after_prev_gate

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# ============= position control command generator ============= #

class PositionControlCommand(CommandTerm):
    """Command generator for position control tasks.

    This command generates target positions for the drone to reach.
    The target can be specified via configuration file (for testing)
    or generated randomly (for training).
    """

    cfg: PositionControlCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: PositionControlCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        self.cfg = cfg

        # extract the robot for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]

        # create buffers
        # -- commands: (x, y, z) in simulation world frame
        self.env_ids = torch.arange(self.num_envs, device=self.device)

        # Create arrow visualization buffers
        self._arrow_positions = torch.zeros(self.num_envs, 3, device=self.device)
        self._arrow_directions = torch.zeros(self.num_envs, 3, device=self.device)

        # Initialize target positions
        self._target_positions = torch.zeros(self.num_envs, 3, device=self.device)

        # Initialize target yaw directions (2D unit vectors in horizontal plane)
        self._target_yaw_vectors = torch.zeros(self.num_envs, 2, device=self.device)

        # Previous robot position for progress tracking
        self._previous_robot_pos = torch.zeros(self.num_envs, 3, device=self.device)

        # If fixed target positions are provided in config, use them
        if hasattr(self.cfg, 'fixed_target_positions') and self.cfg.fixed_target_positions is not None:
            fixed_data = torch.tensor(self.cfg.fixed_target_positions, dtype=torch.float32, device=self.device)
            if fixed_data.dim() == 1:
                fixed_data = fixed_data.unsqueeze(0).expand(self.num_envs, -1)
            elif fixed_data.shape[0] == 1:
                fixed_data = fixed_data.expand(self.num_envs, -1)
            
            # Extract position (first 3 dimensions) and yaw (4th dimension)
            self._target_positions = fixed_data[:, :3] + env.scene.env_origins
            
            # Convert yaw angle to unit vector [cos(yaw), sin(yaw)]
            yaw_angles = fixed_data[:, 3]
            self._target_yaw_vectors[:, 0] = torch.cos(yaw_angles)
            self._target_yaw_vectors[:, 1] = torch.sin(yaw_angles)
        else:
            # Initialize with random positions and yaw vectors
            self._resample_command(self.env_ids)

    def __str__(self) -> str:
        msg = "PositionControlCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired target position and yaw command. Shape is (num_envs, 5).

        The first three elements correspond to (x, y, z) in world frame.
        The last two elements correspond to the target yaw direction as a unit vector in horizontal plane.
        """
        # Concatenate position and yaw vector: [x, y, z, yaw_x, yaw_y]
        return torch.cat([self._target_positions, self._target_yaw_vectors], dim=-1)

    @property
    def previous_pos(self) -> torch.Tensor:
        """The previous robot position for progress tracking."""
        return self._previous_robot_pos

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        """Resample target positions for the given environments.

        Args:
            env_ids: List of environment IDs to resample commands for.
        """
        if not hasattr(self.cfg, 'fixed_target_positions') or self.cfg.fixed_target_positions is None:
            # Generate random target positions within specified ranges
            x_range = self.cfg.target_position_range[0]
            y_range = self.cfg.target_position_range[1]
            z_range = self.cfg.target_position_range[2]

            # Random positions
            new_x = torch.rand(len(env_ids), device=self.device) * (x_range[1] - x_range[0]) + x_range[0]
            new_y = torch.rand(len(env_ids), device=self.device) * (y_range[1] - y_range[0]) + y_range[0]
            new_z = torch.rand(len(env_ids), device=self.device) * (z_range[1] - z_range[0]) + z_range[0]

            # Set new target positions
            self._target_positions[env_ids, 0] = new_x
            self._target_positions[env_ids, 1] = new_y
            self._target_positions[env_ids, 2] = new_z

            # Add environment origins
            self._target_positions[env_ids] += self._env.scene.env_origins[env_ids]

            # Generate random yaw angles and convert to unit vectors
            random_yaw = torch.rand(len(env_ids), device=self.device) * 2 * torch.pi - torch.pi
            new_yaw_x = torch.cos(random_yaw)
            new_yaw_y = torch.sin(random_yaw)

            # Set new yaw vectors
            self._target_yaw_vectors[env_ids, 0] = new_yaw_x
            self._target_yaw_vectors[env_ids, 1] = new_yaw_y

    def _update_command(self):
        """Update the command and track previous robot position for progress."""
        # Store current position as previous for next step
        if self.robot.is_initialized:
            self._previous_robot_pos = self.robot.data.root_pos_w.clone()

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "target_visualizer"):
                # -- goal pose
                self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
                # -- yaw arrows
                self.current_yaw_arrow = VisualizationMarkers(self.cfg.current_yaw_arrow_cfg)
                self.target_yaw_arrow = VisualizationMarkers(self.cfg.target_yaw_arrow_cfg)
            # set their visibility to true
            self.target_visualizer.set_visibility(True)
            self.current_yaw_arrow.set_visibility(True)
            self.target_yaw_arrow.set_visibility(True)
        else:
            if hasattr(self, "target_visualizer"):
                self.target_visualizer.set_visibility(False)
            if hasattr(self, "current_yaw_arrow"):
                self.current_yaw_arrow.set_visibility(False)
            if hasattr(self, "target_yaw_arrow"):
                self.target_yaw_arrow.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        if not self.robot.is_initialized:
            return

        # update the position marker
        if hasattr(self, "target_visualizer"):
            # Use identity quaternion for position-only visualization
            target_quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device).expand(self.num_envs, -1)
            self.target_visualizer.visualize(self._target_positions, target_quats)

        # update yaw arrows - Parkour style implementation
        if hasattr(self, "current_yaw_arrow") and hasattr(self, "target_yaw_arrow"):
            # Get current drone position
            drone_pos = self.robot.data.root_pos_w.clone()

            # Arrows slightly offset in height for better visibility
            # Make sure to expand properly for batch dimension
            current_arrow_offset = torch.tensor([[0.0, 0.0, 1.0]], device=self.device)
            target_arrow_offset = torch.tensor([[0.0, 0.0, 1.1]], device=self.device)

            # Slightly different positions for better comparison
            current_arrow_pos = drone_pos + current_arrow_offset
            target_arrow_pos = drone_pos + target_arrow_offset

            # Current yaw arrow: extract only horizontal yaw from drone orientation (ignore pitch/roll)
            (roll, pitch, current_yaw) = math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w)
            # Create quaternion with only yaw rotation (zero pitch/roll)
            zeros = torch.zeros_like(current_yaw)
            current_arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, current_yaw)

            # Target yaw arrow: convert 2D yaw vector to quaternion - Parkour style
            target_yaw = torch.atan2(self._target_yaw_vectors[:, 1], self._target_yaw_vectors[:, 0])
            # Create quaternion with yaw rotation around Z axis (up direction)
            target_arrow_quat = math_utils.quat_from_euler_xyz(zeros, zeros, target_yaw)

            # Back to original scaling to avoid flat arrow appearance
            fixed_scale = torch.tensor([[0.25, 0.25, 0.5]], device=self.device).expand(self.num_envs, -1)

            # Visualize arrows
            self.current_yaw_arrow.visualize(current_arrow_pos, current_arrow_quat, fixed_scale)
            self.target_yaw_arrow.visualize(target_arrow_pos, target_arrow_quat, fixed_scale)

    

@configclass
class PositionControlCommandCfg(CommandTermCfg):
    """Configuration for position control command generator."""

    class_type: type = PositionControlCommand

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""

    target_position_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-2.0, 2.0),  # x range
        (-2.0, 2.0),  # y range
        (0.5, 2.0)    # z range
    )
    """Range for random target position generation as ((x_min, x_max), (y_min, y_max), (z_min, z_max))."""

    fixed_target_positions: list[float] | None = None
    """Fixed target position(s) and yaw to use instead of random generation.
    Can be a single target [x, y, z, yaw] or multiple targets [[x1, y1, z1, yaw1], [x2, y2, z2, yaw2], ...].
    The yaw angle is in radians. If None, random positions and yaw are generated."""

    resampling_time_range: tuple[float, float] = (5.0, 10.0)
    """Time range for resampling commands in seconds. Not used in this implementation."""

    target_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(
        prim_path="/Visuals/Command/target_position"
    )
    """The configuration for the target position visualization marker."""
    
    # Set the scale of the visualization markers
    target_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    # Arrow visualizer for current yaw direction (green arrow) - original scale
    current_yaw_arrow_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/current_yaw_arrow",
        markers={
            "arrow": sim_utils.UsdFileCfg(
                usd_path="assets/nucleus/Isaac/4.5/Isaac/Props/UIElements/arrow_x.usd",
                scale=(0.25, 0.25, 1.0),  # Back to original scale
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),  # Green
            )
        },
    )
    """The configuration for the current yaw direction arrow visualization marker."""

    # Arrow visualizer for target yaw direction (red arrow) - original scale
    target_yaw_arrow_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/target_yaw_arrow",
        markers={
            "arrow": sim_utils.UsdFileCfg(
                usd_path="assets/nucleus/Isaac/4.5/Isaac/Props/UIElements/arrow_x.usd",
                scale=(0.25, 0.25, 1.0),  # Back to original scale
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),  # Red
            )
        },
    )
    """The configuration for the target yaw direction arrow visualization marker."""

