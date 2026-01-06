"""
Test hover control with complete PX4-style cascade controller.

This script tests the newly implemented angular rate controller by:
1. Starting Isaac Sim environment
2. Spawning X500 drone
3. Implementing complete cascade control:
   - Position controller (position -> velocity -> thrust + attitude)
   - Attitude controller (attitude -> rate setpoint)
   - Rate controller (rate -> motor commands) [newly implemented]
4. Command drone to hover at a target position
5. Record and visualize performance

Usage:
    python dynamics/px4_ctrl/high_level_control/test_hover_control.py
"""

import sys
import os

# Add parent directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import time

# Import Isaac Lab components
from omni.isaac.lab.app import AppLauncher

# Parse arguments for Isaac Sim
app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import omni.isaac.core.utils.prims as prim_utils
from omni.isaac.lab.sim import SimulationContext
from omni.isaac.lab.assets import Articulation, ArticulationCfg
from omni.isaac.lab.scene import InteractiveScene, InteractiveSceneCfg
from omni.isaac.lab.sensors import ContactSensor, ContactSensorCfg
from omni.isaac.lab.utils.math import quat_from_euler_xyz, euler_xyz_from_quat

# Import our controllers
from position_controller import PositionController, PositionControllerConfig
from attitude_controller import AttitudeController, AttitudeControllerConfig
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from px4_ctrl import PX4ControlPipeline
from px4_ctrl.config import get_robot_config


class HoverControlTest:
    """Test system for hover control with cascade controllers."""
    
    def __init__(
        self,
        robot_name: str = "x500",
        target_position: list = [0.0, 0.0, 1.0],
        target_yaw: float = 0.0,
        test_duration: float = 10.0,
        device: str = "cuda:0",
    ):
        """
        Initialize hover control test.
        
        Args:
            robot_name: Name of robot configuration
            target_position: Target hover position [x, y, z] in meters
            target_yaw: Target yaw angle in radians
            test_duration: Test duration in seconds
            device: Torch device
        """
        self.robot_name = robot_name
        self.target_position = torch.tensor(target_position, device=device)
        self.target_yaw = target_yaw
        self.test_duration = test_duration
        self.device = device
        
        # Get robot configuration
        self.robot_cfg = get_robot_config(robot_name)
        
        # Control loop frequency
        self.dt = 0.01  # 100 Hz
        
        # Initialize controllers
        self._init_controllers()
        
        # Data logging
        self.log_data = {
            'time': [],
            'position': [],
            'velocity': [],
            'attitude': [],
            'rates': [],
            'position_target': [],
            'attitude_target': [],
            'rate_target': [],
            'thrust': [],
            'torques': [],
        }
        
    def _init_controllers(self):
        """Initialize cascade controllers."""
        # Position controller (position/velocity -> thrust + attitude)
        pos_config = PositionControllerConfig(
            pos_p_gains=[1.2, 1.2, 1.5],
            vel_p_gains=[3.0, 3.0, 4.0],
            vel_i_gains=[0.5, 0.5, 0.6],
            vel_d_gains=[0.2, 0.2, 0.0],
            max_vel_horizontal=5.0,
            max_vel_up=3.0,
            max_vel_down=2.0,
            hover_thrust=self.robot_cfg.get_hover_thrust() / (self.robot_cfg.get_total_max_thrust()),
        )
        self.pos_controller = PositionController(
            num_envs=1,
            config=pos_config,
            device=self.device,
        )
        
        # Attitude controller (attitude -> rates)
        att_config = AttitudeControllerConfig(
            p_gains=[6.0, 6.0, 3.0],
            rate_limit=[3.0, 3.0, 1.5],
            yaw_weight=0.4,
        )
        self.att_controller = AttitudeController(
            num_envs=1,
            config=att_config,
            device=self.device,
        )
        
        # Rate controller (rates -> motor commands)
        self.rate_pipeline = PX4ControlPipeline.from_config(
            num_envs=1,
            dt=self.dt,
            robot_config_name=self.robot_name,
            device=self.device,
        )
        
        print("Controllers initialized:")
        print(f"  Position controller: P={pos_config.pos_p_gains}")
        print(f"  Velocity controller: P={pos_config.vel_p_gains}, I={pos_config.vel_i_gains}")
        print(f"  Attitude controller: P={att_config.p_gains}")
        print(f"  Rate controller: {self.robot_name} configuration")
        print(f"  Hover thrust: {pos_config.hover_thrust:.3f} (normalized)")
        
    def _setup_scene(self) -> InteractiveScene:
        """Setup Isaac Sim scene with X500 drone."""
        # Create scene configuration
        scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0)
        
        # Add ground plane
        cfg = sim_utils.GroundPlaneCfg()
        cfg.func("/World/defaultGroundPlane", cfg)
        
        # Add lighting
        cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
        cfg.func("/World/Light", cfg)
        
        # Load X500 articulation
        x500_cfg = ArticulationCfg(
            prim_path="/World/envs/env_.*/X500",
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Quadcopters/X500/x500.usd",
                activate_contact_sensors=True,
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.5),
                rot=(1.0, 0.0, 0.0, 0.0),  # w, x, y, z
            ),
            actuators={
                "quadcopter": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=0.0,
                    damping=0.0,
                ),
            },
        )
        
        scene_cfg.articulations = {"x500": x500_cfg}
        
        # Create scene
        scene = InteractiveScene(scene_cfg)
        
        return scene
        
    def run(self):
        """Run the hover control test."""
        print("\n" + "=" * 70)
        print("Starting Hover Control Test")
        print("=" * 70)
        print(f"Robot: {self.robot_name}")
        print(f"Target position: {self.target_position.cpu().numpy()}")
        print(f"Target yaw: {self.target_yaw:.2f} rad ({np.degrees(self.target_yaw):.1f}°)")
        print(f"Duration: {self.test_duration} seconds")
        print("=" * 70)
        
        # Setup simulation
        print("\nInitializing simulation...")
        sim = SimulationContext(
            stage_units_in_meters=1.0,
            physics_dt=self.dt,
            rendering_dt=self.dt,
            sim_params=None,
            backend="torch",
            device=self.device,
        )
        
        # Setup scene
        scene = self._setup_scene()
        
        # Reset
        sim.reset()
        scene.reset()
        
        # Get robot articulation
        robot = scene["x500"]
        
        print("Simulation initialized!")
        print(f"Control loop: {1/self.dt:.0f} Hz")
        print("\nStarting control loop...")
        
        # Main control loop
        num_steps = int(self.test_duration / self.dt)
        start_time = time.time()
        
        for step in range(num_steps):
            # Get current state from robot
            position = robot.data.root_pos_w[0, :]  # [3]
            velocity = robot.data.root_lin_vel_w[0, :]  # [3]
            quaternion = robot.data.root_quat_w[0, :]  # [w, x, y, z]
            ang_velocity = robot.data.root_ang_vel_b[0, :]  # [3] in body frame
            
            # Extract Euler angles from quaternion
            euler = euler_xyz_from_quat(quaternion.unsqueeze(0))[0]  # [roll, pitch, yaw]
            
            # Position controller
            thrust_normalized, attitude_target, vel_sp = self.pos_controller.compute(
                position=position.unsqueeze(0),
                velocity=velocity.unsqueeze(0),
                position_target=self.target_position.unsqueeze(0),
                velocity_target=torch.zeros(1, 3, device=self.device),
                yaw=euler[2].unsqueeze(0),
                yaw_target=torch.tensor([self.target_yaw], device=self.device),
                dt=self.dt,
            )
            
            # Attitude controller
            rate_target = self.att_controller.compute(
                attitude_current=euler.unsqueeze(0),
                attitude_target=attitude_target,
                yaw_rate_feedforward=None,
            )
            
            # Rate controller
            thrust_newtons = thrust_normalized * self.robot_cfg.get_total_max_thrust()
            forces, torques = self.rate_pipeline.compute(
                desired_rates=rate_target,
                current_rates=ang_velocity.unsqueeze(0),
                angular_accel=None,  # Computed internally
                desired_thrust=thrust_newtons,
            )
            
            # Apply forces and torques to robot
            robot.set_external_force_and_torque(
                forces=forces[:, 2:3],  # Only Z force (thrust)
                torques=torques,
                body_ids=torch.zeros(1, dtype=torch.int32, device=self.device),
            )
            
            # Step simulation
            sim.step()
            
            # Log data every 10 steps
            if step % 10 == 0:
                self.log_data['time'].append(step * self.dt)
                self.log_data['position'].append(position.cpu().numpy())
                self.log_data['velocity'].append(velocity.cpu().numpy())
                self.log_data['attitude'].append(euler.cpu().numpy())
                self.log_data['rates'].append(ang_velocity.cpu().numpy())
                self.log_data['position_target'].append(self.target_position.cpu().numpy())
                self.log_data['attitude_target'].append(attitude_target[0].cpu().numpy())
                self.log_data['rate_target'].append(rate_target[0].cpu().numpy())
                self.log_data['thrust'].append(thrust_newtons[0].item())
                self.log_data['torques'].append(torques[0].cpu().numpy())
            
            # Progress print every 1 second
            if step % int(1.0 / self.dt) == 0:
                pos_error = torch.norm(position - self.target_position).item()
                print(f"  t={step*self.dt:.1f}s: pos_error={pos_error:.3f}m, "
                      f"pos=[{position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f}]")
        
        elapsed = time.time() - start_time
        print(f"\nTest completed in {elapsed:.2f} seconds")
        print(f"Average loop time: {elapsed/num_steps*1000:.2f} ms")
        
        # Cleanup
        simulation_app.close()
        
        # Generate plots
        self._plot_results()
        
    def _plot_results(self):
        """Generate performance plots."""
        print("\nGenerating plots...")
        
        # Convert lists to arrays
        time_arr = np.array(self.log_data['time'])
        pos = np.array(self.log_data['position'])
        vel = np.array(self.log_data['velocity'])
        att = np.array(self.log_data['attitude'])
        rates = np.array(self.log_data['rates'])
        pos_target = np.array(self.log_data['position_target'])
        att_target = np.array(self.log_data['attitude_target'])
        rate_target = np.array(self.log_data['rate_target'])
        thrust = np.array(self.log_data['thrust'])
        torques = np.array(self.log_data['torques'])
        
        # Create figure
        fig, axes = plt.subplots(4, 2, figsize=(15, 12))
        fig.suptitle(f'Hover Control Test - {self.robot_name.upper()}', fontsize=16, fontweight='bold')
        
        # Position tracking
        ax = axes[0, 0]
        ax.plot(time_arr, pos[:, 0], 'r-', label='X')
        ax.plot(time_arr, pos[:, 1], 'g-', label='Y')
        ax.plot(time_arr, pos[:, 2], 'b-', label='Z')
        ax.plot(time_arr, pos_target[:, 0], 'r--', alpha=0.5)
        ax.plot(time_arr, pos_target[:, 1], 'g--', alpha=0.5)
        ax.plot(time_arr, pos_target[:, 2], 'b--', alpha=0.5)
        ax.set_ylabel('Position [m]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Position Tracking')
        
        # Velocity
        ax = axes[0, 1]
        ax.plot(time_arr, vel[:, 0], 'r-', label='Vx')
        ax.plot(time_arr, vel[:, 1], 'g-', label='Vy')
        ax.plot(time_arr, vel[:, 2], 'b-', label='Vz')
        ax.set_ylabel('Velocity [m/s]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Velocity')
        
        # Attitude
        ax = axes[1, 0]
        ax.plot(time_arr, np.degrees(att[:, 0]), 'r-', label='Roll')
        ax.plot(time_arr, np.degrees(att[:, 1]), 'g-', label='Pitch')
        ax.plot(time_arr, np.degrees(att[:, 2]), 'b-', label='Yaw')
        ax.plot(time_arr, np.degrees(att_target[:, 0]), 'r--', alpha=0.5)
        ax.plot(time_arr, np.degrees(att_target[:, 1]), 'g--', alpha=0.5)
        ax.plot(time_arr, np.degrees(att_target[:, 2]), 'b--', alpha=0.5)
        ax.set_ylabel('Angle [deg]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Attitude')
        
        # Angular rates
        ax = axes[1, 1]
        ax.plot(time_arr, rates[:, 0], 'r-', label='Roll rate')
        ax.plot(time_arr, rates[:, 1], 'g-', label='Pitch rate')
        ax.plot(time_arr, rates[:, 2], 'b-', label='Yaw rate')
        ax.plot(time_arr, rate_target[:, 0], 'r--', alpha=0.5)
        ax.plot(time_arr, rate_target[:, 1], 'g--', alpha=0.5)
        ax.plot(time_arr, rate_target[:, 2], 'b--', alpha=0.5)
        ax.set_ylabel('Rate [rad/s]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Angular Rates')
        
        # Position error
        ax = axes[2, 0]
        pos_error = np.linalg.norm(pos - pos_target, axis=1)
        ax.plot(time_arr, pos_error * 100, 'k-', linewidth=2)
        ax.set_ylabel('Position Error [cm]')
        ax.set_xlabel('Time [s]')
        ax.grid(True, alpha=0.3)
        ax.set_title('Position Error')
        ax.axhline(y=5, color='r', linestyle='--', alpha=0.5, label='5cm threshold')
        ax.legend()
        
        # Thrust
        ax = axes[2, 1]
        ax.plot(time_arr, thrust, 'k-', linewidth=2)
        ax.axhline(y=self.robot_cfg.get_hover_thrust(), color='r', linestyle='--', 
                   alpha=0.5, label='Hover thrust')
        ax.set_ylabel('Thrust [N]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Total Thrust')
        
        # Torques
        ax = axes[3, 0]
        ax.plot(time_arr, torques[:, 0], 'r-', label='Roll torque')
        ax.plot(time_arr, torques[:, 1], 'g-', label='Pitch torque')
        ax.plot(time_arr, torques[:, 2], 'b-', label='Yaw torque')
        ax.set_ylabel('Torque [Nm]')
        ax.set_xlabel('Time [s]')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title('Control Torques')
        
        # Statistics
        ax = axes[3, 1]
        ax.axis('off')
        
        # Compute statistics
        settling_time = self._compute_settling_time(pos_error, threshold=0.05)
        steady_state_error = np.mean(pos_error[-int(1.0/self.dt/10):]) * 100
        max_error = np.max(pos_error) * 100
        
        stats_text = f"""
        Performance Statistics:
        ────────────────────────
        Settling time (5cm): {settling_time:.2f} s
        Steady-state error: {steady_state_error:.2f} cm
        Max position error: {max_error:.2f} cm
        
        Final position:
          X: {pos[-1, 0]:.3f} m
          Y: {pos[-1, 1]:.3f} m
          Z: {pos[-1, 2]:.3f} m
        
        Target position:
          X: {self.target_position[0]:.3f} m
          Y: {self.target_position[1]:.3f} m
          Z: {self.target_position[2]:.3f} m
        """
        ax.text(0.1, 0.5, stats_text, fontsize=10, fontfamily='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        
        # Save plot
        output_dir = Path(__file__).parent / "test_results"
        output_dir.mkdir(exist_ok=True)
        filename = output_dir / f"hover_control_{self.robot_name}_{int(time.time())}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {filename}")
        
        plt.close()
        
    def _compute_settling_time(self, error: np.ndarray, threshold: float) -> float:
        """Compute settling time (time to reach and stay within threshold)."""
        for i, err in enumerate(error):
            if np.all(error[i:] < threshold):
                return i * self.dt
        return self.test_duration


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test hover control with PX4-style cascade controller")
    parser.add_argument("--robot", type=str, default="x500", help="Robot configuration name")
    parser.add_argument("--x", type=float, default=0.0, help="Target X position [m]")
    parser.add_argument("--y", type=float, default=0.0, help="Target Y position [m]")
    parser.add_argument("--z", type=float, default=1.5, help="Target Z position [m]")
    parser.add_argument("--yaw", type=float, default=0.0, help="Target yaw angle [deg]")
    parser.add_argument("--duration", type=float, default=15.0, help="Test duration [s]")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device")
    
    args = parser.parse_args()
    
    # Create test
    test = HoverControlTest(
        robot_name=args.robot,
        target_position=[args.x, args.y, args.z],
        target_yaw=np.radians(args.yaw),
        test_duration=args.duration,
        device=args.device,
    )
    
    # Run test
    test.run()


if __name__ == "__main__":
    main()
