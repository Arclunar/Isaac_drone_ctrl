"""
Simplified hover control test without Isaac Sim.

This script tests the cascade controllers with a simple dynamics model,
allowing quick verification of controller logic without full simulation.

Usage:
    python dynamics/px4_ctrl/high_level_control/test_hover_simple.py
"""

import sys
import os
# Add parent directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, '../../..'))  # isaac_drone_ctrl root
sys.path.insert(0, os.path.join(current_dir, '..'))  # px4_ctrl folder

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from position_controller import PositionController, PositionControllerConfig
from attitude_controller import AttitudeController, AttitudeControllerConfig

# Import px4_ctrl modules
import dynamics.px4_ctrl as px4_ctrl_module
from dynamics.px4_ctrl.px4_control_pipeline import PX4ControlPipeline
from dynamics.px4_ctrl.config.robot_config.quad_config import get_robot_config


class SimpleDroneModel:
    """Simple 6-DOF drone dynamics for testing."""
    
    def __init__(self, robot_cfg, device="cuda"):
        self.device = device
        self.mass = robot_cfg.mass
        self.inertia = torch.tensor(robot_cfg.inertia, device=device)
        self.gravity = 9.81
        
        # State: [x, y, z, vx, vy, vz, roll, pitch, yaw, wx, wy, wz]
        self.state = torch.zeros(12, device=device)
        self.state[2] = 0.0  # Start on ground
        
    def step(self, thrust_z: float, torques: torch.Tensor, dt: float):
        """
        Update dynamics with simple integration.
        
        Args:
            thrust_z: Thrust in Z direction (body frame) [N]
            torques: Control torques [3] (Nm)
            dt: Time step
        """
        # Extract state
        pos = self.state[0:3]
        vel = self.state[3:6]
        euler = self.state[6:9]
        omega = self.state[9:12]
        
        # Compute rotation matrix from body to world
        roll, pitch, yaw = euler[0], euler[1], euler[2]
        cr, sr = torch.cos(roll), torch.sin(roll)
        cp, sp = torch.cos(pitch), torch.sin(pitch)
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        
        # Rotation matrix (body to world)
        R = torch.zeros(3, 3, device=self.device)
        R[0, 0] = cy * cp
        R[0, 1] = cy * sp * sr - sy * cr
        R[0, 2] = cy * sp * cr + sy * sr
        R[1, 0] = sy * cp
        R[1, 1] = sy * sp * sr + cy * cr
        R[1, 2] = sy * sp * cr - cy * sr
        R[2, 0] = -sp
        R[2, 1] = cp * sr
        R[2, 2] = cp * cr
        
        # Force in world frame
        thrust_body = torch.tensor([0.0, 0.0, thrust_z], device=self.device)
        thrust_world = R @ thrust_body
        gravity_force = torch.tensor([0.0, 0.0, -self.mass * self.gravity], device=self.device)
        
        # Linear acceleration
        accel = (thrust_world + gravity_force) / self.mass
        
        # Angular acceleration
        angular_accel = torques / self.inertia
        
        # Integrate (simple Euler)
        vel = vel + accel * dt
        pos = pos + vel * dt
        omega = omega + angular_accel * dt
        euler = euler + omega * dt
        
        # Wrap angles
        euler[0] = self._wrap_angle(euler[0])  # roll
        euler[1] = self._wrap_angle(euler[1])  # pitch
        euler[2] = self._wrap_angle(euler[2])  # yaw
        
        # Update state
        self.state = torch.cat([pos, vel, euler, omega])
        
        # Prevent falling through ground
        if self.state[2] < 0:
            self.state[2] = 0.0
            self.state[5] = 0.0  # Zero Z velocity
        
    def _wrap_angle(self, angle):
        """Wrap angle to [-pi, pi]."""
        return torch.atan2(torch.sin(angle), torch.cos(angle))
    
    def get_state(self):
        """Return current state."""
        return {
            'position': self.state[0:3],
            'velocity': self.state[3:6],
            'euler': self.state[6:9],
            'omega': self.state[9:12],
        }


def test_hover(
    robot_name="x500",
    target_pos=[0.0, 0.0, 1.5],
    target_yaw=0.0,
    duration=15.0,
    device="cuda"
):
    """
    Test hover control with simple dynamics.
    
    Args:
        robot_name: Robot configuration name
        target_pos: Target position [x, y, z]
        target_yaw: Target yaw angle [rad]
        duration: Test duration [s]
        device: Torch device
    """
    print("=" * 70)
    print("Simple Hover Control Test (No Isaac Sim)")
    print("=" * 70)
    print(f"Robot: {robot_name}")
    print(f"Target: {target_pos}, yaw={np.degrees(target_yaw):.1f}°")
    print(f"Duration: {duration}s")
    print()
    
    # Get robot configuration
    robot_cfg = get_robot_config(robot_name)
    dt = 0.01  # 100 Hz
    
    # Create dynamics model
    drone = SimpleDroneModel(robot_cfg, device=device)
    
    # Create controllers
    pos_config = PositionControllerConfig(
        pos_p_gains=[0.5, 0.5, 0.8],  # Reduce position gains for stability
        vel_p_gains=[1.5, 1.5, 2.5],  # Reduce velocity gains
        vel_i_gains=[0.2, 0.2, 0.3],  # Reduce integral gains
        vel_d_gains=[0.05, 0.05, 0.0],  # Reduce derivative gains
        hover_thrust=robot_cfg.get_hover_thrust() / robot_cfg.get_total_max_thrust(),
        max_vel_horizontal=2.0,  # Limit velocities
        max_vel_up=1.5,
        max_vel_down=1.0,
        max_tilt=0.4,  # Limit tilt to ~23 degrees
    )
    pos_controller = PositionController(1, pos_config, device=device)
    
    att_config = AttitudeControllerConfig(
        p_gains=[6.0, 6.0, 3.0],
        rate_limit=[3.0, 3.0, 1.5],
    )
    att_controller = AttitudeController(1, att_config, device=device)
    
    rate_pipeline = PX4ControlPipeline.from_config(
        num_envs=1, dt=dt, robot_config_name=robot_name, device=device
    )
    
    print("Controllers initialized")
    print(f"  Hover thrust: {pos_config.hover_thrust:.3f} (normalized)")
    print(f"  Hover thrust: {robot_cfg.get_hover_thrust():.2f} N")
    print()
    
    # Target tensors
    target_position = torch.tensor(target_pos, device=device)
    target_yaw_tensor = torch.tensor([target_yaw], device=device)
    
    # Data logging
    log = {
        'time': [],
        'position': [],
        'velocity': [],
        'euler': [],
        'omega': [],
        'thrust': [],
        'torques': [],
        'pos_error': [],
    }
    
    # Main loop
    num_steps = int(duration / dt)
    for step in range(num_steps):
        # Get current state
        state = drone.get_state()
        position = state['position'].unsqueeze(0)
        velocity = state['velocity'].unsqueeze(0)
        euler = state['euler'].unsqueeze(0)
        omega = state['omega'].unsqueeze(0)
        
        # Position controller
        thrust_norm, att_target, _ = pos_controller.compute(
            position=position,
            velocity=velocity,
            position_target=target_position.unsqueeze(0),
            velocity_target=torch.zeros(1, 3, device=device),
            yaw=euler[0, 2].unsqueeze(0),
            yaw_target=target_yaw_tensor,
            dt=dt,
        )
        
        # Attitude controller
        rate_target = att_controller.compute(
            attitude_current=euler,
            attitude_target=att_target,
        )
        
        # Rate controller
        thrust_N = thrust_norm * robot_cfg.get_total_max_thrust()
        forces, torques = rate_pipeline.compute(
            desired_rates=rate_target,
            current_rates=omega,
            angular_accel=None,
            desired_thrust=thrust_N,
        )
        
        # Apply to dynamics (use total thrust magnitude, not just Z component)
        drone.step(thrust_N[0].item(), torques[0], dt)
        
        # Log data every 10 steps
        if step % 10 == 0:
            log['time'].append(step * dt)
            log['position'].append(state['position'].cpu().numpy())
            log['velocity'].append(state['velocity'].cpu().numpy())
            log['euler'].append(state['euler'].cpu().numpy())
            log['omega'].append(state['omega'].cpu().numpy())
            log['thrust'].append(thrust_N[0].item())
            log['torques'].append(torques[0].cpu().numpy())
            pos_err = torch.norm(state['position'] - target_position).item()
            log['pos_error'].append(pos_err)
        
        # Print progress
        if step % int(1.0 / dt) == 0:
            pos = state['position']
            pos_err = torch.norm(pos - target_position).item()
            print(f"  t={step*dt:4.1f}s: error={pos_err:6.3f}m, " +
                  f"pos=[{pos[0]:5.2f}, {pos[1]:5.2f}, {pos[2]:5.2f}]")
    
    print("\nTest completed!")
    
    # Plot results
    plot_results(log, target_position.cpu().numpy(), robot_name)
    
    return log


def plot_results(log, target_pos, robot_name):
    """Generate plots."""
    print("\nGenerating plots...")
    
    time = np.array(log['time'])
    pos = np.array(log['position'])
    vel = np.array(log['velocity'])
    euler = np.array(log['euler'])
    omega = np.array(log['omega'])
    thrust = np.array(log['thrust'])
    torques = np.array(log['torques'])
    pos_error = np.array(log['pos_error'])
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f'Hover Control Test - {robot_name.upper()} (Simple Dynamics)', 
                 fontsize=14, fontweight='bold')
    
    # Position
    ax = axes[0, 0]
    ax.plot(time, pos[:, 0], 'r-', label='X', linewidth=2)
    ax.plot(time, pos[:, 1], 'g-', label='Y', linewidth=2)
    ax.plot(time, pos[:, 2], 'b-', label='Z', linewidth=2)
    ax.axhline(target_pos[0], color='r', linestyle='--', alpha=0.5)
    ax.axhline(target_pos[1], color='g', linestyle='--', alpha=0.5)
    ax.axhline(target_pos[2], color='b', linestyle='--', alpha=0.5)
    ax.set_ylabel('Position [m]')
    ax.set_xlabel('Time [s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Position Tracking')
    
    # Velocity
    ax = axes[0, 1]
    ax.plot(time, vel[:, 0], 'r-', label='Vx')
    ax.plot(time, vel[:, 1], 'g-', label='Vy')
    ax.plot(time, vel[:, 2], 'b-', label='Vz')
    ax.set_ylabel('Velocity [m/s]')
    ax.set_xlabel('Time [s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Velocity')
    
    # Attitude
    ax = axes[1, 0]
    ax.plot(time, np.degrees(euler[:, 0]), 'r-', label='Roll')
    ax.plot(time, np.degrees(euler[:, 1]), 'g-', label='Pitch')
    ax.plot(time, np.degrees(euler[:, 2]), 'b-', label='Yaw')
    ax.set_ylabel('Angle [deg]')
    ax.set_xlabel('Time [s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Attitude')
    
    # Angular rates
    ax = axes[1, 1]
    ax.plot(time, omega[:, 0], 'r-', label='Roll rate')
    ax.plot(time, omega[:, 1], 'g-', label='Pitch rate')
    ax.plot(time, omega[:, 2], 'b-', label='Yaw rate')
    ax.set_ylabel('Rate [rad/s]')
    ax.set_xlabel('Time [s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Angular Rates')
    
    # Position error
    ax = axes[2, 0]
    ax.plot(time, pos_error * 100, 'k-', linewidth=2)
    ax.axhline(5, color='r', linestyle='--', alpha=0.5, label='5cm threshold')
    ax.set_ylabel('Position Error [cm]')
    ax.set_xlabel('Time [s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Position Error')
    
    # Thrust and torques
    ax = axes[2, 1]
    ax.plot(time, thrust, 'k-', linewidth=2, label='Thrust')
    ax.set_ylabel('Thrust [N]', color='k')
    ax.tick_params(axis='y', labelcolor='k')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')
    
    ax2 = ax.twinx()
    ax2.plot(time, torques[:, 0], 'r-', alpha=0.7, label='Roll')
    ax2.plot(time, torques[:, 1], 'g-', alpha=0.7, label='Pitch')
    ax2.plot(time, torques[:, 2], 'b-', alpha=0.7, label='Yaw')
    ax2.set_ylabel('Torque [Nm]')
    ax2.legend(loc='upper right')
    ax.set_title('Thrust and Torques')
    ax.set_xlabel('Time [s]')
    
    plt.tight_layout()
    
    # Save
    output_dir = Path(__file__).parent / "test_results"
    output_dir.mkdir(exist_ok=True)
    filename = output_dir / f"hover_simple_{robot_name}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {filename}")
    
    # Statistics
    settling_idx = np.where(pos_error < 0.05)[0]
    if len(settling_idx) > 0:
        settling_time = time[settling_idx[0]]
    else:
        settling_time = time[-1]
    
    steady_error = np.mean(pos_error[-100:]) * 100
    max_error = np.max(pos_error) * 100
    
    print(f"\nPerformance Statistics:")
    print(f"  Settling time (5cm): {settling_time:.2f} s")
    print(f"  Steady-state error: {steady_error:.2f} cm")
    print(f"  Maximum error: {max_error:.2f} cm")
    print(f"  Final position: [{pos[-1, 0]:.3f}, {pos[-1, 1]:.3f}, {pos[-1, 2]:.3f}]")
    print(f"  Target position: [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", type=str, default="x500")
    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--z", type=float, default=1.5)
    parser.add_argument("--yaw", type=float, default=0.0, help="degrees")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    test_hover(
        robot_name=args.robot,
        target_pos=[args.x, args.y, args.z],
        target_yaw=np.radians(args.yaw),
        duration=args.duration,
        device=args.device,
    )
