"""
Example demonstrating the PX4-style control pipeline with configuration files.

This example shows how to use the configuration system to create control pipelines,
including the new angular acceleration filtering feature.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from px4_ctrl import PX4ControlPipeline, PX4ControlAllocation
from px4_ctrl.config import get_robot_config, get_control_config


def main():
    """Demonstrate PX4 control pipeline with config files."""
    
    # Configuration
    num_envs = 4
    dt = 0.01  # 100 Hz control rate
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 70)
    print("PX4 Control Pipeline - Configuration File Demo")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Environments: {num_envs}")
    print(f"Control rate: {1/dt} Hz\n")
    
    # Example 1: Load configuration from files
    print("=" * 70)
    print("Example 1: Generic Quad from Config Files")
    print("=" * 70)
    
    # Get robot configuration
    robot_cfg = get_robot_config("generic_quad")
    print(f"\nRobot Configuration:")
    print(f"  Name: {robot_cfg.name}")
    print(f"  Mass: {robot_cfg.mass} kg")
    print(f"  Arm length: {robot_cfg.arm_length} m")
    print(f"  Inertia: {robot_cfg.inertia} kg*m^2")
    print(f"  Max thrust per motor: {robot_cfg.max_thrust_per_motor} N")
    print(f"  Total max thrust: {robot_cfg.get_total_max_thrust()} N")
    print(f"  Hover thrust: {robot_cfg.get_hover_thrust():.2f} N")
    
    # Get control configuration
    control_cfg = get_control_config("generic_quad")
    print(f"\nControl Configuration:")
    print(f"  P gains: {control_cfg.rate_controller.p_gains}")
    print(f"  I gains: {control_cfg.rate_controller.i_gains}")
    print(f"  D gains: {control_cfg.rate_controller.d_gains}")
    print(f"  Motor model: {'Enabled' if control_cfg.motor_model.use_motor_model else 'Disabled'}")
    print(f"  Integration: {control_cfg.motor_model.integration_scheme}")
    if hasattr(control_cfg, 'angular_accel_filter'):
        print(f"  Angular accel filter: {'Enabled' if control_cfg.angular_accel_filter.enabled else 'Disabled'}")
        if control_cfg.angular_accel_filter.enabled:
            print(f"    Cutoff freq: {control_cfg.angular_accel_filter.cutoff_freq_hz} Hz")
    
    # Create pipeline using from_config
    pipeline = PX4ControlPipeline.from_config(
        num_envs=num_envs,
        dt=dt,
        robot_config_name="generic_quad",
        device=device,
    )
    
    # Test with rate commands
    desired_rates = torch.tensor([
        [0.5, 0.0, 0.0],  # Roll
        [0.0, 0.5, 0.0],  # Pitch
        [0.0, 0.0, 0.5],  # Yaw
        [0.2, 0.2, 0.1],  # Combined
    ], device=device)
    
    current_rates = torch.zeros(num_envs, 3, device=device)
    desired_thrust = torch.ones(num_envs, device=device) * robot_cfg.get_hover_thrust()
    
    # Note: angular_accel is now optional! Will be computed internally if filter is enabled
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=None,  # Computed internally with filtering
        desired_thrust=desired_thrust,
    )
    
    print("\nControl Output:")
    print(f"  Torques (Nm):\n{torques}")
    print(f"  Forces (N):\n{forces}")
    
    # Show debug info with angular acceleration
    debug = pipeline.get_debug_info()
    if 'angular_accel_filtered' in debug:
        print(f"\nAngular Acceleration (filtered):")
        print(f"{debug['angular_accel_filtered']}")
    
    # Example 2: Crazyflie from config
    print("\n" + "=" * 70)
    print("Example 2: Crazyflie from Config Files")
    print("=" * 70)
    
    cf_robot_cfg = get_robot_config("crazyflie")
    print(f"\nCrazyflie Configuration:")
    print(f"  Mass: {cf_robot_cfg.mass * 1000:.1f} g")
    print(f"  Arm length: {cf_robot_cfg.arm_length * 1000:.1f} mm")
    print(f"  Max thrust: {cf_robot_cfg.get_total_max_thrust():.3f} N")
    print(f"  Hover thrust: {cf_robot_cfg.get_hover_thrust():.3f} N")
    
    cf_pipeline = PX4ControlPipeline.from_config(
        num_envs=2,
        dt=dt,
        robot_config_name="crazyflie",
        device=device,
    )
    
    cf_desired_rates = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.5],
    ], device=device)
    
    cf_forces, cf_torques = cf_pipeline.compute(
        desired_rates=cf_desired_rates,
        current_rates=torch.zeros(2, 3, device=device),
        angular_accel=None,  # Computed internally
        desired_thrust=torch.ones(2, device=device) * cf_robot_cfg.get_hover_thrust(),
    )
    
    print("\nCrazyflie Output:")
    print(f"  Torques (Nm):\n{cf_torques}")
    print(f"  Forces (N):\n{cf_forces}")
    
    # Example 3: Racing drone
    print("\n" + "=" * 70)
    print("Example 3: Racing Drone from Config Files")
    print("=" * 70)
    
    racing_robot_cfg = get_robot_config("racing")
    racing_pipeline = PX4ControlPipeline.from_config(
        num_envs=1,
        dt=dt,
        robot_config_name="racing",
        device=device,
    )
    
    print(f"\nRacing Drone Configuration:")
    print(f"  Mass: {racing_robot_cfg.mass} kg")
    print(f"  Arm length: {racing_robot_cfg.arm_length * 1000:.0f} mm")
    print(f"  Max thrust: {racing_robot_cfg.get_total_max_thrust():.1f} N")
    print(f"  Thrust-to-weight: {racing_robot_cfg.get_total_max_thrust() / (racing_robot_cfg.mass * 9.81):.1f}:1")
    
    # Example 4: Angular Acceleration Filtering Demo
    print("\n" + "=" * 70)
    print("Example 4: Angular Acceleration Filtering")
    print("=" * 70)
    
    print("\nDemonstrating internal angular acceleration calculation...")
    
    # Create pipeline with explicit filter configuration
    filter_pipeline = PX4ControlPipeline(
        num_envs=1,
        dt=dt,
        rate_controller_config={
            'p_gains': [0.15, 0.15, 0.30],
            'i_gains': [0.20, 0.20, 0.10],
            'd_gains': [0.003, 0.003, 0.001],
            'i_limits': [0.3, 0.3, 0.4],
        },
        allocation_config={
            'rotor_config': PX4ControlAllocation.create_quad_x_config(arm_length=0.17),
            'thrust_normalization': 20.0,
        },
        motor_config={'use_motor_model': False},
        angular_accel_filter_config={
            'enabled': True,
            'cutoff_freq_hz': 50.0,
            'sample_rate_hz': 1.0 / dt,
        },
        device=device,
    )
    
    print(f"  Filter enabled: Yes")
    print(f"  Cutoff frequency: 50 Hz (standard PX4)")
    print(f"  Sample rate: {1.0/dt:.0f} Hz")
    
    # Simulate with changing rates to show filtering
    current_rate = torch.zeros(1, 3, device=device)
    print(f"\n  Simulating with noisy rate measurements:")
    
    for i in range(5):
        # Add some noise to simulate sensor data
        noisy_rate = current_rate + torch.randn(1, 3, device=device) * 0.05
        
        forces, torques = filter_pipeline.compute(
            desired_rates=torch.tensor([[0.5, 0.0, 0.0]], device=device),
            current_rates=noisy_rate,
            angular_accel=None,  # Computed and filtered internally
            desired_thrust=torch.tensor([10.0], device=device),
        )
        
        debug = filter_pipeline.get_debug_info()
        if i == 0 or i == 4:
            print(f"    Step {i}: raw_accel={debug['angular_accel_raw'][0,0]:.2f}, " +
                  f"filtered={debug['angular_accel_filtered'][0,0]:.2f} rad/s²")
        
        current_rate += torch.randn(1, 3, device=device) * 0.01
    
    print(f"\n  ✓ Filter smooths noisy angular acceleration for D-term")
    
    # Example 5: Compare all configurations
    print("\n" + "=" * 70)
    print("Example 5: Configuration Comparison")
    print("=" * 70)
    
    configs_to_compare = ["generic_quad", "crazyflie", "racing", "large_quad", "x500"]
    
    print("\n{:<15} {:>10} {:>12} {:>12} {:>12}".format(
        "Config", "Mass (kg)", "Arm (mm)", "Max Thrust", "T/W Ratio"
    ))
    print("-" * 70)
    
    for config_name in configs_to_compare:
        cfg = get_robot_config(config_name)
        tw_ratio = cfg.get_total_max_thrust() / (cfg.mass * 9.81)
        print("{:<15} {:>10.3f} {:>12.1f} {:>12.2f} {:>12.2f}".format(
            cfg.name,
            cfg.mass,
            cfg.arm_length * 1000,
            cfg.get_total_max_thrust(),
            tw_ratio,
        ))
    
    # Example 6: Compare actual vs estimated angular acceleration
    print("\n" + "=" * 70)
    print("Example 6: Actual vs Estimated Angular Acceleration")
    print("=" * 70)
    
    sim_pipeline = PX4ControlPipeline.from_config(
        num_envs=1,
        dt=dt,
        robot_config_name="generic_quad",
        device=device,
    )
    
    sim_robot_cfg = get_robot_config("generic_quad")
    
    num_steps = 100
    desired_rate = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    current_rate = torch.zeros(1, 3, device=device)
    inertia_tensor = torch.tensor(sim_robot_cfg.inertia, device=device)
    
    print(f"\nSimulating step response for {num_steps} steps...")
    print(f"Target rate: {desired_rate[0].cpu().numpy()} rad/s")
    print(f"Angular accel filtering: Enabled (automatic from config)")
    print(f"\nComparing:")
    print(f"  - Actual: computed from dynamics (torque / inertia)")
    print(f"  - Estimated: pipeline's filtered angular acceleration")
    print(f"\n{'Step':<6} {'Rate':<10} {'Actual α':<12} {'Est α':<12} {'α Error':<12}")
    print("-" * 60)
    
    for step in range(num_steps):
        forces, torques = sim_pipeline.compute(
            desired_rates=desired_rate,
            current_rates=current_rate,
            angular_accel=None,  # Computed internally with filtering
            desired_thrust=torch.tensor([sim_robot_cfg.get_hover_thrust()], device=device),
        )
        
        # Compute actual angular acceleration from dynamics
        actual_angular_accel = torques / inertia_tensor.unsqueeze(0)
        current_rate += actual_angular_accel * dt
        
        # Get estimated angular acceleration from pipeline
        debug = sim_pipeline.get_debug_info()
        estimated_angular_accel = debug['angular_accel_filtered']
        
        if step % 20 == 0 or step == num_steps - 1:
            actual_alpha = actual_angular_accel[0, 0].item()
            estimated_alpha = estimated_angular_accel[0, 0].item()
            alpha_error = abs(actual_alpha - estimated_alpha)
            rate_val = current_rate[0, 0].item()
            
            print(f"{step:<6} {rate_val:<10.4f} {actual_alpha:<12.4f} {estimated_alpha:<12.4f} {alpha_error:<12.4f}")
    
    print("\n" + "=" * 70)
    print("All examples completed successfully!")
    print("\nConfiguration files make it easy to:")
    print("  ✓ Define robot parameters in one place")
    print("  ✓ Automatically compute control gains")
    print("  ✓ Share configurations between simulations")
    print("  ✓ Enable easy sim2real transfer")
    print("\nNew features:")
    print("  ✓ Angular acceleration filtering (PX4-style)")
    print("  ✓ Automatic D-term computation from filtered angular acceleration")
    print("  ✓ Configurable cutoff frequency per robot type")
    print("=" * 70)


if __name__ == "__main__":
    main()
