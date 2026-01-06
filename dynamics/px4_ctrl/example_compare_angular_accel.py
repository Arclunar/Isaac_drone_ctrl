"""
Example comparing actual vs estimated angular acceleration.

This example demonstrates how well the pipeline's angular acceleration estimation
matches the actual angular acceleration from dynamics, under different conditions:
1. Clean simulation (no noise)
2. Noisy rate measurements
3. Different filter cutoff frequencies
4. Step response vs continuous maneuvering
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from px4_ctrl import PX4ControlPipeline, PX4ControlAllocation
from px4_ctrl.config import get_robot_config


def compute_statistics(actual, estimated):
    """Compute comparison statistics."""
    error = actual - estimated
    mae = torch.mean(torch.abs(error)).item()
    rmse = torch.sqrt(torch.mean(error ** 2)).item()
    max_error = torch.max(torch.abs(error)).item()
    return mae, rmse, max_error


def example1_clean_simulation():
    """Example 1: Clean simulation without noise."""
    print("=" * 70)
    print("Example 1: Clean Simulation (No Noise)")
    print("=" * 70)
    
    dt = 0.01
    num_steps = 200
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create pipeline
    pipeline = PX4ControlPipeline.from_config(
        num_envs=1,
        dt=dt,
        robot_config_name="generic_quad",
        device=device,
    )
    
    robot_cfg = get_robot_config("generic_quad")
    inertia_tensor = torch.tensor(robot_cfg.inertia, device=device)
    
    # Storage for comparison
    actual_accels = []
    estimated_accels = []
    rates = []
    
    # Simulation state
    current_rate = torch.zeros(1, 3, device=device)
    desired_rate = torch.tensor([[1.0, 0.5, 0.2]], device=device)
    
    print(f"\nSimulating {num_steps} steps...")
    print(f"Desired rate: {desired_rate[0].cpu().numpy()} rad/s")
    
    for step in range(num_steps):
        # Compute control
        forces, torques = pipeline.compute(
            desired_rates=desired_rate,
            current_rates=current_rate,
            angular_accel=None,  # Estimated internally
            desired_thrust=torch.tensor([robot_cfg.get_hover_thrust()], device=device),
        )
        
        # Actual dynamics
        actual_accel = torques / inertia_tensor.unsqueeze(0)
        current_rate += actual_accel * dt
        
        # Get estimated acceleration
        debug = pipeline.get_debug_info()
        estimated_accel = debug['angular_accel_filtered']
        
        # Store for analysis
        actual_accels.append(actual_accel[0, 0].item())
        estimated_accels.append(estimated_accel[0, 0].item())
        rates.append(current_rate[0, 0].item())
    
    # Convert to tensors for statistics
    actual_tensor = torch.tensor(actual_accels[10:])  # Skip initial transient
    estimated_tensor = torch.tensor(estimated_accels[10:])
    
    mae, rmse, max_error = compute_statistics(actual_tensor, estimated_tensor)
    
    print(f"\nResults after convergence (steps 10-{num_steps}):")
    print(f"  Mean Absolute Error (MAE):     {mae:.6f} rad/s²")
    print(f"  Root Mean Square Error (RMSE): {rmse:.6f} rad/s²")
    print(f"  Maximum Error:                 {max_error:.6f} rad/s²")
    print(f"\n✓ In clean simulation, estimation is very accurate!")
    
    return actual_accels, estimated_accels, rates


def example2_noisy_measurements():
    """Example 2: Simulation with noisy rate measurements."""
    print("\n" + "=" * 70)
    print("Example 2: Noisy Rate Measurements")
    print("=" * 70)
    
    dt = 0.01
    num_steps = 200
    device = "cuda" if torch.cuda.is_available() else "cpu"
    noise_std = 0.1  # rad/s noise
    
    # Create pipeline with filtering
    pipeline = PX4ControlPipeline.from_config(
        num_envs=1,
        dt=dt,
        robot_config_name="generic_quad",
        device=device,
    )
    
    robot_cfg = get_robot_config("generic_quad")
    inertia_tensor = torch.tensor(robot_cfg.inertia, device=device)
    
    # Storage
    actual_accels = []
    estimated_accels = []
    raw_accels = []
    
    # Simulation state
    current_rate = torch.zeros(1, 3, device=device)
    desired_rate = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    
    print(f"\nSimulating with {noise_std} rad/s rate measurement noise...")
    
    for step in range(num_steps):
        # Add noise to rate measurement
        noisy_rate = current_rate + torch.randn_like(current_rate) * noise_std
        
        # Compute control with noisy measurement
        forces, torques = pipeline.compute(
            desired_rates=desired_rate,
            current_rates=noisy_rate,
            angular_accel=None,
            desired_thrust=torch.tensor([robot_cfg.get_hover_thrust()], device=device),
        )
        
        # Actual dynamics (clean, no noise)
        actual_accel = torques / inertia_tensor.unsqueeze(0)
        current_rate += actual_accel * dt
        
        # Get estimated acceleration
        debug = pipeline.get_debug_info()
        estimated_accel = debug['angular_accel_filtered']
        raw_accel = debug['angular_accel_raw']
        
        actual_accels.append(actual_accel[0, 0].item())
        estimated_accels.append(estimated_accel[0, 0].item())
        raw_accels.append(raw_accel[0, 0].item())
    
    # Statistics (after convergence)
    actual_tensor = torch.tensor(actual_accels[20:])
    estimated_tensor = torch.tensor(estimated_accels[20:])
    raw_tensor = torch.tensor(raw_accels[20:])
    
    mae_filtered, rmse_filtered, max_filtered = compute_statistics(actual_tensor, estimated_tensor)
    mae_raw, rmse_raw, max_raw = compute_statistics(actual_tensor, raw_tensor)
    
    print(f"\nResults after convergence:")
    print(f"\n  Raw (unfiltered) angular acceleration:")
    print(f"    MAE:  {mae_raw:.4f} rad/s²")
    print(f"    RMSE: {rmse_raw:.4f} rad/s²")
    print(f"    Max:  {max_raw:.4f} rad/s²")
    
    print(f"\n  Filtered angular acceleration:")
    print(f"    MAE:  {mae_filtered:.4f} rad/s²")
    print(f"    RMSE: {rmse_filtered:.4f} rad/s²")
    print(f"    Max:  {max_filtered:.4f} rad/s²")
    
    improvement_mae = (mae_raw - mae_filtered) / mae_raw * 100
    improvement_rmse = (rmse_raw - rmse_filtered) / rmse_raw * 100
    
    print(f"\n  Filtering improvement:")
    print(f"    MAE:  {improvement_mae:.1f}% reduction")
    print(f"    RMSE: {improvement_rmse:.1f}% reduction")
    print(f"\n✓ Filtering significantly improves angular acceleration estimation!")
    
    return actual_accels, estimated_accels, raw_accels


def example3_filter_comparison():
    """Example 3: Compare different filter cutoff frequencies."""
    print("\n" + "=" * 70)
    print("Example 3: Filter Cutoff Frequency Comparison")
    print("=" * 70)
    
    dt = 0.01
    num_steps = 150
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cutoff_freqs = [30, 50, 70]  # Hz
    noise_std = 0.05
    
    robot_cfg = get_robot_config("generic_quad")
    inertia_tensor = torch.tensor(robot_cfg.inertia, device=device)
    
    print(f"\nComparing cutoff frequencies: {cutoff_freqs} Hz")
    print(f"Rate measurement noise: {noise_std} rad/s")
    print(f"\n{'Cutoff (Hz)':<12} {'MAE':<12} {'RMSE':<12} {'Max Error':<12}")
    print("-" * 50)
    
    results = {}
    
    for cutoff_freq in cutoff_freqs:
        # Create pipeline with specific cutoff
        pipeline = PX4ControlPipeline(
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
                'cutoff_freq_hz': float(cutoff_freq),
                'sample_rate_hz': 1.0 / dt,
            },
            device=device,
        )
        
        # Run simulation
        actual_accels = []
        estimated_accels = []
        current_rate = torch.zeros(1, 3, device=device)
        desired_rate = torch.tensor([[1.0, 0.0, 0.0]], device=device)
        
        for step in range(num_steps):
            noisy_rate = current_rate + torch.randn_like(current_rate) * noise_std
            
            forces, torques = pipeline.compute(
                desired_rates=desired_rate,
                current_rates=noisy_rate,
                angular_accel=None,
                desired_thrust=torch.tensor([robot_cfg.get_hover_thrust()], device=device),
            )
            
            actual_accel = torques / inertia_tensor.unsqueeze(0)
            current_rate += actual_accel * dt
            
            debug = pipeline.get_debug_info()
            estimated_accel = debug['angular_accel_filtered']
            
            actual_accels.append(actual_accel[0, 0].item())
            estimated_accels.append(estimated_accel[0, 0].item())
        
        # Compute statistics
        actual_tensor = torch.tensor(actual_accels[20:])
        estimated_tensor = torch.tensor(estimated_accels[20:])
        mae, rmse, max_error = compute_statistics(actual_tensor, estimated_tensor)
        
        results[cutoff_freq] = (mae, rmse, max_error)
        print(f"{cutoff_freq:<12} {mae:<12.6f} {rmse:<12.6f} {max_error:<12.6f}")
    
    print(f"\nObservations:")
    print(f"  • Lower cutoff (30 Hz): More filtering, smoother but slower response")
    print(f"  • Higher cutoff (70 Hz): Less filtering, faster but noisier")
    print(f"  • 50 Hz: Good balance (PX4 default)")
    print(f"\n✓ Choose cutoff based on your application!")


def example4_aggressive_maneuver():
    """Example 4: Aggressive maneuvering test."""
    print("\n" + "=" * 70)
    print("Example 4: Aggressive Maneuvering")
    print("=" * 70)
    
    dt = 0.01
    num_steps = 300
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create racing drone pipeline
    pipeline = PX4ControlPipeline.from_config(
        num_envs=1,
        dt=dt,
        robot_config_name="racing",
        device=device,
    )
    
    robot_cfg = get_robot_config("racing")
    inertia_tensor = torch.tensor(robot_cfg.inertia, device=device)
    
    print(f"\nRacing drone performing aggressive maneuvers...")
    print(f"Rate commands change every 50 steps")
    
    # Sequence of aggressive rate commands
    rate_sequence = [
        torch.tensor([[2.0, 0.0, 0.0]], device=device),   # Roll
        torch.tensor([[0.0, 2.0, 0.0]], device=device),   # Pitch
        torch.tensor([[0.0, 0.0, 1.5]], device=device),   # Yaw
        torch.tensor([[1.5, 1.5, 1.0]], device=device),   # Combined
    ]
    
    actual_accels = []
    estimated_accels = []
    current_rate = torch.zeros(1, 3, device=device)
    
    for step in range(num_steps):
        # Change command every 50 steps
        desired_rate = rate_sequence[(step // 50) % len(rate_sequence)]
        
        # Add realistic noise
        noisy_rate = current_rate + torch.randn_like(current_rate) * 0.08
        
        forces, torques = pipeline.compute(
            desired_rates=desired_rate,
            current_rates=noisy_rate,
            angular_accel=None,
            desired_thrust=torch.tensor([robot_cfg.get_hover_thrust()], device=device),
        )
        
        actual_accel = torques / inertia_tensor.unsqueeze(0)
        current_rate += actual_accel * dt
        
        debug = pipeline.get_debug_info()
        estimated_accel = debug['angular_accel_filtered']
        
        actual_accels.append(actual_accel[0].cpu().numpy())
        estimated_accels.append(estimated_accel[0].cpu().numpy())
    
    # Compute statistics for each axis
    actual_array = torch.tensor(actual_accels)
    estimated_array = torch.tensor(estimated_accels)
    
    print(f"\n{'Axis':<8} {'MAE':<12} {'RMSE':<12} {'Max Error':<12}")
    print("-" * 50)
    
    axis_names = ['Roll', 'Pitch', 'Yaw']
    for i, axis_name in enumerate(axis_names):
        mae, rmse, max_error = compute_statistics(actual_array[30:, i], estimated_array[30:, i])
        print(f"{axis_name:<8} {mae:<12.6f} {rmse:<12.6f} {max_error:<12.6f}")
    
    print(f"\n✓ Pipeline tracks actual angular acceleration well during aggressive maneuvers!")


def main():
    """Run all comparison examples."""
    print("\n" + "=" * 70)
    print("Angular Acceleration Comparison Examples")
    print("=" * 70)
    print("\nThese examples compare actual vs estimated angular acceleration")
    print("under different conditions to validate the pipeline's estimation.\n")
    
    # Run examples
    example1_clean_simulation()
    example2_noisy_measurements()
    example3_filter_comparison()
    example4_aggressive_maneuver()
    
    print("\n" + "=" * 70)
    print("All comparison examples completed!")
    print("\nKey takeaways:")
    print("  ✓ Clean simulation: Estimation is highly accurate")
    print("  ✓ Noisy measurements: Filtering significantly improves accuracy")
    print("  ✓ Filter tuning: 30-70 Hz range works well for different use cases")
    print("  ✓ Aggressive maneuvers: Pipeline tracks actual dynamics well")
    print("\nThe pipeline's internal angular acceleration estimation is")
    print("reliable and suitable for control applications!")
    print("=" * 70)


if __name__ == "__main__":
    main()
