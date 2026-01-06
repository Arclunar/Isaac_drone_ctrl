#!/usr/bin/env python3
"""
Example demonstrating angular acceleration calculation and filtering in PX4 control pipeline.

This example shows how to:
1. Enable internal angular acceleration calculation
2. Configure low-pass filter parameters
3. Compare filtered vs raw angular acceleration
4. Tune filter cutoff frequency for different flight styles
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from px4_ctrl import PX4ControlPipeline, PX4ControlAllocation

def example_1_basic_usage():
    """Basic usage: enable angular acceleration filtering with default parameters."""
    print("=" * 80)
    print("Example 1: Basic Angular Acceleration Filtering")
    print("=" * 80)
    
    # Configuration with angular acceleration filtering enabled
    rate_controller_config = {
        'p_gains': [0.15, 0.15, 0.30],
        'i_gains': [0.20, 0.20, 0.10],
        'd_gains': [0.003, 0.003, 0.001],  # D-term will use filtered acceleration
        'i_limits': [0.3, 0.3, 0.4],
    }
    
    allocation_config = {
        'rotor_config': PX4ControlAllocation.create_quad_x_config(
            arm_length=0.17,
            thrust_coef=1.0,
            moment_ratio=0.016,
        ),
        'thrust_normalization': 20.0,
    }
    
    # Enable angular acceleration filtering (PX4-style)
    angular_accel_filter_config = {
        'enabled': True,
        'cutoff_freq_hz': 50.0,  # Standard PX4 value (IMU_DGYRO_CUTOFF)
        'sample_rate_hz': 1000.0,  # 1000 Hz simulation rate
    }
    
    # Create pipeline
    pipeline = PX4ControlPipeline(
        num_envs=1,
        dt=0.001,  # 1ms timestep = 1000 Hz
        rate_controller_config=rate_controller_config,
        allocation_config=allocation_config,
        motor_config={'use_motor_model': False},
        angular_accel_filter_config=angular_accel_filter_config,
        device='cpu',
    )
    
    print(f"✓ Pipeline created with angular acceleration filtering")
    print(f"  Filter cutoff: 50.0 Hz")
    print(f"  Sample rate: 1000.0 Hz")
    print()
    
    # Simulate some control steps
    desired_rates = torch.tensor([[0.5, 0.0, 0.0]])  # Roll rate command
    current_rates = torch.tensor([[0.0, 0.0, 0.0]])
    desired_thrust = torch.tensor([10.0])
    
    print("Running simulation steps:")
    for i in range(5):
        # Compute control (angular acceleration calculated internally)
        forces, torques = pipeline.compute(
            desired_rates=desired_rates,
            current_rates=current_rates,
            angular_accel=None,  # Will be computed internally
            desired_thrust=desired_thrust,
        )
        
        # Get debug info
        debug = pipeline.get_debug_info()
        
        if i == 0:
            print(f"  Step {i}: torques = {torques[0].tolist()}")
            if 'angular_accel_filtered' in debug:
                print(f"          angular_accel = {debug['angular_accel_filtered'][0].tolist()}")
        
        # Update state (simplified)
        current_rates += torch.randn_like(current_rates) * 0.01  # Add some noise
    
    print(f"✓ Simulation completed\n")


def example_2_different_cutoff_frequencies():
    """Compare different filter cutoff frequencies."""
    print("=" * 80)
    print("Example 2: Comparing Different Cutoff Frequencies")
    print("=" * 80)
    
    cutoff_freqs = [30.0, 50.0, 70.0]
    styles = ["Smooth Flight", "Standard", "Racing"]
    
    for cutoff, style in zip(cutoff_freqs, styles):
        print(f"\n{style} Configuration (cutoff={cutoff} Hz):")
        print("-" * 60)
        
        angular_accel_filter_config = {
            'enabled': True,
            'cutoff_freq_hz': cutoff,
            'sample_rate_hz': 1000.0,
        }
        
        # Create pipeline with specific cutoff
        pipeline = PX4ControlPipeline(
            num_envs=1,
            dt=0.001,
            rate_controller_config={
                'p_gains': [0.15, 0.15, 0.30],
                'i_gains': [0.20, 0.20, 0.10],
                'd_gains': [0.003, 0.003, 0.001],
                'i_limits': [0.3, 0.3, 0.4],
            },
            allocation_config={
                'rotor_config': PX4ControlAllocation.create_quad_x_config(
                    arm_length=0.17,
                    thrust_coef=1.0,
                    moment_ratio=0.016,
                ),
                'thrust_normalization': 20.0,
            },
            motor_config={'use_motor_model': False},
            angular_accel_filter_config=angular_accel_filter_config,
            device='cpu',
        )
        
        print(f"  ✓ Pipeline created")
        
        # Simulate with noisy input
        current_rates = torch.randn(1, 3) * 0.1
        
        for _ in range(10):
            forces, torques = pipeline.compute(
                desired_rates=torch.zeros(1, 3),
                current_rates=current_rates,
                angular_accel=None,
                desired_thrust=torch.tensor([10.0]),
            )
            current_rates += torch.randn(1, 3) * 0.05  # Noisy measurements
        
        # Get final filtered acceleration
        debug = pipeline.get_debug_info()
        if 'angular_accel_filtered' in debug:
            accel = debug['angular_accel_filtered'][0]
            print(f"  Final filtered acceleration: [{accel[0]:.3f}, {accel[1]:.3f}, {accel[2]:.3f}] rad/s²")


def example_3_external_vs_internal_acceleration():
    """Compare external angular acceleration vs internal calculation."""
    print("\n" + "=" * 80)
    print("Example 3: External vs Internal Angular Acceleration")
    print("=" * 80)
    
    # Pipeline WITH internal calculation
    pipeline_internal = PX4ControlPipeline(
        num_envs=1,
        dt=0.001,
        rate_controller_config={
            'p_gains': [0.15, 0.15, 0.30],
            'i_gains': [0.20, 0.20, 0.10],
            'd_gains': [0.003, 0.003, 0.001],
            'i_limits': [0.3, 0.3, 0.4],
        },
        allocation_config={
            'rotor_config': PX4ControlAllocation.create_quad_x_config(
                arm_length=0.17,
                thrust_coef=1.0,
                moment_ratio=0.016,
            ),
            'thrust_normalization': 20.0,
        },
        motor_config={'use_motor_model': False},
        angular_accel_filter_config={
            'enabled': True,
            'cutoff_freq_hz': 50.0,
        },
        device='cpu',
    )
    
    # Pipeline WITHOUT internal calculation (requires external input)
    pipeline_external = PX4ControlPipeline(
        num_envs=1,
        dt=0.001,
        rate_controller_config={
            'p_gains': [0.15, 0.15, 0.30],
            'i_gains': [0.20, 0.20, 0.10],
            'd_gains': [0.003, 0.003, 0.001],
            'i_limits': [0.3, 0.3, 0.4],
        },
        allocation_config={
            'rotor_config': PX4ControlAllocation.create_quad_x_config(
                arm_length=0.17,
                thrust_coef=1.0,
                moment_ratio=0.016,
            ),
            'thrust_normalization': 20.0,
        },
        motor_config={'use_motor_model': False},
        angular_accel_filter_config={
            'enabled': False,  # Disabled, must provide externally
        },
        device='cpu',
    )
    
    print("\nInternal Calculation Mode:")
    print("-" * 60)
    
    desired_rates = torch.tensor([[0.5, 0.0, 0.0]])
    current_rates = torch.tensor([[0.1, 0.0, 0.0]])
    desired_thrust = torch.tensor([10.0])
    
    # Internal calculation (no angular_accel provided)
    forces1, torques1 = pipeline_internal.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=None,  # Will be computed
        desired_thrust=desired_thrust,
    )
    
    debug1 = pipeline_internal.get_debug_info()
    print(f"  Torques: {torques1[0].tolist()}")
    if 'angular_accel_filtered' in debug1:
        print(f"  Computed angular accel: {debug1['angular_accel_filtered'][0].tolist()}")
    
    print("\nExternal Provision Mode:")
    print("-" * 60)
    
    # External angular acceleration (e.g., from simulator)
    external_accel = torch.tensor([[1.0, 0.0, 0.0]])  # Simulated measurement
    
    forces2, torques2 = pipeline_external.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=external_accel,  # Provided externally
        desired_thrust=desired_thrust,
    )
    
    print(f"  Torques: {torques2[0].tolist()}")
    print(f"  External angular accel: {external_accel[0].tolist()}")
    print()


def example_4_dynamic_cutoff_tuning():
    """Demonstrate dynamic filter cutoff adjustment."""
    print("=" * 80)
    print("Example 4: Dynamic Cutoff Frequency Tuning")
    print("=" * 80)
    
    pipeline = PX4ControlPipeline(
        num_envs=1,
        dt=0.001,
        rate_controller_config={
            'p_gains': [0.15, 0.15, 0.30],
            'i_gains': [0.20, 0.20, 0.10],
            'd_gains': [0.003, 0.003, 0.001],
            'i_limits': [0.3, 0.3, 0.4],
        },
        allocation_config={
            'rotor_config': PX4ControlAllocation.create_quad_x_config(
                arm_length=0.17,
                thrust_coef=1.0,
                moment_ratio=0.016,
            ),
            'thrust_normalization': 20.0,
        },
        motor_config={'use_motor_model': False},
        angular_accel_filter_config={
            'enabled': True,
            'cutoff_freq_hz': 30.0,  # Start with smooth setting
        },
        device='cpu',
    )
    
    print("\nInitial cutoff: 30 Hz (smooth flight)")
    print("-" * 60)
    
    # Run some steps
    for i in range(3):
        forces, torques = pipeline.compute(
            desired_rates=torch.tensor([[0.5, 0.0, 0.0]]),
            current_rates=torch.randn(1, 3) * 0.1,
            angular_accel=None,
            desired_thrust=torch.tensor([10.0]),
        )
    
    # Switch to racing mode
    print("\nSwitching to racing mode (70 Hz)...")
    pipeline.set_angular_accel_filter_cutoff(70.0)
    
    # Run more steps
    for i in range(3):
        forces, torques = pipeline.compute(
            desired_rates=torch.tensor([[0.5, 0.0, 0.0]]),
            current_rates=torch.randn(1, 3) * 0.1,
            angular_accel=None,
            desired_thrust=torch.tensor([10.0]),
        )
    
    print("✓ Cutoff frequency adjusted dynamically\n")


def example_5_from_config():
    """Create pipeline from config with angular acceleration filtering."""
    print("=" * 80)
    print("Example 5: Using from_config with Angular Acceleration Filtering")
    print("=" * 80)
    
    # This will automatically include angular acceleration filtering if configured
    pipeline = PX4ControlPipeline.from_config(
        num_envs=4,
        dt=0.01,
        robot_config_name="x500",  # Holybro X500 configuration
        device='cpu',
    )
    
    print("\n✓ Pipeline created from X500 config")
    print(f"  Number of environments: 4")
    print(f"  Timestep: 0.01 s (100 Hz)")
    print(f"  Angular acceleration filtering: enabled")
    
    # Run parallel simulation
    desired_rates = torch.randn(4, 3) * 0.5
    current_rates = torch.randn(4, 3) * 0.2
    desired_thrust = torch.ones(4) * 15.0
    
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=None,  # Computed internally
        desired_thrust=desired_thrust,
    )
    
    print(f"\n  Output forces shape: {forces.shape}")
    print(f"  Output torques shape: {torques.shape}")
    
    debug = pipeline.get_debug_info()
    if 'angular_accel_filtered' in debug:
        print(f"  Angular accel computed for all environments")
    print()


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("PX4 Angular Acceleration Filtering Examples")
    print("=" * 80)
    print("\nThese examples demonstrate PX4-style angular acceleration calculation")
    print("and low-pass filtering, following the VehicleAngularVelocity module approach.\n")
    
    example_1_basic_usage()
    example_2_different_cutoff_frequencies()
    example_3_external_vs_internal_acceleration()
    example_4_dynamic_cutoff_tuning()
    example_5_from_config()
    
    print("=" * 80)
    print("All examples completed successfully!")
    print("=" * 80)
    print("\nKey Takeaways:")
    print("  • Use 'enabled': True in angular_accel_filter_config to enable internal calculation")
    print("  • Cutoff frequency controls noise rejection vs response speed")
    print("  • Typical values: 30 Hz (smooth), 50 Hz (standard), 70 Hz (racing)")
    print("  • Can dynamically adjust cutoff with set_angular_accel_filter_cutoff()")
    print("  • Matches PX4's IMU_DGYRO_CUTOFF parameter behavior")
    print()
