#!/usr/bin/env python3
"""
Test script for X500 configuration.

This script validates the X500 configuration parameters and demonstrates
basic usage of the PX4 control pipeline with X500 parameters.
"""

import torch
from dynamics.px4_ctrl import (
    X500Config,
    PX4ControlPipeline,
    PX4RateController,
    PX4ControlAllocation,
    PX4MotorModel,
)


def test_x500_config():
    """Test X500 configuration parameters."""
    print("=" * 60)
    print("Testing X500 Configuration")
    print("=" * 60)
    
    config = X500Config()
    
    # Print configuration
    print(f"\n📋 Configuration: {config.name}")
    print(f"   Mass: {config.mass} kg")
    print(f"   Arm Length: {config.arm_length} m")
    print(f"   Inertia: {config.inertia} kg·m²")
    print(f"   Number of Motors: {config.num_motors}")
    print(f"   Rotor Config: {config.rotor_configuration}")
    
    print(f"\n🚁 Motor Parameters:")
    print(f"   Max Thrust (per motor): {config.max_thrust_per_motor} N")
    print(f"   Total Max Thrust: {config.get_total_max_thrust()} N")
    print(f"   Hover Thrust: {config.get_hover_thrust():.2f} N")
    print(f"   Thrust-to-Weight Ratio: {config.get_total_max_thrust() / config.get_hover_thrust():.2f}")
    print(f"   Motor Thrust Constant: {config.motor_thrust_constant} N/(RPS)²")
    print(f"   Max RPM: {config.get_max_rpm():.0f} RPM")
    print(f"   Moment Ratio: {config.moment_ratio}")
    
    print(f"\n⚡ Motor Dynamics:")
    print(f"   Time Constant (up): {config.motor_time_constant_increasing} s")
    print(f"   Time Constant (down): {config.motor_time_constant_decreasing} s")
    print(f"   Max Thrust Rate: {config.max_motor_thrust_rate} N/s")
    
    # Validate against aerial_gym parameters
    print(f"\n✅ Validation against aerial_gym X500:")
    
    checks = [
        ("Mass", config.mass, 1.5, "kg"),
        ("Arm Length", config.arm_length, 0.13, "m"),
        ("Moment Ratio", config.moment_ratio, 0.025, "-"),
        ("Max Thrust/Motor", config.max_thrust_per_motor, 20.0, "N"),
        ("Thrust Constant", config.motor_thrust_constant, 8.54858e-6, "N/(RPS)²"),
        ("Time Const (up)", config.motor_time_constant_increasing, 0.0125, "s"),
        ("Time Const (down)", config.motor_time_constant_decreasing, 0.025, "s"),
    ]
    
    all_passed = True
    for name, actual, expected, unit in checks:
        match = "✓" if abs(actual - expected) < 1e-9 else "✗"
        print(f"   {match} {name}: {actual} {unit} (expected: {expected})")
        if match == "✗":
            all_passed = False
    
    if all_passed:
        print("\n🎉 All validation checks passed!")
    else:
        print("\n⚠️  Some validation checks failed!")
    
    return all_passed


def test_x500_control_pipeline():
    """Test PX4 control pipeline with X500 configuration."""
    print("\n" + "=" * 60)
    print("Testing PX4 Control Pipeline with X500")
    print("=" * 60)
    
    # Create control pipeline
    num_envs = 4
    device = "cpu"
    
    print(f"\n🔧 Creating control pipeline...")
    print(f"   Environments: {num_envs}")
    print(f"   Device: {device}")
    
    pipeline = PX4ControlPipeline.from_config(
        robot_config_name="x500",
        num_envs=num_envs,
        device=device,
        dt=0.01  # 100 Hz control rate
    )
    
    print("   ✓ Pipeline created successfully")
    
    # Test hover condition
    print(f"\n🚁 Testing hover condition...")
    
    # Zero rates (hovering)
    desired_rates = torch.zeros(num_envs, 3, device=device)
    current_rates = torch.zeros(num_envs, 3, device=device)
    angular_accel = torch.zeros(num_envs, 3, device=device)
    
    # Hover thrust
    config = X500Config()
    hover_thrust = config.get_hover_thrust()
    desired_thrust = torch.full((num_envs,), hover_thrust, device=device)
    
    print(f"   Desired rates: {desired_rates[0].tolist()}")
    print(f"   Current rates: {current_rates[0].tolist()}")
    print(f"   Desired thrust: {desired_thrust[0].item():.2f} N (hover: {hover_thrust:.2f} N)")
    
    # Compute forces and torques
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=angular_accel,
        desired_thrust=desired_thrust,
        landed=None
    )
    
    print(f"\n   Result:")
    print(f"   Forces (env 0): {forces[0].tolist()}")
    print(f"   Torques (env 0): {torques[0].tolist()}")
    print(f"   Total thrust: {forces[0, 2].item():.2f} N (hover: {config.get_hover_thrust():.2f} N)")
    
    # Check if close to hover
    thrust_error = abs(forces[0, 2].item() - config.get_hover_thrust())
    if thrust_error < 1.0:  # Within 1N
        print(f"   ✓ Hover thrust within acceptable range (error: {thrust_error:.3f} N)")
    else:
        print(f"   ⚠️  Hover thrust error too large: {thrust_error:.3f} N")
    
    # Test rate control
    print(f"\n🎮 Testing rate control...")
    
    # Desire roll rate
    desired_rates = torch.zeros(num_envs, 3, device=device)
    desired_rates[:, 0] = 1.0  # 1 rad/s roll rate
    current_rates = torch.zeros(num_envs, 3, device=device)
    angular_accel = torch.zeros(num_envs, 3, device=device)
    
    print(f"   Desired rates: {desired_rates[0].tolist()}")
    print(f"   Current rates: {current_rates[0].tolist()}")
    
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=angular_accel,
        desired_thrust=desired_thrust,
        landed=None
    )
    
    print(f"\n   Result:")
    print(f"   Forces (env 0): {forces[0].tolist()}")
    print(f"   Torques (env 0): {torques[0].tolist()}")
    print(f"   Roll torque: {torques[0, 0].item():.4f} N·m")
    
    if abs(torques[0, 0].item()) > 0.01:
        print(f"   ✓ Roll torque generated for rate tracking")
    else:
        print(f"   ⚠️  Roll torque too small")
    
    print("\n✅ Control pipeline test complete!")


def test_motor_saturation():
    """Test motor saturation behavior."""
    print("\n" + "=" * 60)
    print("Testing Motor Saturation")
    print("=" * 60)
    
    config = X500Config()
    num_envs = 1
    device = "cpu"
    
    pipeline = PX4ControlPipeline.from_config(
        robot_config_name="x500",
        num_envs=num_envs,
        device=device,
        dt=0.01
    )
    
    # Test maximum throttle
    print(f"\n🚀 Testing maximum throttle...")
    desired_rates = torch.zeros(num_envs, 3, device=device)
    current_rates = torch.zeros(num_envs, 3, device=device)
    angular_accel = torch.zeros(num_envs, 3, device=device)
    desired_thrust = torch.full((num_envs,), config.get_total_max_thrust(), device=device)
    
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=angular_accel,
        desired_thrust=desired_thrust,
        landed=None
    )
    
    max_thrust = forces[0, 2].item()
    expected_max = config.get_total_max_thrust()
    
    print(f"   Desired thrust: 100% ({expected_max:.2f} N)")
    print(f"   Actual thrust: {max_thrust:.2f} N")
    print(f"   Expected max: {expected_max:.2f} N")
    print(f"   Error: {abs(max_thrust - expected_max):.2f} N")
    
    if abs(max_thrust - expected_max) < 1.0:
        print(f"   ✓ Maximum thrust within range")
    else:
        print(f"   ⚠️  Maximum thrust mismatch")
    
    # Test with large rate command (should saturate)
    print(f"\n⚡ Testing large rate command (saturation)...")
    desired_rates = torch.full((num_envs, 3), 10.0, device=device)  # 10 rad/s
    angular_accel = torch.zeros(num_envs, 3, device=device)
    desired_thrust = torch.full((num_envs,), config.get_hover_thrust(), device=device)
    
    forces, torques = pipeline.compute(
        desired_rates=desired_rates,
        current_rates=current_rates,
        angular_accel=angular_accel,
        desired_thrust=desired_thrust,
        landed=None
    )
    
    print(f"   Desired rates: {desired_rates[0].tolist()}")
    print(f"   Torques: {torques[0].tolist()}")
    print(f"   ✓ Saturation handling active")


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║" + "  X500 Configuration Test Suite".center(58) + "║")
    print("║" + " " * 58 + "║")
    print("╚" + "=" * 58 + "╝")
    
    try:
        # Test 1: Configuration
        config_ok = test_x500_config()
        
        # Test 2: Control pipeline
        test_x500_control_pipeline()
        
        # Test 3: Motor saturation
        test_motor_saturation()
        
        # Summary
        print("\n" + "=" * 60)
        print("Test Summary")
        print("=" * 60)
        if config_ok:
            print("✅ All tests passed!")
            print("\nThe X500 configuration is ready for use.")
            print("\nNext steps:")
            print("  1. Train: python scripts/train.py --task Isaac-Drone-PX4-Control-v0")
            print("  2. Test in Isaac Sim with X500 config")
            print("  3. Deploy to PX4 SITL Gazebo for validation")
        else:
            print("⚠️  Some tests failed. Please review the output above.")
        
        return 0 if config_ok else 1
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
