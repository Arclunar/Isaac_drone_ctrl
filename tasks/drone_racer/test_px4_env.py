#!/usr/bin/env python3
"""
Quick test script to verify the PX4 control environment can be created and stepped.

Usage:
    python tasks/drone_racer/test_px4_env.py
"""

import torch


def test_px4_env_creation():
    """Test that the PX4 control environment can be created."""
    print("Testing PX4 Control Environment Creation...")
    
    try:
        import gymnasium as gym
        import tasks.drone_racer  # Register environments
        
        # Test environment creation
        print("\n1. Creating environment...")
        env = gym.make("Isaac-Drone-PX4-Control-Play-v0", render_mode=None)
        print("   ✓ Environment created successfully")
        
        # Test reset
        print("\n2. Testing reset...")
        obs, info = env.reset()
        print(f"   ✓ Reset successful")
        print(f"   - Observation shape: {obs['policy'].shape}")
        print(f"   - Number of environments: {env.num_envs}")
        
        # Test action space
        print("\n3. Testing action space...")
        action_dim = env.action_space.shape[0]
        print(f"   - Action dimension: {action_dim}")
        print(f"   - Expected: 4 (throttle, roll_rate, pitch_rate, yaw_rate)")
        assert action_dim == 4, f"Expected 4 actions, got {action_dim}"
        print("   ✓ Action space correct")
        
        # Test stepping
        print("\n4. Testing environment step...")
        action = torch.zeros((env.num_envs, action_dim), device=env.device)
        action[:, 0] = 0.5  # Set throttle to 50%
        obs, reward, terminated, truncated, info = env.step(action)
        print("   ✓ Step successful")
        print(f"   - Reward shape: {reward.shape}")
        
        # Test multiple steps
        print("\n5. Testing multiple steps...")
        for i in range(10):
            action = torch.rand((env.num_envs, action_dim), device=env.device)
            action[:, 0] = action[:, 0] * 0.5 + 0.3  # Throttle: 0.3-0.8
            action[:, 1:] = (action[:, 1:] - 0.5) * 0.5  # Rates: -0.25 to 0.25
            obs, reward, terminated, truncated, info = env.step(action)
        print(f"   ✓ Completed 10 steps successfully")
        
        # Test PX4 action properties
        print("\n6. Testing PX4 action properties...")
        px4_action = env.action_manager.get_term("px4_control_action")
        if hasattr(px4_action, 'motor_thrusts'):
            motor_thrusts = px4_action.motor_thrusts
            print(f"   - Motor thrusts shape: {motor_thrusts.shape}")
            print(f"   - Motor thrusts range: [{motor_thrusts.min():.3f}, {motor_thrusts.max():.3f}]")
            print("   ✓ PX4 properties accessible")
        
        # Close environment
        print("\n7. Closing environment...")
        env.close()
        print("   ✓ Environment closed")
        
        print("\n" + "="*60)
        print("✅ ALL TESTS PASSED!")
        print("="*60)
        print("\nThe PX4 control environment is ready to use.")
        print("\nNext steps:")
        print("  - Train: python scripts/train.py --task Isaac-Drone-PX4-Control-v0")
        print("  - Play:  python scripts/play.py --task Isaac-Drone-PX4-Control-Play-v0")
        
        return True
        
    except Exception as e:
        print("\n" + "="*60)
        print("❌ TEST FAILED!")
        print("="*60)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_px4_env_creation()
    exit(0 if success else 1)
