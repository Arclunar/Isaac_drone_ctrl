# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to test angular velocity response and publish to ROS2."""

import argparse
import yaml
import os
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Test angular velocity response with RL agent.")
parser.add_argument("--config", type=str, default="test_config/test_config.yaml", help="Path to YAML configuration file. Defaults to test_config/test_config.yaml")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--hover_height", type=float, default=1.5, help="Hover height in meters.")
parser.add_argument("--test_duration", type=float, default=6000.0, help="Test duration in seconds.")
parser.add_argument("--real_time", action="store_true", default=True, help="Run simulation in real-time.")
parser.add_argument("--disable_logging", action="store_true", default=True, help="Disable data logging to file (only use ROS2).")
parser.add_argument("--disable_stats", action="store_true", default=True, help="Disable statistics collection for better performance.")
parser.add_argument("--random_targets", action="store_true", default=False, help="Enable random target position sampling (disables fixed target).")
parser.add_argument("--randomize_mass", action="store_true", default=False, help="Enable mass randomization on reset.")
parser.add_argument("--mass_min", type=float, default=0.4, help="Minimum mass for randomization (kg).")
parser.add_argument("--mass_max", type=float, default=0.6, help="Maximum mass for randomization (kg).")
parser.add_argument("--reset_interval", type=float, default=10.0, help="Time interval (seconds) for automatic reset and mass re-randomization.")
parser.add_argument("--rt_max_warnings", type=int, default=100, help="Maximum number of real-time warnings to display.")
# append RSL-RL cli arguments (this will add --checkpoint)
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Load configuration from YAML file
config_path = args_cli.config
if not os.path.isabs(config_path):
    # If relative path, make it relative to script directory
    config_path = os.path.join(os.path.dirname(__file__), config_path)

if os.path.exists(config_path):
    print(f"[INFO] Loading configuration from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override args_cli with config file values (config file takes precedence over defaults)
    if config:
        for key, value in config.items():
            if hasattr(args_cli, key):
                # Skip system arguments that should not be overridden
                if key not in ['config', 'task', 'num_envs', 'checkpoint', 'device', 'headless']:
                    setattr(args_cli, key, value)
                    print(f"[INFO] Config: {key} = {value}")
else:
    if args_cli.config == "test_config/test_config.yaml":
        # Default config file doesn't exist, use command-line defaults
        print(f"[INFO] Default config file not found: {config_path}")
        print(f"[INFO] Using command-line defaults")
        print(f"[INFO] Create test_config/test_config.yaml to customize default settings")
    else:
        # User specified a config file that doesn't exist - this is an error
        print(f"[ERROR] Configuration file not found: {config_path}")
        print(f"[INFO] Available config files:")
        script_dir = os.path.dirname(__file__)
        for f in os.listdir(script_dir):
            if f.startswith('test_config') and f.endswith('.yaml'):
                print(f"  - {f}")
        exit(1)

# Override num_envs to 1
args_cli.num_envs = 1
args_cli.task = "Isaac-Drone-Position-Control-Play-v0"

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import re
import time
import torch
import numpy as np
from collections import deque
from pathlib import Path

from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# Import tasks
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
import tasks

# Import test utilities
from test_utils import DataLogger, ROS2Manager, PhysicsInspector, MassRandomizer


def find_latest_checkpoint(base_dir: str = "logs/rsl_rl") -> str | None:
    """Find the latest checkpoint from the last numbered experiment directory.

    Searches logs/rsl_rl/ for the highest-numbered NNN_xxx directory,
    then finds the latest model_*.pt file by modification time.

    Returns:
        Path to the latest model_*.pt checkpoint, or None if not found.
    """
    base = Path(base_dir).resolve()
    if not base.exists():
        return None

    # Find all numbered dirs (NNN_xxx pattern), pick the last one
    numbered_dirs = [d for d in sorted(base.iterdir()) if d.is_dir() and re.match(r'^\d{3}_', d.name)]
    if not numbered_dirs:
        return None

    experiment_dir = numbered_dirs[-1]

    # Find all model_*.pt files recursively, pick the latest by modification time
    model_files = list(experiment_dir.rglob("model_*.pt"))
    if not model_files:
        return None

    latest_model = max(model_files, key=lambda f: f.stat().st_mtime)
    return str(latest_model)


def parse_observation_terms(env_cfg):
    """Parse observation terms from environment config to determine ROS2 publishing.
    
    Args:
        env_cfg: Environment configuration
        
    Returns:
        Dictionary mapping observation term names to their dimensions
    """
    obs_terms = {}
    
    # Access the policy observation group
    if hasattr(env_cfg, 'observations') and hasattr(env_cfg.observations, 'policy'):
        policy_cfg = env_cfg.observations.policy
        
        # Known observation term dimensions
        obs_dim_map = {
            'lin_vel_b': 3,
            'proj_gravity_b': 3,
            'ang_vel_b': 3,
            'target_pos_b': 3,
            'current_yaw_direction': 2,
            'target_yaw_w': 2,
            'last_actions': 4,
            'attitude': 4,
            'height': 1,
            'position': 3,
            'lin_vel': 3,
            'ang_vel': 3,
            'projected_gravity': 3,
        }
        
        # IMPORTANT: Use __dataclass_fields__ to preserve definition order.
        # dir() returns alphabetical order which does NOT match the tensor layout.
        # The observation tensor is concatenated in the order fields are defined in the config class.
        current_index = 0
        if hasattr(policy_cfg, '__dataclass_fields__'):
            ordered_fields = list(policy_cfg.__dataclass_fields__.keys())
        else:
            # Fallback: use dir() but warn about potential ordering issues
            print("[WARNING] Cannot determine field definition order, falling back to dir() (may be incorrect!)")
            ordered_fields = dir(policy_cfg)
        
        for attr_name in ordered_fields:
            # Skip private/magic methods and post_init
            if attr_name.startswith('_') or attr_name in ('concatenate_terms', 'enable_corruption'):
                continue
            
            attr = getattr(policy_cfg, attr_name, None)
            
            # Check if it's an ObservationTermCfg
            if attr is not None and hasattr(attr, 'func'):
                # Get dimension from our map
                dim = obs_dim_map.get(attr_name, None)
                if dim is not None:
                    obs_terms[attr_name] = {
                        'index': current_index,
                        'dim': dim
                    }
                    current_index += dim
                    print(f"[INFO] Found observation term: {attr_name} (dim={dim}, index={obs_terms[attr_name]['index']})")
                else:
                    print(f"[WARNING] Unknown observation term dimension: {attr_name}, skipping")
    
    return obs_terms


def extract_observations_from_tensor(policy_obs, obs_terms):
    """Extract observation components from policy observation tensor.
    
    Args:
        policy_obs: Policy observation tensor (1D or 2D)
        obs_terms: Dictionary of observation terms with indices and dimensions
        
    Returns:
        Dictionary of observation components
    """
    obs_dict = {}
    
    # Mapping from config names to ROS2 topic names
    name_map = {
        'lin_vel_b': 'lin_vel',
        'proj_gravity_b': 'projected_gravity',
        'ang_vel_b': 'ang_vel',
        'target_pos_b': 'target_pos_b',
        'current_yaw_direction': 'current_yaw_direction',
        'target_yaw_w': 'target_yaw_direction',
        'last_actions': 'last_action',
        'height': 'height',
    }
    
    for term_name, term_info in obs_terms.items():
        start_idx = term_info['index']
        end_idx = start_idx + term_info['dim']
        
        # Extract tensor slice
        obs_slice = policy_obs[start_idx:end_idx].cpu().numpy()
        
        # Map to ROS2 topic name
        ros_name = name_map.get(term_name, term_name)
        obs_dict[ros_name] = obs_slice
    
    return obs_dict


def main():
    """Test angular velocity response."""
    
    # Initialize ROS2
    # Initialize ROS2 manager
    ros_manager = None
    try:
        ros_manager = ROS2Manager()
        ros_manager.initialize()
    except Exception as e:
        print(f"[WARNING] Failed to initialize ROS2: {e}")
        import traceback
        traceback.print_exc()
        ros_manager = None
    
    # Parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, 
        device=args_cli.device, 
        num_envs=1,  # Single environment
        use_fabric=not args_cli.disable_fabric
    )
    
    # Override mass randomization settings for testing
    if hasattr(env_cfg, 'events') and hasattr(env_cfg.events, 'randomize_rigid_body_mass_event'):
        if args_cli.randomize_mass:
            # Disable startup randomization, we'll do it manually on each reset
            env_cfg.events.randomize_rigid_body_mass_event = None
            print(f"[INFO] Mass randomization enabled: {args_cli.mass_min}-{args_cli.mass_max} kg")
            print(f"[INFO] Mass will be randomized on each reset")
        else:
            # Disable mass randomization
            # use default play cfg randomization
            print(f"[INFO] use default play cfg mass randomization for consistent testing")
            # env_cfg.events.randomize_rigid_body_mass_event = None
            # print(f"[INFO] Mass randomization disabled for consistent testing")
    else:
        print("[WARNING] Mass randomization event not found in environment config.")
    
    # Set fixed target position for hover test (unless random targets enabled)
    # Modify the command configuration to use a fixed target
    if hasattr(env_cfg, 'commands') and hasattr(env_cfg.commands, 'position_command'):
        if args_cli.random_targets:
            # Enable random target sampling by setting fixed_target_positions to None
            env_cfg.commands.position_command.fixed_target_positions = None
            env_cfg.commands.position_command.resampling_time_range = (7.0, 7.0)  
            print(f"[INFO] Random target sampling enabled (will resample periodically)")
        else:
            # Set fixed target position for hover test
            env_cfg.commands.position_command.fixed_target_positions = [
                0.0, 0.0, args_cli.hover_height, 0.0  # x, y, z, yaw
            ]
            env_cfg.commands.position_command.resampling_time_range = (1000.0, 1000.0)  # Don't resample
            print(f"[INFO] Set fixed target position: (0.0, 0.0, {args_cli.hover_height})")
    
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    
    # Get checkpoint path
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        # Auto-detect: find latest checkpoint from last numbered experiment
        auto_path = find_latest_checkpoint()
        if auto_path:
            resume_path = auto_path
            print(f"[INFO] Auto-detected latest checkpoint: {resume_path}")
        else:
            # Fallback to original behavior
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    
    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    
    # Create environment
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    # Convert to single-agent if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    # Wrap for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    
    # Load trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)
    
    # Optimization: Compile policy for faster inference (PyTorch 2.0+)
    try:
        import torch
        if hasattr(torch, 'compile') and torch.cuda.is_available():
            print("[INFO] Compiling policy with torch.compile for faster inference...")
            policy = torch.compile(policy, mode='reduce-overhead')
            print("[INFO] Policy compiled successfully")
    except Exception as e:
        print(f"[INFO] torch.compile not available or failed: {e}")
    
    # Initialize data logger (optional)
    logger = DataLogger() if not args_cli.disable_logging else None
    
    # Parse observation terms from environment config
    print(f"\n[INFO] Parsing observation configuration...")
    obs_terms = parse_observation_terms(env_cfg)
    print(f"[INFO] Total observation dimension: {sum(t['dim'] for t in obs_terms.values())}")
    
    # Reset environment
    obs, _ = env.get_observations()
    
    # Get robot reference
    robot = env.unwrapped.scene["robot"]
    
    # Initialize physics utilities
    physics_inspector = PhysicsInspector(robot, env_idx=0)
    mass_randomizer = None
    
    # Apply initial mass randomization if enabled
    if args_cli.randomize_mass:
        mass_randomizer = MassRandomizer(env, args_cli.mass_min, args_cli.mass_max)
        mass_randomizer.randomize(body_names="body")  # Only randomize "body", not props/motors
    
    # Display initial mass and inertia properties
    physics_inspector.display_properties(reset_count=0)
    
    # Get the command manager and verify target position
    command_manager = env.unwrapped.command_manager
    if hasattr(command_manager, '_terms') and 'position_command' in command_manager._terms:
        pos_cmd_term = command_manager._terms['position_command']
        target_pos = pos_cmd_term.command[:, :3]  # Get [x, y, z] from command
        if args_cli.random_targets:
            print(f"[INFO] Random targets enabled - initial target: {target_pos[0].cpu().numpy()}")
        else:
            print(f"[INFO] Fixed target position: {target_pos[0].cpu().numpy()}")
    else:
        target_pos = torch.tensor([[0.0, 0.0, args_cli.hover_height]], device=env.unwrapped.device)
        print(f"[WARNING] Could not access command manager, using default target")
    
    print(f"\n{'='*80}")
    print(f"  Angular Velocity Response Test")
    print(f"{'='*80}")
    if args_cli.config:
        print(f"Configuration File: {args_cli.config}")
    print(f"Target Mode: {'Random Sampling' if args_cli.random_targets else f'Fixed at (0.0, 0.0, {args_cli.hover_height})'}")
    if not args_cli.random_targets:
        print(f"Target Position: {target_pos[0].cpu().numpy()}")
    print(f"Test Duration: {args_cli.test_duration}s")
    print(f"Hover Height: {args_cli.hover_height}m")
    print(f"Real-time Mode: {args_cli.real_time}")
    print(f"Data Logging: {'Disabled' if args_cli.disable_logging else 'Enabled'}")
    print(f"Statistics Collection: {'Disabled (faster)' if args_cli.disable_stats else 'Enabled'}")
    print(f"Publishing to ROS2: {ros_manager is not None}")
    print(f"\nMass Randomization:")
    if args_cli.randomize_mass:
        print(f"  - Enabled: {args_cli.mass_min}-{args_cli.mass_max} kg")
        print(f"  - Reset Interval: {args_cli.reset_interval}s")
    else:
        print(f"  - Disabled (use --randomize_mass or config file to enable)")
    print(f"\nPerformance Optimizations:")
    print(f"  - torch.compile: {'Enabled' if hasattr(torch, 'compile') and torch.cuda.is_available() else 'Not available'}")
    print(f"  - Reduced GPU-CPU transfers: Enabled")
    print(f"  - Skip unnecessary computations: Enabled")
    print(f"{'='*80}\n")
    
    # Simulation variables
    dt = env.unwrapped.step_dt
    timestep = 0
    sim_time = 0.0
    last_reset_time = 0.0
    
    # Real-time tracking
    rt_warning_count = 0
    rt_max_warnings = args_cli.rt_max_warnings  # Load from config/args
    
    # Stats
    commanded_buffer = deque(maxlen=100)
    actual_buffer = deque(maxlen=100)
    
    print(f"{'Time':>8} | {'Cmd Roll':>10} {'Cmd Pitch':>10} {'Cmd Yaw':>10} | {'Act Roll':>10} {'Act Pitch':>10} {'Act Yaw':>10} | {'Error':>10}")
    print("-" * 120)
    
    # Debug: Check action manager terms
    action_manager = env.unwrapped.action_manager
    print(f"[DEBUG] Available action terms: {list(action_manager._terms.keys())}")
    
    # Try to find the correct action term name
    action_term_name = None
    for term_name in action_manager._terms.keys():
        if 'body' in term_name.lower() or 'control' in term_name.lower():
            action_term_name = term_name
            print(f"[DEBUG] Found action term: {action_term_name}")
            break
    
    if action_term_name is None and len(action_manager._terms) > 0:
        action_term_name = list(action_manager._terms.keys())[0]
        print(f"[DEBUG] Using first action term: {action_term_name}")
    
    # Main loop
    while simulation_app.is_running() and sim_time < args_cli.test_duration:
        start_time = time.time()
        
        # Check if it's time to reset (must be outside inference_mode)
        # Reset happens at intervals regardless of whether mass randomization is enabled
        if (sim_time - last_reset_time) >= args_cli.reset_interval:
            print(f"\n[INFO] Time for periodic reset at {sim_time:.2f}s")
            
            # Reset environment (must be outside inference_mode to allow inplace updates)
            env.unwrapped.reset()
            obs, _ = env.get_observations()
            
            # Apply mass randomization if enabled (only to "body", not props/motors)
            if mass_randomizer is not None:
                mass_randomizer.randomize(body_names="body")
                print(f"[INFO] Mass randomized to range [{args_cli.mass_min}, {args_cli.mass_max}] kg")
            
            # Increment reset counter and display properties
            physics_inspector.increment_reset_count()
            physics_inspector.display_properties()
            
            last_reset_time = sim_time
            print(f"[INFO] Reset complete, continuing test...")
            
            # Skip the rest of this iteration after reset
            timestep += 1
            sim_time += dt
            continue
        
        with torch.inference_mode():
            # Get policy action
            actions = policy(obs)
        
        # Step environment (outside inference_mode to allow state updates)
        obs, _, _, _ = env.step(actions)
        
        # Optimization: Only extract data needed for ROS2 publishing
        # Skip if both ROS2 and logging are disabled
        if ros_manager is None and logger is None:
            timestep += 1
            sim_time += dt
            continue
        
        with torch.inference_mode():
            # Get action manager to access control actions
            action_manager = env.unwrapped.action_manager
            control_action = action_manager._terms.get(action_term_name) if action_term_name else None
            
            # Extract robot for angular velocity
            robot = env.unwrapped.scene["robot"]
            
            # Optimization: Keep data on GPU as long as possible, only transfer when needed
            actual_rate_tensor = robot.data.root_ang_vel_b[0]
            
            # Try to extract commanded rate and throttle
            commanded_rate = np.zeros(3)
            raw_action = np.zeros(4)
            # Get intermediate values directly from control action (no recalculation)
            commanded_rate = np.zeros(3)
            rate_error = np.zeros(3)
            action_raw = np.zeros(4)
            action_clamped = np.zeros(4)
            throttle_frac = 0.0
            wrench_cmd = np.zeros(4)  # Initialize wrench command (before motor model)
            wrench_applied = np.zeros(4)  # Initialize applied wrench (after motor model)
            motor_omega_ref = np.zeros(4)  # Initialize expected motor speeds
            motor_omega_real = np.zeros(4)  # Initialize actual motor speeds
            
            if control_action is not None:
                action_raw = control_action.raw_actions[0].cpu().numpy()
                action_clamped = control_action.clamped_actions[0].cpu().numpy()
                throttle_frac = float(control_action.throttle_frac[0].cpu().item())
                commanded_rate = control_action.desired_rates[0].cpu().numpy()
                rate_error = control_action.rate_error[0].cpu().numpy()
                
                # Get wrench command and applied wrench
                wrench_cmd = control_action.wrench_cmd[0].cpu().numpy()
                wrench_applied = control_action.wrench_applied[0].cpu().numpy()
                
                # Get expected and actual motor speeds
                motor_omega_ref = control_action.motor_omega_ref[0].cpu().numpy()
                motor_omega_real = control_action.motor_omega_real[0].cpu().numpy()
            else:
                if timestep == 0:
                    print(f"[WARNING] control_action is None")
            
            # Convert to numpy only when needed (optimization: delay GPU->CPU transfer)
            actual_rate = actual_rate_tensor.cpu().numpy()
            
            # Only get position if logger is enabled (avoid unnecessary transfer)
            if logger is not None:
                position = robot.data.root_pos_w[0].cpu().numpy()
                logger.log(sim_time, commanded_rate, actual_rate, action_clamped, position)
            
            # Publish to ROS2
            if ros_manager is not None:
                try:
                    ros_manager.publish(commanded_rate, actual_rate, rate_error, action_raw, action_clamped, throttle_frac,
                                      wrench_cmd, wrench_applied, motor_omega_ref, motor_omega_real, sim_time)
                    
                    # Extract and publish observation vector components
                    # Automatically parse observations from env config
                    if obs is not None and len(obs.shape) >= 1:
                        if timestep == 1:
                            print(f"[DEBUG] obs shape: {obs.shape}")
                            print(f"[DEBUG] obs type: {type(obs)}")
                        
                        # Extract observation from obs tensor
                        policy_obs = obs[0] if len(obs.shape) > 1 else obs  # Handle both (batch, obs_dim) and (obs_dim,)
                        
                        if timestep == 1:
                            print(f"[DEBUG] policy_obs shape: {policy_obs.shape}")
                            print(f"[DEBUG] Expected obs dim: {sum(t['dim'] for t in obs_terms.values())}")
                        
                        # Validate observation dimension
                        expected_dim = sum(t['dim'] for t in obs_terms.values())
                        if policy_obs.shape[0] != expected_dim:
                            if timestep == 1:
                                print(f"[WARNING] Observation dimension mismatch: got {policy_obs.shape[0]}, expected {expected_dim}")
                                print(f"[WARNING] Will attempt to extract available observations")
                        
                        # Automatically extract observations based on parsed config
                        obs_dict = extract_observations_from_tensor(policy_obs, obs_terms)
                        
                        # Publish observation components
                        ros_manager.publish_observation(obs_dict, sim_time)
                        
                        # Debug: Confirm publishing on first timestep
                        if timestep == 1:
                            print(f"[DEBUG] Published observation with {len(obs_dict)} components:")
                            for key, value in obs_dict.items():
                                print(f"  - {key}: shape={value.shape}, sample={value[:min(3, len(value))]}")
                    else:
                        if timestep == 1:
                            print(f"[WARNING] obs is None or has invalid shape")
                        
                except Exception as e:
                    if timestep == 0:  # Only print first error
                        print(f"[WARNING] ROS2 publish error: {e}")
                        import traceback
                        traceback.print_exc()
            
            # Calculate error
            # error = np.linalg.norm(commanded_rate - actual_rate)
            
            # Buffer for stats (optional, can be disabled for performance)
            if not args_cli.disable_stats:
                commanded_buffer.append(commanded_rate)
                actual_buffer.append(actual_rate)
            
            # Print every 0.5 seconds
            # if timestep % int(0.5 / dt) == 0:
            #     print(f"{sim_time:8.2f} | "
            #           f"{commanded_rate[0]:10.3f} {commanded_rate[1]:10.3f} {commanded_rate[2]:10.3f} | "
            #           f"{actual_rate[0]:10.3f} {actual_rate[1]:10.3f} {actual_rate[2]:10.3f} | "
            #           f"{error:10.4f}")
        
        timestep += 1
        sim_time += dt
        
        # Time delay for real-time simulation
        elapsed_time = time.time() - start_time
        sleep_time = dt - elapsed_time
        
        if args_cli.real_time:
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # Warn if computation is too slow for real-time
                if rt_warning_count < rt_max_warnings:
                    print(f"[WARNING] Real-time constraint violated at t={sim_time:.2f}s: "
                          f"computation took {elapsed_time*1000:.2f}ms (target: {dt*1000:.2f}ms, "
                          f"overrun: {-sleep_time*1000:.2f}ms)")
                    rt_warning_count += 1
                    if rt_warning_count == rt_max_warnings:
                        print(f"[WARNING] Max warning count reached. Suppressing further real-time warnings.")
                elif rt_warning_count == rt_max_warnings:
                    # Count additional violations silently
                    rt_warning_count += 1
    
    # Save logged data (if logging is enabled)
    if logger is not None:
        log_dir = os.path.dirname(resume_path)
        data_file = os.path.join(log_dir, "angular_response_test.npz")
        logger.save(data_file)
    else:
        data_file = None
    
    # Print summary statistics
    if len(commanded_buffer) > 0:
        cmd_array = np.array(commanded_buffer)
        act_array = np.array(actual_buffer)
        errors = np.linalg.norm(cmd_array - act_array, axis=1)
        
        print(f"\n{'='*80}")
        print(f"  Test Summary")
        print(f"{'='*80}")
        print(f"Mean Tracking Error: {np.mean(errors):.4f} rad/s")
        print(f"Max Tracking Error: {np.max(errors):.4f} rad/s")
        print(f"Std Tracking Error: {np.std(errors):.4f} rad/s")
        
        # Real-time performance statistics
        if args_cli.real_time:
            total_violations = rt_warning_count - rt_max_warnings if rt_warning_count > rt_max_warnings else rt_warning_count
            print(f"\nReal-time Performance:")
            print(f"  Target dt: {dt*1000:.2f}ms")
            print(f"  Real-time violations: {total_violations} / {timestep} steps ({100*total_violations/timestep:.1f}%)")
            if total_violations == 0:
                print(f"  ✓ All steps completed within real-time constraint")
            elif total_violations / timestep < 0.01:
                print(f"  ⚠ Minor real-time violations (< 1%)")
            elif total_violations / timestep < 0.1:
                print(f"  ⚠ Moderate real-time violations (< 10%)")
            else:
                print(f"  ✗ Significant real-time violations (≥ 10%)")
                print(f"  Suggestion: Consider reducing environment complexity or using faster hardware")
        
        if data_file is not None:
            print(f"\nData saved to: {data_file}")
            # Print plotting instructions
            print("\nTo plot the results, use:")
            print(f"  python scripts/plot_angular_response.py {data_file}")
        else:
            print(f"\nData logging disabled - no file saved")
        
        if ros_manager is not None:
            print(f"Total ROS2 messages published: {ros_manager.publish_count}")
        
        print(f"{'='*80}\n")
    
    # Cleanup
    if ros_manager is not None:
        ros_manager.shutdown()
    
    simulation_app.close()


if __name__ == "__main__":
    main()
