#!/usr/bin/env python3
# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""X500 物理参数测试脚本。

这个脚本用于验证 X500 无人机的物理参数是否正确设置，包括：
- USD 文件中的默认值
- X500 配置文件中的标准值
- 域随机化后的缩放值

使用方法:
    python scripts/rsl_rl/test_x500_training.py --task Isaac-Drone-Position-Control-v0
    python scripts/rsl_rl/test_x500_training.py --task Isaac-Drone-Position-Control-v0 --num_resets 3
"""

import argparse
import sys
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# 添加命令行参数
parser = argparse.ArgumentParser(description="Test X500 drone physical parameters.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to test (default: 1).")
parser.add_argument("--num_resets", type=int, default=3, help="Number of resets to test (default: 3).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--cfg_file", type=str, default=None, help="Configuration file to use.")
parser.add_argument("--cfg_class", type=str, default=None, help="Configuration class to use.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import numpy as np

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import tasks  # noqa: F401
from tasks.drone_racer.config.x500_config import X500_CONFIG


def print_separator(char="=", length=120):
    """打印分隔线"""
    print("\n" + char * length)


def print_x500_parameters():
    """打印 X500 配置文件中的标准值"""
    print_separator()
    print("X500 STANDARD PARAMETERS (from config/x500_config.py)")
    print_separator()
    
    print(f"\n{'Body Properties':^120}")
    print(f"{'─'*120}")
    print(f"  Mass:                    {X500_CONFIG.mass:.6f} kg")
    print(f"  Ixx:                     {X500_CONFIG.ixx:.12f} kg·m²")
    print(f"  Iyy:                     {X500_CONFIG.iyy:.12f} kg·m²")
    print(f"  Izz:                     {X500_CONFIG.izz:.12f} kg·m²")
    
    print(f"\n{'Motor Parameters':^120}")
    print(f"{'─'*120}")
    print(f"  Arm Length:              {X500_CONFIG.arm_length:.6f} m")
    print(f"  Thrust Coefficient:      {X500_CONFIG.thrust_coeff:.12e} N/(rad/s)²")
    print(f"  Drag Coefficient:        {X500_CONFIG.drag_coeff:.12e} N·m/(rad/s)²")
    print(f"  Motor Omega Max:         {X500_CONFIG.motor_omega_max:.6f} rad/s")
    print(f"  Motor Tau Up:            {X500_CONFIG.motor_tau_up:.6f} s")
    print(f"  Motor Tau Down:          {X500_CONFIG.motor_tau_down:.6f} s")
    print()


def print_body_comparison(env, env_idx=0, reset_count=0):
    """打印每个 body 的详细对比信息
    
    Args:
        env: 环境实例
        env_idx: 环境索引
        reset_count: Reset 计数
    """
    robot = env.unwrapped.scene["robot"]
    
    # 获取当前物理属性
    masses = robot.root_physx_view.get_masses()
    mass_current = masses[env_idx].cpu().numpy()
    
    inertias = robot.root_physx_view.get_inertias()
    inertia_current = inertias[env_idx].cpu().numpy()
    
    # 获取默认值 (USD)
    default_mass = robot.data.default_mass[env_idx].cpu().numpy()
    default_inertia = robot.data.default_inertia[env_idx].cpu().numpy()
    
    # X500 标准值
    x500_mass = X500_CONFIG.mass
    x500_inertia_diag = np.array([X500_CONFIG.ixx, X500_CONFIG.iyy, X500_CONFIG.izz])
    
    print_separator("=", 120)
    print(f"{'BODY PHYSICAL PARAMETERS COMPARISON':^120}")
    print(f"{'Environment': <10} {env_idx:>3}  |  {'Reset Count': <12} {reset_count:>3}")
    print_separator("=", 120)
    
    # 获取 body 名称
    body_names = robot.body_names if hasattr(robot, 'body_names') else [f"body_{i}" for i in range(robot.num_bodies)]
    
    for body_idx in range(robot.num_bodies):
        body_name = body_names[body_idx] if body_idx < len(body_names) else 'unknown'
        
        print(f"\n{'─'*120}")
        print(f"{'Body': <10} {body_idx:>2}  |  {'Name': <10} {body_name}")
        print(f"{'─'*120}")
        
        # ==================== MASS ====================
        mass_usd = default_mass[body_idx]
        mass_curr = mass_current[body_idx]
        
        print(f"\n{'MASS (kg)':^120}")
        print(f"{'─'*120}")
        print(f"{'Source':<20} {'Value':>20} {'vs USD':>20} {'vs X500':>20} {'Scale Factor':>20}")
        print(f"{'─'*120}")
        
        # USD 默认值
        print(f"{'USD Default':<20} {mass_usd:>20.6f} {'-':>20} ", end="")
        if body_name == "body":
            diff_x500 = mass_usd - x500_mass
            print(f"{diff_x500:>+20.6f} {'-':>20}")
        else:
            print(f"{'-':>20} {'-':>20}")
        
        # X500 标准值 (仅 body)
        if body_name == "body":
            print(f"{'X500 Standard':<20} {x500_mass:>20.6f} ", end="")
            diff_usd = x500_mass - mass_usd
            print(f"{diff_usd:>+20.6f} {'-':>20} {'-':>20}")
        
        # 当前缩放后的值
        diff_usd_curr = mass_curr - mass_usd
        ratio_usd = mass_curr / mass_usd if mass_usd > 0 else 0
        print(f"{'Current (Scaled)':<20} {mass_curr:>20.6f} {diff_usd_curr:>+20.6f} ", end="")
        if body_name == "body":
            diff_x500_curr = mass_curr - x500_mass
            ratio_x500 = mass_curr / x500_mass if x500_mass > 0 else 0
            print(f"{diff_x500_curr:>+20.6f} {ratio_x500:>20.4f}x")
        else:
            print(f"{'-':>20} {ratio_usd:>20.4f}x")
        
        # 状态指示
        print(f"{'─'*120}")
        if abs(diff_usd_curr) > 1e-6:
            print(f"{'Status':<20} {'✓ RANDOMIZED':<20}")
        else:
            print(f"{'Status':<20} {'✗ NOT RANDOMIZED (same as USD)':<40}")
        
        # ==================== INERTIA ====================
        inertia_usd = default_inertia[body_idx]
        inertia_curr = inertia_current[body_idx]
        
        print(f"\n{'INERTIA TENSOR (kg·m²)':^120}")
        print(f"{'─'*120}")
        
        # 惯量张量格式: [Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz]
        components = [
            ('Ixx', 0), ('Ixy', 1), ('Ixz', 2),
            ('Iyx', 3), ('Iyy', 4), ('Iyz', 5),
            ('Izx', 6), ('Izy', 7), ('Izz', 8)
        ]
        
        # 只显示对角线和非零元素
        print(f"{'Component':<15} {'USD Default':>20} {'X500 Standard':>20} {'Current (Scaled)':>20} {'Scale Factor':>20}")
        print(f"{'─'*120}")
        
        for comp_name, comp_idx in components:
            usd_val = inertia_usd[comp_idx]
            curr_val = inertia_curr[comp_idx]
            
            # 跳过非对角线零元素（除非当前值非零）
            if comp_idx not in [0, 4, 8] and abs(usd_val) < 1e-10 and abs(curr_val) < 1e-10:
                continue
            
            # X500 标准值 (仅对角线且仅 body)
            x500_val = ""
            scale_factor = ""
            if body_name == "body" and comp_idx in [0, 4, 8]:
                diag_idx = [0, 4, 8].index(comp_idx)
                x500_val = f"{x500_inertia_diag[diag_idx]:>20.12f}"
                if x500_inertia_diag[diag_idx] > 0:
                    scale = curr_val / x500_inertia_diag[diag_idx]
                    scale_factor = f"{scale:>20.4f}x"
            else:
                x500_val = f"{'-':>20}"
                if abs(usd_val) > 1e-10:
                    scale = curr_val / usd_val
                    scale_factor = f"{scale:>20.4f}x"
                else:
                    scale_factor = f"{'-':>20}"
            
            print(f"{comp_name:<15} {usd_val:>20.12f} {x500_val} {curr_val:>20.12f} {scale_factor}")
        
        # 对角线元素汇总 (仅显示主要的 Ixx, Iyy, Izz)
        if body_name == "body":
            print(f"{'─'*120}")
            print(f"{'Diagonal Summary (X500 Body)':^120}")
            print(f"{'─'*120}")
            
            diag_names = ['Ixx', 'Iyy', 'Izz']
            diag_indices = [0, 4, 8]
            
            for i, (name, idx) in enumerate(zip(diag_names, diag_indices)):
                usd_val = inertia_usd[idx]
                x500_val = x500_inertia_diag[i]
                curr_val = inertia_curr[idx]
                
                diff_usd = curr_val - usd_val
                diff_x500 = curr_val - x500_val
                ratio_x500 = curr_val / x500_val if x500_val > 0 else 0
                
                print(f"  {name}: USD={usd_val:.12f}, X500={x500_val:.12f}, Current={curr_val:.12f}")
                print(f"       Diff from USD: {diff_usd:+.12f}, Diff from X500: {diff_x500:+.12f}, Scale: {ratio_x500:.4f}x")
    
    # ==================== 总质量汇总 ====================
    print(f"\n{'─'*120}")
    print(f"{'TOTAL MASS SUMMARY':^120}")
    print(f"{'─'*120}")
    
    total_mass_usd = default_mass.sum()
    total_mass_curr = mass_current.sum()
    total_diff = total_mass_curr - total_mass_usd
    total_ratio = total_mass_curr / total_mass_usd if total_mass_usd > 0 else 0
    
    print(f"  USD Default Total:      {total_mass_usd:>15.6f} kg")
    print(f"  Current Total:          {total_mass_curr:>15.6f} kg")
    print(f"  Difference:             {total_diff:>+15.6f} kg ({total_diff/total_mass_usd*100:+.2f}%)")
    print(f"  Scale Factor:           {total_ratio:>15.4f}x")
    
    print_separator("=", 120)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Main function."""
    
    # Override number of environments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    
    # Print X500 standard parameters
    print_x500_parameters()
    
    # Create environment
    print_separator()
    print(f"Creating environment: {args_cli.task}")
    print(f"Number of environments: {env_cfg.scene.num_envs}")
    print_separator()
    
    # Create environment
    if isinstance(env_cfg, DirectMARLEnvCfg):
        env_cfg.scene.num_envs = args_cli.num_envs
        env = gym.make(args_cli.task, cfg=env_cfg)
    else:
        env = gym.make(args_cli.task, cfg=env_cfg)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
    
    # Wrap environment for RSL-RL
    env = RslRlVecEnvWrapper(env)
    
    print("\n✓ Environment created successfully!")
    
    # Print initial state
    print_separator()
    print("INITIAL STATE (after environment creation with 'startup' mode randomization)")
    print_separator()
    print_body_comparison(env, env_idx=0, reset_count=0)
    
    # Test multiple resets
    for i in range(1, args_cli.num_resets + 1):
        print(f"\n\n")
        print_separator()
        print(f"RESET #{i}")
        print_separator()
        
        # Perform reset
        obs, info = env.reset()
        
        # Let simulation run a few steps to ensure reset is complete
        for _ in range(5):
            action = torch.zeros(env.num_envs, env.num_actions, device=env.device)
            obs, reward, dones, info = env.step(action)
        
        # Print comparison
        print_body_comparison(env, env_idx=0, reset_count=i)
    
    # Close environment
    print_separator()
    print("Closing environment...")
    env.close()
    print("✓ Test completed successfully!")
    print_separator()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
