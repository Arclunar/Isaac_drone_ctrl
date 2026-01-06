#!/usr/bin/env python3
# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""通用训练测试脚本。

这个脚本用于测试训练过程中的各种功能，使用与 train.py 完全相同的配置。
主要区别：
- 强制使用少量环境（默认1个）
- 不实际进行训练，只测试环境初始化和 reset
- 输出详细的调试信息
- 方便测试域随机化等功能

使用方法:
    python scripts/rsl_rl/test_training.py --task Isaac-Drone-Position-Control-v0
    python scripts/rsl_rl/test_training.py --task Isaac-Drone-Position-Control-v0 --num_envs 4
    python scripts/rsl_rl/test_training.py --task Isaac-Drone-Position-Control-v0 --test domain_randomization
"""

import argparse
import sys
import time
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# 添加命令行参数
parser = argparse.ArgumentParser(description="Test training environment and features.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to test (default: 1).")
parser.add_argument("--test", type=str, default="domain_randomization", 
                   choices=["domain_randomization"], 
                   help="Test mode: domain_randomization (default).")
parser.add_argument("--num_resets", type=int, default=5, help="Number of resets to test (default: 5).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")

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
from datetime import datetime

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import tasks  # noqa: F401


def print_separator(char="=", length=100):
    """打印分隔线"""
    print("\n" + char * length + "\n")


def print_mass_inertia_info(env, env_idx=0, reset_count=0):
    """打印质量和惯量信息
    
    Args:
        env: 环境实例
        env_idx: 环境索引
        reset_count: Reset 计数
    """
    robot = env.unwrapped.scene["robot"]
    
    # 获取物理属性
    masses = robot.root_physx_view.get_masses()
    mass_env = masses[env_idx].cpu().numpy()
    
    inertias = robot.root_physx_view.get_inertias()
    inertia_env = inertias[env_idx].cpu().numpy()
    
    # 获取默认值
    default_mass = robot.data.default_mass[env_idx].cpu().numpy()
    default_inertia = robot.data.default_inertia[env_idx].cpu().numpy()
    
    print(f"{'='*100}")
    print(f"  Robot Physical Properties - Env {env_idx} - Reset #{reset_count}")
    print(f"{'='*100}")
    
    # 显示每个 body 的信息
    body_names = robot.body_names if hasattr(robot, 'body_names') else [f"body_{i}" for i in range(robot.num_bodies)]
    
    for body_idx in range(robot.num_bodies):
        body_name = body_names[body_idx] if body_idx < len(body_names) else 'unknown'
        
        print(f"\n{'─'*100}")
        print(f"  Body {body_idx}: {body_name}")
        print(f"{'─'*100}")
        
        # 质量信息
        current_mass = mass_env[body_idx]
        default_mass_val = default_mass[body_idx]
        mass_ratio = current_mass / default_mass_val if default_mass_val != 0 else 0
        mass_diff = current_mass - default_mass_val
        
        print(f"  Mass:")
        print(f"    Current:     {current_mass:.6f} kg")
        print(f"    Default:     {default_mass_val:.6f} kg")
        print(f"    Difference:  {mass_diff:+.6f} kg ({mass_diff/default_mass_val*100:+.2f}%)")
        print(f"    Ratio:       {mass_ratio:.4f}x")
        
        # 检查是否被随机化
        if abs(mass_diff) > 1e-6:
            print(f"    Status:      ✓ RANDOMIZED")
        else:
            print(f"    Status:      ✗ NOT RANDOMIZED (same as default)")
        
        # 惯量信息
        inertia_current = inertia_env[body_idx]
        inertia_default = default_inertia[body_idx]
        
        print(f"\n  Inertia (kg·m²):")
        print(f"    Component    Current          Default          Difference       Ratio")
        print(f"    ─────────────────────────────────────────────────────────────────────────")
        
        components = ['Ixx', 'Iyy', 'Izz', 'Ixy', 'Ixz', 'Iyz']
        for i, comp in enumerate(components[:6]):  # 只显示前6个分量
            curr = inertia_current[i]
            defa = inertia_default[i]
            diff = curr - defa
            ratio = curr / defa if abs(defa) > 1e-10 else 0
            
            print(f"    {comp:<12} {curr:>15.8f}  {defa:>15.8f}  {diff:>+15.8f}  {ratio:>6.4f}x")
    
    # 总质量
    print(f"\n{'─'*100}")
    print(f"  Total Mass Summary:")
    print(f"{'─'*100}")
    total_mass_current = mass_env.sum()
    total_mass_default = default_mass.sum()
    total_diff = total_mass_current - total_mass_default
    total_ratio = total_mass_current / total_mass_default if total_mass_default != 0 else 0
    
    print(f"  Current Total:  {total_mass_current:.6f} kg")
    print(f"  Default Total:  {total_mass_default:.6f} kg")
    print(f"  Difference:     {total_diff:+.6f} kg ({total_diff/total_mass_default*100:+.2f}%)")
    print(f"  Ratio:          {total_ratio:.4f}x")
    
    print(f"{'='*100}\n")


def test_domain_randomization(env, num_resets):
    """测试域随机化功能
    
    Args:
        env: 环境实例
        num_resets: 测试的 reset 次数
    """
    print_separator()
    print("TEST MODE: Domain Randomization")
    print(f"Number of resets to test: {num_resets}")
    print(f"Number of environments: {env.unwrapped.num_envs}")
    print_separator()
    
    # 初始状态（启动时的随机化）
    print("=" * 100)
    print("INITIAL STATE (after environment creation with 'startup' mode randomization)")
    print("=" * 100)
    print_mass_inertia_info(env, env_idx=0, reset_count=0)
    
    # 执行多次 reset 测试
    for i in range(1, num_resets + 1):
        print(f"\n\nPerforming reset #{i}...")
        print("-" * 100)
        
        # 执行 reset
        obs, info = env.reset()
        
        # 让仿真运行几步，确保 reset 完全生效
        for _ in range(5):
            # 获取正确的 action 维度
            if hasattr(env, 'num_actions'):
                action_dim = env.num_actions
            elif hasattr(env.unwrapped, 'num_actions'):
                action_dim = env.unwrapped.num_actions
            else:
                action_dim = env.action_space.shape[-1]
            
            actions = torch.zeros(env.unwrapped.num_envs, action_dim, device=env.unwrapped.device)
            env.step(actions)
        
        print(f"Reset #{i} completed!")
        
        # 打印第一个环境的物理属性
        print_mass_inertia_info(env, env_idx=0, reset_count=i)
        
        # 如果有多个环境，也打印其他环境的摘要
        if env.unwrapped.num_envs > 1:
            print("\n" + "─" * 100)
            print("  Other Environments Summary:")
            print("─" * 100)
            robot = env.unwrapped.scene["robot"]
            masses = robot.root_physx_view.get_masses()
            default_masses = robot.data.default_mass
            
            for env_idx in range(1, min(env.unwrapped.num_envs, 5)):  # 最多显示前5个环境
                mass_env = masses[env_idx].cpu().numpy()
                default_mass = default_masses[env_idx].cpu().numpy()
                body_mass = mass_env[0]
                default_body_mass = default_mass[0]
                diff = body_mass - default_body_mass
                
                print(f"  Env {env_idx}: Body mass = {body_mass:.6f} kg (default: {default_body_mass:.6f} kg, diff: {diff:+.6f} kg)")
            
            if env.unwrapped.num_envs > 5:
                print(f"  ... and {env.unwrapped.num_envs - 5} more environments")
        
        # 短暂延迟，便于观察
        time.sleep(0.3)
    
    # 总结
    print_separator()
    print("=" * 100)
    print("TEST SUMMARY")
    print("=" * 100)
    print(f"Total resets performed: {num_resets}")
    print(f"Environments tested: {env.unwrapped.num_envs}")
    print("\nExpected behavior:")
    print("  - 'body' component (Body 0) should have DIFFERENT mass values after each reset")
    print("  - Mass should be in configured range (e.g., [0.4, 0.6] kg)")
    print("  - Props (Body 1-4) should keep DEFAULT mass values (NOT randomized)")
    print("  - Total mass should vary due to body mass changes")
    print("\nIf you see:")
    print("  ✓ Body 0 mass changes: Randomization is WORKING")
    print("  ✗ Body 0 mass same:     Randomization is NOT WORKING")
    print("  ✓ Props mass constant:  Isolation is WORKING")
    print("  ✗ Props mass changes:   Isolation is BROKEN (props affected)")
    print("=" * 100)
    print_separator()


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """测试训练环境的各种功能。
    
    这个函数使用与 train.py 完全相同的配置加载方式。
    """
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    
    # 强制使用指定的环境数量（用于测试）
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # set the environment seed
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed
    
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    
    # 打印配置信息
    print_separator()
    print("TRAINING TEST CONFIGURATION")
    print_separator()
    print(f"Task:              {args_cli.task}")
    print(f"Test Mode:         {args_cli.test}")
    print(f"Num Envs:          {env_cfg.scene.num_envs}")
    print(f"Device:            {env_cfg.sim.device}")
    print(f"Seed:              {env_cfg.seed}")
    print_separator()
    
    # 打印事件配置信息
    print("Environment Event Configuration:")
    print("-" * 100)
    if hasattr(env_cfg, 'events'):
        event_terms = env_cfg.events.__dict__
        has_events = False
        for event_name, event_cfg in event_terms.items():
            if event_cfg is not None and hasattr(event_cfg, 'func'):
                has_events = True
                print(f"  {event_name}:")
                print(f"    Function: {event_cfg.func.__name__}")
                print(f"    Mode:     {event_cfg.mode}")
                if hasattr(event_cfg, 'params'):
                    print(f"    Params:   {event_cfg.params}")
        if not has_events:
            print("  No events configured")
    else:
        print("  No events module found")
    print("-" * 100)
    print_separator()
    
    # 创建环境
    print("Creating environment...")
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    # convert to single-agent instance if required
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    
    print("Environment created successfully!")
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space:      {env.action_space}")
    print_separator()
    
    # 根据测试模式执行不同的测试
    if args_cli.test == "domain_randomization":
        test_domain_randomization(env, args_cli.num_resets)
    else:
        print(f"[ERROR] Unknown test mode: {args_cli.test}")
        return
    
    # 关闭环境
    env.close()
    print("\nTest completed!")


if __name__ == "__main__":
    try:
        # run the main function
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
    except Exception as e:
        print(f"\n\nError during test: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # close sim app
        simulation_app.close()
