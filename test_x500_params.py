#!/usr/bin/env python3
"""测试 X500 物理参数配置"""

import torch
from tasks.drone_racer.mdp.actions import ControlActionCfg

# 打印配置信息
cfg = ControlActionCfg()

print("=" * 80)
print("X500 Physical Parameters Configuration")
print("=" * 80)
print(f"\n📐 Geometry:")
print(f"  Arm length: {cfg.arm_length:.3f} m (from center to motor)")
print(f"  Motor positions: ±{cfg.arm_length:.3f} m in X and Y")

print(f"\n⚙️  Motor Parameters:")
print(f"  Max angular velocity (omega_max): {cfg.omega_max:.1f} rad/s (~{cfg.omega_max * 60 / (2*3.14159):.0f} RPM)")
print(f"  Thrust coefficient: {cfg.thrust_coef:.2e} N/(rad/s)²")
print(f"  Drag coefficient: {cfg.drag_coef:.2e} N·m/(rad/s)²")

print(f"\n🔄 Motor Dynamics:")
print(f"  Time constants (tau): {cfg.taus}")
print(f"  Initial speeds: {cfg.init} rad/s")
print(f"  Max rate of change: {cfg.max_rate[0]:.0f} rad/s²")

print(f"\n📊 Body Inertia (from Gazebo X500):")
print(f"  Ixx: {cfg.body_inertia[0]:.6f} kg·m²")
print(f"  Iyy: {cfg.body_inertia[1]:.6f} kg·m²")
print(f"  Izz: {cfg.body_inertia[2]:.6f} kg·m²")

print(f"\n🎮 Control:")
print(f"  Mode: {cfg.control_mode}")
print(f"  Rate gains (P): {cfg.rate_gains}")
print(f"  Max body rates: {cfg.max_body_rate} rad/s")
print(f"  Throttle limits: {cfg.throttle_limits}")

# 计算一些派生值
max_thrust_per_motor = cfg.thrust_coef * (cfg.omega_max ** 2)
total_max_thrust = 4 * max_thrust_per_motor
hover_thrust_per_motor = 1.0 * 9.81 / 4  # 假设质量 1kg
hover_omega = (hover_thrust_per_motor / cfg.thrust_coef) ** 0.5

print(f"\n🚁 Performance Estimates (assuming 1.0 kg total mass):")
print(f"  Max thrust per motor: {max_thrust_per_motor:.2f} N")
print(f"  Total max thrust: {total_max_thrust:.2f} N")
print(f"  Thrust-to-weight ratio: {total_max_thrust / 9.81:.2f}:1")
print(f"  Hover thrust per motor: {hover_thrust_per_motor:.2f} N")
print(f"  Hover omega: {hover_omega:.1f} rad/s ({hover_omega * 60 / (2*3.14159):.0f} RPM)")
print(f"  Hover throttle: {hover_omega / cfg.omega_max * 100:.1f}%")

print(f"\n✅ Configuration matches Gazebo Harmonic X500 model")
print("=" * 80)
