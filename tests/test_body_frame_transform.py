#!/usr/bin/env python3
"""
测试机体坐标系转换的正确性

这个脚本通过几个已知的例子来验证世界坐标到机体坐标的转换是否正确。
"""

import torch
import math


def quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Compute quaternion inverse (conjugate for unit quaternions)."""
    return torch.stack([q[0], -q[1], -q[2], -q[3]])


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q."""
    # q is [w, x, y, z], v is [x, y, z]
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    vx, vy, vz = v[0], v[1], v[2]
    
    # Using formula: v' = q * [0, v] * q^-1
    # Simplified for efficiency
    t0 = 2.0 * (qy * vz - qz * vy)
    t1 = 2.0 * (qz * vx - qx * vz)
    t2 = 2.0 * (qx * vy - qy * vx)
    
    return torch.tensor([
        vx + qw * t0 + qy * t2 - qz * t1,
        vy + qw * t1 + qz * t0 - qx * t2,
        vz + qw * t2 + qx * t1 - qy * t0
    ])


def yaw_to_quat(yaw: float) -> torch.Tensor:
    """Convert yaw angle (radians) to quaternion [w, x, y, z]."""
    # Rotation around z-axis
    half_yaw = yaw / 2.0
    return torch.tensor([
        math.cos(half_yaw),  # w
        0.0,                  # x
        0.0,                  # y
        math.sin(half_yaw)    # z
    ])


def test_body_frame_conversion():
    """测试不同场景下的机体坐标系转换"""
    
    print("=" * 80)
    print("机体坐标系转换测试")
    print("=" * 80)
    print("\n坐标系定义:")
    print("  机体坐标系 (FLU):")
    print("    - X轴: 前方 (Forward)")
    print("    - Y轴: 左侧 (Left)")
    print("    - Z轴: 上方 (Up)")
    print("\n  世界坐标系 (NED/ENU):")
    print("    - 假设使用标准世界坐标")
    print()
    
    # 测试案例
    test_cases = [
        {
            "name": "场景1: 无人机朝向正北 (yaw=0°), 目标在前方",
            "drone_pos": torch.tensor([0.0, 0.0, 1.0]),
            "drone_yaw": 0.0,  # 朝向 +X 方向
            "target_pos": torch.tensor([2.0, 0.0, 1.0]),
            "expected_body": torch.tensor([2.0, 0.0, 0.0]),  # 目标在前方
            "description": "目标应该在机体 +X 方向（前方）"
        },
        {
            "name": "场景2: 无人机朝向正北, 目标在左侧",
            "drone_pos": torch.tensor([0.0, 0.0, 1.0]),
            "drone_yaw": 0.0,
            "target_pos": torch.tensor([0.0, 2.0, 1.0]),
            "expected_body": torch.tensor([0.0, 2.0, 0.0]),  # 目标在左侧
            "description": "目标应该在机体 +Y 方向（左侧）"
        },
        {
            "name": "场景3: 无人机朝向正北, 目标在上方",
            "drone_pos": torch.tensor([0.0, 0.0, 1.0]),
            "drone_yaw": 0.0,
            "target_pos": torch.tensor([0.0, 0.0, 3.0]),
            "expected_body": torch.tensor([0.0, 0.0, 2.0]),  # 目标在上方
            "description": "目标应该在机体 +Z 方向（上方）"
        },
        {
            "name": "场景4: 无人机旋转90° (yaw=90°), 目标在世界坐标 +X",
            "drone_pos": torch.tensor([0.0, 0.0, 1.0]),
            "drone_yaw": math.pi / 2,  # 向左转90°，现在朝向 +Y
            "target_pos": torch.tensor([2.0, 0.0, 1.0]),
            "expected_body": torch.tensor([0.0, -2.0, 0.0]),  # 世界+X现在是机体右侧
            "description": "无人机向左转90°后，世界+X方向应该在机体右侧(-Y)"
        },
        {
            "name": "场景5: 无人机旋转180° (yaw=180°), 目标在世界坐标 +X",
            "drone_pos": torch.tensor([0.0, 0.0, 1.0]),
            "drone_yaw": math.pi,  # 向后转180°
            "target_pos": torch.tensor([2.0, 0.0, 1.0]),
            "expected_body": torch.tensor([-2.0, 0.0, 0.0]),  # 世界+X现在是机体后方
            "description": "无人机转180°后，世界+X方向应该在机体后方(-X)"
        },
        {
            "name": "场景6: 复杂场景 - 45°偏航，目标在对角线",
            "drone_pos": torch.tensor([1.0, 1.0, 1.0]),
            "drone_yaw": math.pi / 4,  # 45度
            "target_pos": torch.tensor([3.0, 3.0, 2.0]),
            "expected_body": None,  # 手动计算比较复杂
            "description": "验证坐标转换的一致性"
        },
    ]
    
    all_passed = True
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'=' * 80}")
        print(f"测试 {i}: {test['name']}")
        print(f"{'=' * 80}")
        
        # 提取测试数据
        drone_pos = test['drone_pos']
        drone_yaw = test['drone_yaw']
        target_pos = test['target_pos']
        expected = test['expected_body']
        
        # 转换yaw到四元数
        drone_quat = yaw_to_quat(drone_yaw)
        
        # 计算世界坐标系下的目标向量
        to_target_world = target_pos - drone_pos
        
        # 转换到机体坐标系
        to_target_body = quat_rotate(quat_inv(drone_quat), to_target_world)
        
        # 打印结果
        print(f"  无人机位置 (世界): {drone_pos.numpy()}")
        print(f"  无人机朝向 (yaw):  {math.degrees(drone_yaw):.1f}°")
        print(f"  目标位置 (世界):   {target_pos.numpy()}")
        print(f"  目标向量 (世界):   {to_target_world.numpy()}")
        print(f"  目标向量 (机体):   {to_target_body.numpy()}")
        
        if expected is not None:
            # 计算误差
            error = torch.norm(to_target_body - expected)
            tolerance = 1e-5
            
            print(f"  期望结果 (机体):   {expected.numpy()}")
            print(f"  误差:              {error.item():.6f}")
            
            if error < tolerance:
                print(f"  ✅ 测试通过!")
            else:
                print(f"  ❌ 测试失败! 误差超过阈值 {tolerance}")
                all_passed = False
        else:
            print(f"  ℹ️  {test['description']}")
        
        # 解释结果
        print(f"\n  解释: {test['description']}")
        dx, dy, dz = to_target_body
        print(f"    - dx = {dx:.2f}: 目标在机体{'前方' if dx > 0 else '后方' if dx < 0 else '正侧方'}")
        print(f"    - dy = {dy:.2f}: 目标在机体{'左侧' if dy > 0 else '右侧' if dy < 0 else '正前/后方'}")
        print(f"    - dz = {dz:.2f}: 目标在机体{'上方' if dz > 0 else '下方' if dz < 0 else '同一高度'}")
    
    print(f"\n{'=' * 80}")
    if all_passed:
        print("✅ 所有测试通过! 坐标转换函数正确")
    else:
        print("❌ 部分测试失败! 请检查坐标转换逻辑")
    print(f"{'=' * 80}\n")


def test_visualization_tips():
    """打印如何在仿真中验证的提示"""
    print("\n" + "=" * 80)
    print("如何在仿真中验证:")
    print("=" * 80)
    print("""
1. 启动仿真并观察无人机:
   python scripts/rsl_rl/play.py --task=Isaac-Drone-Position-Control-Play-v0 \\
       --num_envs=1

2. 在仿真界面中:
   - 查看目标点可视化（应该有红色标记）
   - 观察无人机朝向（机头方向）
   
3. 预期行为验证:
   场景A: 目标在无人机前方
     → target_pos_b 中 dx > 0 (正值)
     → 无人机应该向前飞
     
   场景B: 目标在无人机左侧
     → target_pos_b 中 dy > 0 (正值)
     → 无人机应该向左飞
     
   场景C: 目标在无人机上方
     → target_pos_b 中 dz > 0 (正值)
     → 无人机应该上升
     
   场景D: 无人机旋转后
     → 世界坐标中目标固定
     → 机体坐标中目标向量应该随无人机旋转改变

4. 使用调试日志:
   观察输出中的 "[Observation Verification]" 信息
   确认 world → body 转换是否合理

5. 物理检查:
   - 机体坐标系向量长度应该等于世界坐标系向量长度
   - ||to_target_body|| = ||to_target_world||
   - 只是方向改变，距离不变
""")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # 运行测试
    test_body_frame_conversion()
    
    # 打印验证提示
    test_visualization_tips()
