# PX4-Style Control System for Isaac Drone Control

本文档介绍如何使用基于PX4的角速度控制器、控制分配和电机模型系统。

## 📁 文件结构

```
dynamics/
├── px4_rate_controller.py      # PX4风格的PID角速度控制器
├── px4_allocation.py            # 基于旋翼几何的控制分配器
├── px4_motor.py                 # 增强型电机动力学模型
├── px4_control_pipeline.py      # 完整的控制管道
├── example_px4_pipeline.py      # 使用示例
└── config/                      # 配置文件夹
    ├── __init__.py
    ├── robot_config/            # 机器人物理参数配置
    │   ├── quad_config.py       # 四旋翼配置
    │   └── __init__.py
    └── control_config/          # 控制器参数配置
        ├── px4_control_cfg.py   # PX4控制参数
        └── __init__.py
```

## 🚀 快速开始

### 方法1: 使用预定义配置（推荐）

```python
import torch
from dynamics import PX4ControlPipeline

# 创建控制管道（使用配置文件）
pipeline = PX4ControlPipeline.from_config(
    num_envs=4,
    dt=0.01,  # 100 Hz
    robot_config_name="generic_quad",  # 或 "crazyflie", "racing", "large_quad"
    device="cuda",
)

# 使用控制管道
forces, torques = pipeline.compute(
    desired_rates=desired_body_rates,    # (num_envs, 3) [rad/s]
    current_rates=current_body_rates,    # (num_envs, 3) [rad/s]
    angular_accel=angular_acceleration,  # (num_envs, 3) [rad/s^2]
    desired_thrust=total_thrust,         # (num_envs,) [N]
)
```

### 方法2: 手动配置

```python
from dynamics import PX4ControlPipeline

# 手动定义配置
config = PX4ControlPipeline.create_default_quad_x_config(
    arm_length=0.17,
    mass=1.0,
    max_thrust_per_motor=5.0,
)

pipeline = PX4ControlPipeline(
    num_envs=4,
    dt=0.01,
    rate_controller_config=config['rate_controller_config'],
    allocation_config=config['allocation_config'],
    motor_config=config['motor_config'],
    device="cuda",
)
```

## 📝 配置文件说明

### 机器人配置 (`dynamics/config/robot_config/quad_config.py`)

包含无人机的物理参数：

```python
@dataclass
class BaseQuadRotorConfig:
    # 基本参数
    name: str = "base_quadrotor"
    mass: float = 1.0                    # 质量 [kg]
    arm_length: float = 0.17             # 电机到中心距离 [m]
    inertia: List[float] = [0.01, 0.01, 0.02]  # 惯性张量 [kg*m^2]
    
    # 旋翼配置
    num_motors: int = 4
    rotor_configuration: str = "quad_x"  # "quad_x" 或 "quad_plus"
    thrust_coef: float = 1.0             # 归一化推力系数
    moment_ratio: float = 0.016          # 力矩/推力比
    
    # 电机参数
    max_thrust_per_motor: float = 5.0   # 单电机最大推力 [N]
    motor_time_constant_increasing: float = 0.02  # 上升时间常数 [s]
    motor_time_constant_decreasing: float = 0.01  # 下降时间常数 [s]
    motor_thrust_constant: float = 1e-5  # RPM模式: F = k_t * ω^2
```

**预定义配置:**
- `GenericQuadConfig`: 通用1kg四旋翼
- `CrazyflieConfig`: Crazyflie 2.x微型四旋翼
- `RacingDroneConfig`: 250mm竞速无人机
- `LargeQuadConfig`: 3kg大型四旋翼（类似DJI F550）

### 控制配置 (`dynamics/config/control_config/px4_control_cfg.py`)

包含控制器增益和参数：

```python
@dataclass
class RateControllerConfig:
    # PID增益 [roll, pitch, yaw]
    p_gains: List[float] = [0.15, 0.15, 0.30]
    i_gains: List[float] = [0.20, 0.20, 0.10]
    d_gains: List[float] = [0.003, 0.003, 0.001]
    i_limits: List[float] = [0.3, 0.3, 0.4]
    
@dataclass
class MotorModelConfig:
    use_motor_model: bool = True
    use_rps: bool = True              # 使用RPM模式
    integration_scheme: str = 'rk4'   # 'euler' 或 'rk4'
    
@dataclass
class ControlAllocationConfig:
    rotor_type: str = "quad_x"
    arm_length: float = 0.17
    thrust_coef: float = 1.0
    moment_ratio: float = 0.016
```

## 🔧 自定义配置

### 添加新的机器人配置

在 `dynamics/config/robot_config/quad_config.py` 中添加：

```python
@dataclass
class MyCustomDroneConfig(BaseQuadRotorConfig):
    """我的自定义无人机配置"""
    
    name: str = "my_custom_drone"
    mass: float = 0.8
    arm_length: float = 0.15
    inertia: List[float] = field(default_factory=lambda: [0.008, 0.008, 0.015])
    
    max_thrust_per_motor: float = 4.0
    moment_ratio: float = 0.015
```

然后在 `get_robot_config()` 函数中添加映射：

```python
config_map = {
    # ... 现有配置 ...
    "my_custom": MyCustomDroneConfig,
}
```

### 调整控制器增益

控制器增益会根据惯性自动缩放。如需手动调整，可以：

```python
from dynamics.config import get_control_config

control_cfg = get_control_config("generic_quad")

# 修改增益
control_cfg.rate_controller.p_gains = [0.20, 0.20, 0.35]
control_cfg.rate_controller.i_gains = [0.25, 0.25, 0.15]

# 使用修改后的配置创建管道
# ... (需要手动构建配置字典)
```

## 🎯 控制管道详解

完整的控制流程：

```
desired_rates → [Rate Controller] → desired_torques
                                          ↓
                    desired_thrust → [Wrench Builder]
                                          ↓
                                    desired_wrench (6D)
                                          ↓
                              [Control Allocation]
                                          ↓
                            motor_thrust_commands (normalized)
                                          ↓
                                   [Motor Model]
                                          ↓
                             actual_motor_thrusts (N)
                                          ↓
                              [Wrench Computation]
                                          ↓
                        actual_forces, actual_torques
```

### 各模块功能

1. **Rate Controller** (`px4_rate_controller.py`)
   - PID角速度控制
   - 积分抗饱和
   - 基于误差的I项降低
   - 前馈项（可选）

2. **Control Allocation** (`px4_allocation.py`)
   - 基于旋翼几何的效率矩阵
   - 伪逆分配
   - 饱和检测

3. **Motor Model** (`px4_motor.py`)
   - 一阶电机动力学
   - RPM模式和推力模式
   - Euler和RK4积分
   - 不对称时间常数

## 🔍 调试和监控

获取调试信息：

```python
debug_info = pipeline.get_debug_info()

print("Rate error:", debug_info['rate_error'])
print("Desired torques:", debug_info['desired_torques'])
print("Motor commands:", debug_info['motor_commands_normalized'])
print("Actual motor thrust:", debug_info['actual_motor_thrust'])
print("Controller integral:", debug_info['controller_integral'])
```

## 📊 示例运行

运行完整示例：

```bash
cd /workspace/isaac/isaac_drone_ctrl/dynamics
python example_px4_pipeline.py
```

该示例包含：
1. 使用配置文件创建通用四旋翼
2. Crazyflie配置示例
3. 竞速无人机示例
4. 配置对比
5. 时域仿真

## 🚁 可用的机器人配置

| 配置名称 | 关键字 | 质量 | 臂长 | 最大推力 | 推重比 |
|---------|--------|------|------|----------|--------|
| Generic Quad | `"generic_quad"`, `"generic"` | 1.0 kg | 170 mm | 20.0 N | 2.04 |
| Crazyflie 2.x | `"crazyflie"`, `"cf2"` | 27 g | 23 mm | 0.64 N | 2.42 |
| Racing Drone | `"racing"`, `"racing_drone"` | 0.5 kg | 125 mm | 12.0 N | 2.45 |
| Large Quad | `"large_quad"`, `"large"` | 3.0 kg | 275 mm | 40.0 N | 1.36 |

## 🔄 Sim2Real转移

配置文件设计考虑了sim2real转移：

1. **一致的参数**: 配置文件中的参数可以直接用于真实无人机
2. **物理准确**: 电机模型、控制分配基于真实物理
3. **PX4兼容**: 控制器设计与PX4一致，便于参数转移

### 使用真实无人机参数

```python
# 从真实无人机测量或识别参数
real_drone_config = MyRealDroneConfig(
    mass=0.85,  # 实际称重
    arm_length=0.155,  # 实际测量
    inertia=[0.0082, 0.0082, 0.0147],  # 系统辨识
    moment_ratio=0.0158,  # 电机测试获得
    motor_time_constant_increasing=0.018,  # 阶跃响应测试
)

# 使用相同的控制管道
pipeline = PX4ControlPipeline.from_config(...)
```

## ⚙️ 高级功能

### 禁用电机动力学

```python
motor_config = {
    'use_motor_model': False,  # 禁用电机动力学
    # ... 其他参数
}
```

### 更改积分方案

```python
motor_config = {
    'integration_scheme': 'euler',  # 或 'rk4'
    # ... 其他参数
}
```

### 自定义旋翼配置

```python
from dynamics.px4_allocation import PX4ControlAllocation

# 创建自定义旋翼配置
custom_rotor_config = {
    'positions': [[x1, y1, z1], [x2, y2, z2], ...],
    'axes': [[ax1, ay1, az1], [ax2, ay2, az2], ...],
    'thrust_coefs': [ct1, ct2, ...],
    'moment_ratios': [km1, km2, ...],
    'directions': [dir1, dir2, ...],  # +1 or -1
}

allocator = PX4ControlAllocation(
    num_envs=num_envs,
    rotor_config=custom_rotor_config,
    device=device,
)
```

## 📚 参考文献

- PX4 Autopilot: https://github.com/PX4/PX4-Autopilot
- aerial_gym_simulator: https://github.com/ntnu-arl/aerial_gym_simulator

## 🐛 故障排查

### 问题: 控制不稳定

- 检查惯性参数是否正确
- 降低PID增益
- 增加积分限制

### 问题: 电机响应慢

- 减小 `motor_time_constant_increasing`
- 检查 `max_thrust_rate` 是否足够大

### 问题: Import错误

确保从正确的位置导入：

```python
from dynamics import PX4ControlPipeline
from dynamics.config import get_robot_config, get_control_config
```

## 📞 支持

如有问题，请查看示例文件 `example_px4_pipeline.py` 或参考源代码注释。
