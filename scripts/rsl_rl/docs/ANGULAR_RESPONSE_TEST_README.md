# 角速度响应测试工具

## 概述

这些脚本用于测试和分析无人机的角速度响应特性，帮助进行 sim2real 调优。

## 文件说明

- `test_angular_response.py` - 主测试脚本，运行策略并记录角速度数据
- `plot_angular_response.py` - 数据可视化脚本，绘制响应曲线
- `angular_response_test.npz` - 测试数据（自动生成）

## 使用方法

### 1. 运行测试

```bash
cd /workspace/isaac/isaac_drone_ctrl

# 使用最新checkpoint
python scripts/rsl_rl/test_angular_response.py

# 指定checkpoint
python scripts/rsl_rl/test_angular_response.py \
    --checkpoint logs/rsl_rl/drone_pos_ctrl/2024-12-24_10-30-00/model_5000.pt

# 自定义测试参数
python scripts/rsl_rl/test_angular_response.py \
    --hover_height 2.0 \
    --test_duration 15.0 \
    --headless
```

### 2. 可视化结果

```bash
# 绘制响应曲线
python scripts/plot_angular_response.py logs/rsl_rl/drone_pos_ctrl/*/angular_response_test.npz

# 包含详细指标分析
python scripts/plot_angular_response.py \
    logs/rsl_rl/drone_pos_ctrl/*/angular_response_test.npz \
    --metrics
```

### 3. ROS2 实时监控（可选）

如果安装了 ROS2，数据会自动发布到以下 topics：

```bash
# 在另一个终端查看
ros2 topic list
ros2 topic echo /drone/body_rate_cmd
ros2 topic echo /drone/body_rate_actual
ros2 topic echo /drone/body_rate_error

# 使用 rqt_plot 可视化
rqt_plot /drone/body_rate_cmd/data[0]:data[1]:data[2] \
         /drone/body_rate_actual/data[0]:data[1]:data[2]
```

## 输出说明

### 测试脚本输出

```
================================================================================
  Angular Velocity Response Test
================================================================================
Target Position: [0. 0. 1.5]
Test Duration: 10.0s
Publishing to ROS2: True
================================================================================

    Time | Cmd Roll  Cmd Pitch   Cmd Yaw | Act Roll Act Pitch  Act Yaw |     Error
------------------------------------------------------------------------------------------------------------------------
    0.50 |     0.523     -0.142     0.089 |    0.498    -0.138     0.085 |     0.0312
    1.00 |     0.789      0.234    -0.156 |    0.771     0.229    -0.152 |     0.0287
    ...

================================================================================
  Test Summary
================================================================================
Mean Tracking Error: 0.0298 rad/s
Max Tracking Error: 0.0876 rad/s
Std Tracking Error: 0.0142 rad/s

Data saved to: logs/rsl_rl/drone_pos_ctrl/2024-12-24_10-30-00/angular_response_test.npz
================================================================================
```

### 绘图输出

生成包含以下子图的图表：
1. **Roll 轴响应** - 指令 vs 实际
2. **Pitch 轴响应** - 指令 vs 实际
3. **Yaw 轴响应** - 指令 vs 实际
4. **总跟踪误差** - 三轴误差的范数

每个子图包含：
- 均值误差
- 最大误差
- 标准差

### 指标分析输出

使用 `--metrics` 选项时，会计算：

```
================================================================================
  Response Metrics Analysis
================================================================================

Roll Axis:
----------------------------------------
  Settling Time (2%): 0.156 s
  Rise Time (10-90%): 0.089 s
  Overshoot: 12.3%
  Mean Tracking Error: 0.0312 rad/s
  Max Tracking Error: 0.0876 rad/s
  RMS Tracking Error: 0.0398 rad/s

Pitch Axis:
----------------------------------------
  ...
```

## 数据格式

保存的 `.npz` 文件包含：

```python
data = np.load('angular_response_test.npz')
# data['time']            # shape: (N,) - 时间戳
# data['commanded_rate']  # shape: (N, 3) - 指令角速度 [roll, pitch, yaw]
# data['actual_rate']     # shape: (N, 3) - 实际角速度 [roll, pitch, yaw]
# data['actions']         # shape: (N, 4) - 原始动作 [throttle, roll, pitch, yaw]
# data['positions']       # shape: (N, 3) - 位置 [x, y, z]
```

## 使用场景

### 1. 系统辨识

运行测试并分析响应曲线，估计：
- 固有频率 ω_n
- 阻尼比 ζ
- 系统延迟

### 2. 控制器调优

对比不同参数配置的响应：

```bash
# 测试配置 A
python scripts/rsl_rl/test_angular_response.py --checkpoint model_A.pt
mv logs/.../angular_response_test.npz logs/.../response_config_A.npz

# 测试配置 B
python scripts/rsl_rl/test_angular_response.py --checkpoint model_B.pt
mv logs/.../angular_response_test.npz logs/.../response_config_B.npz

# 对比
python scripts/plot_angular_response.py logs/.../response_config_A.npz
python scripts/plot_angular_response.py logs/.../response_config_B.npz
```

### 3. Sim2Real 验证

1. 在仿真中运行测试
2. 在真实无人机上执行相同的测试序列
3. 对比响应曲线
4. 调整仿真参数以匹配真实响应

## 技术细节

### 角速度提取

脚本从 `ControlAction` 的 `body_rate` 控制模式中提取：

```python
# 指令角速度
max_rates = control_action.cfg.max_body_rate  # (roll, pitch, yaw)
commanded_rate = raw_action[1:] * max_rates

# 实际角速度
actual_rate = robot.data.root_ang_vel_b  # 来自物理引擎
```

### ROS2 消息格式

所有 topics 使用 `std_msgs/Float64MultiArray`：
- `/drone/body_rate_cmd` - [roll_rate, pitch_rate, yaw_rate] (rad/s)
- `/drone/body_rate_actual` - [roll_rate, pitch_rate, yaw_rate] (rad/s)
- `/drone/body_rate_error` - [roll_error, pitch_error, yaw_error] (rad/s)
- `/drone/action` - [throttle, roll_cmd, pitch_cmd, yaw_cmd] (normalized)

## 故障排除

### 问题：找不到 checkpoint

```bash
# 手动指定路径
python scripts/rsl_rl/test_angular_response.py \
    --checkpoint /absolute/path/to/model.pt
```

### 问题：ROS2 未安装

脚本会自动检测并禁用 ROS2 功能，数据仍会保存到文件。

### 问题：测试时无人机不稳定

调整悬停高度或测试时长：

```bash
python scripts/rsl_rl/test_angular_response.py \
    --hover_height 1.0 \
    --test_duration 5.0
```

## 参考

相关文件：
- 控制动作定义：`tasks/drone_racer/mdp/actions.py`
- 环境配置：`tasks/drone_racer/drone_pos_ctrl_env_cfg.py`
- 动力学模型：`dynamics/angular_velocity.py`

相关文档：
- [Isaac Lab Documentation](https://isaac-sim.github.io/IsaacLab/)
- [RSL-RL Documentation](https://github.com/leggedrobotics/rsl_rl)
