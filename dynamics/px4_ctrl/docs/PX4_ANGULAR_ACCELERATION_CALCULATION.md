# PX4 角加速度计算详解

## 概述

PX4 中的角加速度 (angular acceleration) 不是由 IMU 硬件直接测量的，而是通过**数值微分角速度**并**低通滤波**得到的。这个处理在 `VehicleAngularVelocity` 模块中完成。

## 关键代码位置

文件：`src/modules/sensors/vehicle_angular_velocity/VehicleAngularVelocity.cpp`

## 计算流程

### 1. 核心算法（第 770-782 行）

```cpp
float VehicleAngularVelocity::FilterAngularAcceleration(int axis, float inverse_dt_s, float data[], int N)
{
    // 角加速度：微分 & 应用低通滤波 (IMU_DGYRO_CUTOFF)
    float angular_acceleration_filtered = 0.f;

    for (int n = 0; n < N; n++) {
        // 步骤 1: 数值微分计算角加速度
        const float angular_acceleration = (data[n] - _angular_velocity_raw_prev(axis)) * inverse_dt_s;
        
        // 步骤 2: 应用低通滤波器
        angular_acceleration_filtered = _lp_filter_acceleration[axis].update(angular_acceleration);
        
        // 步骤 3: 保存当前值用于下次微分
        _angular_velocity_raw_prev(axis) = data[n];
    }

    return angular_acceleration_filtered;
}
```

### 2. 详细步骤

#### 步骤 1: 数值微分

```cpp
angular_acceleration = (ω_current - ω_previous) / dt
```

其中：
- `ω_current = data[n]`: 当前角速度样本
- `ω_previous = _angular_velocity_raw_prev(axis)`: 上一次的角速度
- `inverse_dt_s = 1/dt`: 采样频率的倒数

**数学表达**：
```
α = dω/dt ≈ Δω/Δt = (ω[k] - ω[k-1]) / dt
```

#### 步骤 2: 低通滤波

为什么需要滤波？
- 数值微分会**放大噪声**
- 陀螺仪测量本身含有高频噪声
- 微分后噪声被放大，必须滤波

**低通滤波器配置**：
```cpp
// 参数：IMU_DGYRO_CUTOFF
// 默认值：通常为 30-80 Hz
_lp_filter_acceleration[axis].setCutoffFreq(_filter_sample_rate_hz, _param_imu_dgyro_cutoff.get())
```

### 3. 参数说明

| 参数 | 说明 | 典型值 | 作用 |
|------|------|--------|------|
| `IMU_DGYRO_CUTOFF` | D项低通滤波截止频率 | 30-80 Hz | 过滤角加速度噪声 |
| `_filter_sample_rate_hz` | IMU 采样率 | 1000-8000 Hz | 数值微分的时间间隔 |
| `inverse_dt_s` | 采样周期倒数 | = sample_rate | 微分计算的缩放因子 |

### 4. 完整数据流

```
原始陀螺仪数据 (sensor_gyro)
    ↓
[校准 & 单位转换]
    ↓
角速度 ω (rad/s)
    ↓
[数值微分] α = (ω[k] - ω[k-1]) / dt
    ↓
原始角加速度 (含噪声)
    ↓
[低通滤波] IMU_DGYRO_CUTOFF
    ↓
滤波后角加速度
    ↓
[坐标旋转] 传感器坐标系 → 机体坐标系
    ↓
最终角加速度 (xyz_derivative)
    ↓
[发布] vehicle_angular_velocity.xyz_derivative
    ↓
[使用] Rate Controller D项
```

## 为什么不直接用陀螺仪硬件输出？

### 问题 1: 大多数 IMU 不提供角加速度

常见的 IMU（如 ICM42688、BMI088）只提供：
- 角速度 (gyroscope)
- 线加速度 (accelerometer)

**没有直接的角加速度输出**。

### 问题 2: 即使有，也需要后处理

少数高端 IMU 可能内部计算角加速度，但 PX4 仍然：
1. 自己计算以保持一致性
2. 应用自己的滤波参数
3. 确保与角速度数据同步

## 数值微分的挑战

### 噪声放大

微分操作对噪声极其敏感：

```python
# 假设角速度测量噪声为 ±0.01 rad/s
# 采样率 1000 Hz, dt = 0.001 s

noise_amplification = noise / dt = 0.01 / 0.001 = 10 rad/s²

# 微分将噪声放大了 1000 倍！
```

### 解决方案：低通滤波

PX4 使用一阶低通滤波器：

```cpp
// 低通滤波器传递函数
H(s) = ωc / (s + ωc)

其中 ωc = 2π * fc (fc 是截止频率 IMU_DGYRO_CUTOFF)
```

**滤波效果**：
- 保留低频有效信号（真实角加速度）
- 衰减高频噪声
- 引入小的相位延迟（可接受）

## 实际应用示例

### 采样率 1000 Hz 的情况

```cpp
// 时间步长
dt = 0.001 s  (1 kHz)

// 角速度样本序列
ω[k-1] = 0.100 rad/s
ω[k]   = 0.105 rad/s

// 计算原始角加速度
α_raw = (0.105 - 0.100) / 0.001 = 5.0 rad/s²

// 应用低通滤波 (截止频率 50 Hz)
α_filtered = LPF_50Hz(α_raw)
```

### FIFO 批处理模式

PX4 支持 FIFO 模式，一次处理多个样本：

```cpp
float data[] = {ω[0], ω[1], ω[2], ..., ω[N-1]};  // N个样本

for (int n = 0; n < N; n++) {
    α = (data[n] - ω_prev) / dt;
    α_filtered = LPF.update(α);
    ω_prev = data[n];
}
```

这提高了效率，减少了中断次数。

## 参数调优指南

### `IMU_DGYRO_CUTOFF` 的选择

| 截止频率 | 优点 | 缺点 | 适用场景 |
|---------|------|------|---------|
| 低 (20-30 Hz) | 噪声小，平滑 | 响应慢，延迟大 | 大型无人机，慢速飞行 |
| 中 (40-60 Hz) | 平衡 | 中等 | 大多数四旋翼 |
| 高 (70-100 Hz) | 响应快 | 噪声大 | 竞速无人机，快速机动 |

### 调优步骤

1. **从默认值开始**（通常 50 Hz）
2. **查看振荡**：
   - 如果控制有高频振荡 → 降低截止频率
   - 如果响应慢、过冲 → 提高截止频率
3. **检查日志**：
   ```
   vehicle_angular_velocity.xyz_derivative[0]  # Roll 角加速度
   vehicle_angular_velocity.xyz_derivative[1]  # Pitch 角加速度
   vehicle_angular_velocity.xyz_derivative[2]  # Yaw 角加速度
   ```

## 在 Isaac Lab 中的实现

### 对比 PX4 实现

你的 `px4_rate_controller.py` 可以采用类似方法：

```python
class PX4RateController:
    def __init__(self, ...):
        # 低通滤波器用于角加速度
        self.lp_filter_accel = [
            LowPassFilter(cutoff_freq=50.0, sample_rate=1000.0)
            for _ in range(3)
        ]
        self._angular_vel_prev = torch.zeros(num_envs, 3)
    
    def compute_angular_acceleration(self, angular_vel, dt):
        """计算并滤波角加速度"""
        # 数值微分
        angular_accel_raw = (angular_vel - self._angular_vel_prev) / dt
        
        # 低通滤波
        angular_accel_filtered = torch.zeros_like(angular_accel_raw)
        for axis in range(3):
            angular_accel_filtered[:, axis] = self.lp_filter_accel[axis].update(
                angular_accel_raw[:, axis]
            )
        
        # 保存用于下次微分
        self._angular_vel_prev = angular_vel.clone()
        
        return angular_accel_filtered
    
    def update(self, rate_setpoint, rate, dt):
        # 计算角加速度
        angular_accel = self.compute_angular_acceleration(rate, dt)
        
        # 计算误差
        error = rate_setpoint - rate
        
        # PID 计算
        torque = (
            self.p_gain * error +
            self.i_gain * self._integral +
            -self.d_gain * angular_accel +  # 注意负号！
            self.ff_gain * rate_setpoint
        )
        
        return torque
```

### 简化版（仿真环境）

如果你的仿真环境**已经提供低噪声的角速度**，可以简化：

```python
def update(self, rate_setpoint, rate, dt):
    # 简单数值微分（假设噪声已被仿真器过滤）
    angular_accel = (rate - self._rate_prev) / dt
    self._rate_prev = rate.clone()
    
    # PID
    error = rate_setpoint - rate
    torque = (
        self.p_gain * error +
        self.i_gain * self._integral -
        self.d_gain * angular_accel +
        self.ff_gain * rate_setpoint
    )
    
    return torque
```

## 总结

### PX4 角加速度计算方法

1. **数值微分**: `α = (ω[k] - ω[k-1]) / dt`
2. **低通滤波**: 使用 `IMU_DGYRO_CUTOFF` 参数滤波
3. **坐标旋转**: 传感器坐标系 → 机体坐标系
4. **发布使用**: 提供给 Rate Controller 的 D 项

### 关键优势

- ✅ 不依赖硬件特定功能
- ✅ 可调节滤波参数
- ✅ 与角速度数据完美同步
- ✅ 适用于所有 IMU 型号

### 关键参数

- `IMU_DGYRO_CUTOFF`: D 项滤波截止频率（30-80 Hz）
- 采样率: IMU 采样频率（1000-8000 Hz）
- 滤波器类型: 一阶低通滤波器

### 实现要点

1. 使用数值微分计算原始角加速度
2. 必须应用低通滤波以减少噪声
3. D 项使用时要加负号：`-K_d * angular_accel`
4. 保存上一次角速度用于下次微分

---

**参考文件**：
- `PX4-Autopilot/src/modules/sensors/vehicle_angular_velocity/VehicleAngularVelocity.cpp`
- `PX4-Autopilot/src/lib/rate_control/rate_control.cpp`
