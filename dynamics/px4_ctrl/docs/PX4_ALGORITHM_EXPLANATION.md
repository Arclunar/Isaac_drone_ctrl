# PX4 角速度控制器和控制分配算法详解

本文档详细说明 PX4 角速度控制器（Rate Controller）和控制分配（Control Allocation）的计算逻辑和算法实现。

## 目录

1. [角速度控制器（Rate Controller）](#角速度控制器rate-controller)
2. [控制分配（Control Allocation）](#控制分配control-allocation)
3. [电机模型（Motor Model）](#电机模型motor-model)
4. [完整控制流程](#完整控制流程)

---

## 角速度控制器（Rate Controller）

### 1.1 控制目标

角速度控制器负责将期望的角速度（desired angular rate）转换为控制力矩（torque），目标是使无人机的实际角速度跟踪期望角速度。

**输入**：
- 期望角速度 `rate_sp` (roll_rate, pitch_rate, yaw_rate) [rad/s]
- 当前角速度 `rate` (当前的roll_rate, pitch_rate, yaw_rate) [rad/s]
- 时间步长 `dt` [s]

**输出**：
- 控制力矩 `torque` (roll_torque, pitch_torque, yaw_torque) [N·m]

### 1.2 PID 控制算法

PX4 使用 PID 控制器，公式如下：

```
torque = P * error + I * integral + D * rate_derivative + FF * rate_sp
```

其中：
- **P（比例项）**：`P_gain * error`
  - `error = rate_sp - rate` （期望角速度 - 实际角速度）
  - 立即响应误差，快速纠正偏差

- **I（积分项）**：`I_gain * integral`
  - `integral = ∫ error dt`
  - 消除稳态误差，补偿系统偏差

- **D（微分项）**：`D_gain * rate_derivative`
  - `rate_derivative = (rate - rate_prev) / dt`
  - 阻尼振荡，提高系统稳定性

- **FF（前馈项）**（可选）：`FF_gain * rate_sp`
  - 根据期望角速度直接产生控制输出
  - 提高响应速度

### 1.3 积分项抗饱和（Anti-Windup）

为了防止积分项累积过大导致系统响应迟缓，PX4 实现了两种抗饱和机制：

#### 1.3.1 饱和状态反馈（Saturation Feedback）

当输出力矩达到饱和（超过最大值）时，停止积分累积：

```python
def _update_integral(self, error: torch.Tensor, dt: float):
    # 只有当未饱和时才累积积分
    if not self._saturated:
        self._integral += error * dt
        # 限制积分项范围
        self._integral = torch.clamp(self._integral, -self.integral_limit, self.integral_limit)
```

**设置饱和状态**：
```python
def set_saturation_status(self, axis_mask: torch.Tensor):
    """
    axis_mask: bool tensor [num_envs, 3]
    True 表示该轴已饱和
    """
    self._saturated = axis_mask
```

#### 1.3.2 大误差时减小积分项（I-term Reduction）

当角速度误差过大（超过 400°/s ≈ 7 rad/s）时，说明系统处于大幅度机动状态，此时应减小积分项避免过冲：

```python
# PX4 rate_control.cpp 中的实现
constexpr float SIGN_CHANGE_RATE_MAX = math::radians(400.f);

def _update_integral(self, error: torch.Tensor, dt: float):
    # 计算误差变化率
    error_rate = (error - self._error_prev) / dt
    
    # 当误差变化率过大时，减小积分项
    i_factor = torch.ones_like(error)
    large_error_mask = error_rate.abs() > 7.0  # 400°/s
    
    # 线性衰减：error_rate 从 7 到 14 rad/s 时，i_factor 从 1 降到 0
    i_factor[large_error_mask] = 1.0 - torch.clamp(
        (error_rate[large_error_mask].abs() - 7.0) / 7.0,
        0.0, 1.0
    )
    
    # 应用衰减因子
    self._integral += error * dt * i_factor
```

**物理意义**：
- 正常跟踪（小误差）：积分项正常累积，消除稳态误差
- 快速机动（大误差）：减小积分项，避免过冲和超调

### 1.4 完整更新流程

```python
def update(self, rate_setpoint: torch.Tensor, rate: torch.Tensor, dt: float) -> torch.Tensor:
    """
    rate_setpoint: [num_envs, 3] 期望角速度 [roll, pitch, yaw] (rad/s)
    rate: [num_envs, 3] 当前角速度 [roll, pitch, yaw] (rad/s)
    dt: 时间步长 (s)
    
    Returns: [num_envs, 3] 控制力矩 [roll, pitch, yaw] (N·m)
    """
    # 1. 计算误差
    error = rate_setpoint - rate
    
    # 2. 更新积分项（带抗饱和）
    self._update_integral(error, dt)
    
    # 3. 计算微分项（角加速度）
    rate_derivative = (rate - self._rate_prev) / dt
    
    # 4. PID 计算
    torque = (
        self.p_gain * error +                    # 比例项
        self.i_gain * self._integral +           # 积分项
        self.d_gain * rate_derivative +          # 微分项
        self.ff_gain * rate_setpoint             # 前馈项
    )
    
    # 5. 限制输出范围
    torque = torch.clamp(torque, -self.torque_limit, self.torque_limit)
    
    # 6. 保存状态用于下次迭代
    self._rate_prev = rate.clone()
    self._error_prev = error.clone()
    
    return torque
```

### 1.5 参数调节指南

| 参数 | 作用 | 调节建议 |
|------|------|----------|
| `p_gain` | 快速响应误差 | 增大提高响应速度，过大会振荡 |
| `i_gain` | 消除稳态误差 | 增大减小稳态误差，过大会振荡 |
| `d_gain` | 阻尼振荡 | 增大提高稳定性，过大会放大噪声 |
| `ff_gain` | 前馈补偿 | 通常设为 0 或小值 |
| `torque_limit` | 输出限幅 | 根据电机和机身能力设置 |
| `integral_limit` | 积分限幅 | 通常设为 torque_limit 的一半 |

**典型参数范围**：
- P gain: 0.1 - 0.3
- I gain: 0.05 - 0.15
- D gain: 0.001 - 0.01
- FF gain: 0.0 - 0.1

---

## 控制分配（Control Allocation）

### 2.1 控制目标

控制分配负责将期望的总推力和三轴力矩分配到各个电机的推力上。

**输入**：
- 期望总推力 `thrust_sp` [N]
- 期望力矩 `torque_sp` = [roll_torque, pitch_torque, yaw_torque] [N·m]

**输出**：
- 各电机推力 `motor_thrusts` [motor1, motor2, motor3, motor4] [N]

### 2.2 数学模型

#### 2.2.1 单个旋翼产生的力和力矩

单个旋翼产生：
1. **向上的推力** `F`（垂直于机体平面）
2. **反扭矩** `τ`（绕旋翼轴线，由于空气阻力）

```
F = k_t * ω²        # 推力系数 * 转速平方
τ = k_m * ω² = c_t * F    # 力矩系数 * 转速平方 = moment_ratio * 推力
```

其中 `moment_ratio = k_m / k_t` （典型值：0.01 - 0.06）

#### 2.2.2 四旋翼配置

以 **Quad-X** 配置为例：

```
    (CW)         (CCW)
      ↻  1   2  ↺
         \ /
          X (机体中心)
         / \
      ↺  4   3  ↻
    (CCW)         (CW)
```

旋翼位置（在机体坐标系）：
- Motor 1: 前右 (+x, +y), 顺时针 (CW)
- Motor 2: 前左 (+x, -y), 逆时针 (CCW)
- Motor 3: 后左 (-x, -y), 顺时针 (CW)
- Motor 4: 后右 (-x, +y), 逆时针 (CCW)

```python
# 归一化位置（arm_length = 1）
positions = [
    [ 1/√2,  1/√2, 0],  # Motor 1: 前右
    [ 1/√2, -1/√2, 0],  # Motor 2: 前左
    [-1/√2, -1/√2, 0],  # Motor 3: 后左
    [-1/√2,  1/√2, 0],  # Motor 4: 后右
]

# 旋转方向（+1 = CCW, -1 = CW）
directions = [
    -1,  # Motor 1: CW
    +1,  # Motor 2: CCW
    -1,  # Motor 3: CW
    +1,  # Motor 4: CCW
]
```

#### 2.2.3 力矩计算

每个旋翼对机体产生的力矩包含两部分：

**1. 位置产生的力矩（力臂 × 推力）**：
```
τ_position = r × F

其中 r 是旋翼位置向量，F 是推力向量 [0, 0, F]
```

**2. 旋转产生的力矩（反扭矩）**：
```
τ_rotation = direction * moment_ratio * F

direction: +1 (CCW) 或 -1 (CW)
```

**总力矩**：
```
τ_total = τ_position + τ_rotation
```

### 2.3 效用矩阵（Effectiveness Matrix）

定义效用矩阵 `B` (6×4)，将 4 个电机推力映射到 6DOF 控制量：

```
[F_z  ]       [F1]
[τ_x  ]       |F2|
[τ_y  ] = B × |F3|
[τ_z  ]       [F4]
[F_x  ]
[F_y  ]
```

对于 Quad-X 配置：

```python
B = [
    # Motor 1      Motor 2      Motor 3      Motor 4
    [1,            1,            1,            1           ],  # 总推力 F_z
    [r_y1,         r_y2,         r_y3,         r_y4        ],  # Roll τ_x
    [-r_x1,        -r_x2,        -r_x3,        -r_x4       ],  # Pitch τ_y
    [-c_t,         +c_t,         -c_t,         +c_t        ],  # Yaw τ_z
    [0,            0,            0,            0           ],  # F_x (无法控制)
    [0,            0,            0,            0           ],  # F_y (无法控制)
]
```

展开后（`arm_length = L`, `moment_ratio = c_t`）：

```python
B = [
    [1,            1,            1,            1           ],
    [L/√2,         -L/√2,        -L/√2,        L/√2       ],  # Roll
    [-L/√2,        -L/√2,        L/√2,         L/√2       ],  # Pitch
    [-c_t,         +c_t,         -c_t,         +c_t       ],  # Yaw
    [0,            0,            0,            0          ],
    [0,            0,            0,            0          ],
]
```

### 2.4 控制分配算法

#### 2.4.1 伪逆法（Pseudo-Inverse）

使用 Moore-Penrose 伪逆求解最小二乘解：

```python
# 1. 构建控制向量 (只使用前4行：推力+三轴力矩)
control_vector = [thrust_sp, torque_x, torque_y, torque_z]  # [4,]

# 2. 计算电机推力（最小二乘解）
B_reduced = B[:4, :]  # [4, 4]
B_pinv = torch.pinverse(B_reduced)  # [4, 4]
motor_thrusts = B_pinv @ control_vector  # [4,]

# 3. 限制推力范围
motor_thrusts = torch.clamp(motor_thrusts, thrust_min, thrust_max)
```

#### 2.4.2 实际实现（带缩放）

```python
def allocate(self, thrust_sp: torch.Tensor, torque_sp: torch.Tensor) -> torch.Tensor:
    """
    thrust_sp: [num_envs, 1] 期望总推力 (N)
    torque_sp: [num_envs, 3] 期望力矩 [roll, pitch, yaw] (N·m)
    
    Returns: [num_envs, 4] 电机推力 (N)
    """
    # 1. 归一化力矩（转换为推力单位）
    normalized_torque = torque_sp / self.arm_length  # [num_envs, 3]
    
    # 2. 构建控制向量 [num_envs, 4]
    control = torch.cat([
        thrust_sp,                  # [num_envs, 1] 总推力
        normalized_torque           # [num_envs, 3] 归一化力矩
    ], dim=-1)
    
    # 3. 应用伪逆矩阵 [num_envs, 4] = [num_envs, 4] @ [4, 4]^T
    motor_thrusts = torch.matmul(control, self.B_pinv.T)
    
    # 4. 限制推力范围
    motor_thrusts = torch.clamp(
        motor_thrusts,
        self.thrust_min,
        self.thrust_max
    )
    
    return motor_thrusts
```

### 2.5 Quad-X 配置的解析解

对于对称的 Quad-X 配置，可以推导出解析解：

```python
# 归一化后的控制量
T = thrust_sp / 4  # 平均推力
R = torque_roll / (arm_length * √2)
P = torque_pitch / (arm_length * √2)
Y = torque_yaw / (4 * moment_ratio)

# 电机推力
F1 = T + R - P - Y  # 前右 (CW)
F2 = T - R - P + Y  # 前左 (CCW)
F3 = T - R + P - Y  # 后左 (CW)
F4 = T + R + P + Y  # 后右 (CCW)
```

**物理解释**：
- **Roll**（横滚）：左右电机推力差 → `F1+F4` vs `F2+F3`
- **Pitch**（俯仰）：前后电机推力差 → `F1+F2` vs `F3+F4`
- **Yaw**（偏航）：CW vs CCW 推力差 → `F1+F3` vs `F2+F4`
- **Thrust**（总推力）：所有电机推力总和 → `F1+F2+F3+F4`

### 2.6 电机饱和处理

当某个电机推力超出范围时，会影响控制效果。PX4 的处理策略：

```python
# 1. 检测饱和
saturated = (motor_thrusts < thrust_min) | (motor_thrusts > thrust_max)

# 2. 限幅
motor_thrusts_clamped = torch.clamp(motor_thrusts, thrust_min, thrust_max)

# 3. 反馈给角速度控制器（停止积分累积）
rate_controller.set_saturation_status(saturated.any(dim=-1, keepdim=True).expand(-1, 3))

return motor_thrusts_clamped
```

---

## 电机模型（Motor Model）

### 3.1 一阶动力学模型

真实电机无法瞬时响应，存在延迟。使用一阶系统建模：

```
τ * dω/dt + ω = ω_command

其中：
- ω: 实际转速
- ω_command: 指令转速
- τ: 时间常数 (s)
```

### 3.2 RPM 模式

在 RPM 模式下，输入为转速，输出为推力：

```python
def update_rpm(self, rpm_command: torch.Tensor, dt: float) -> torch.Tensor:
    """
    rpm_command: [num_envs, 4] 指令转速 (RPM)
    dt: 时间步长 (s)
    
    Returns: [num_envs, 4] 实际推力 (N)
    """
    # 1. 限制转速范围
    rpm_cmd_clamped = torch.clamp(rpm_command, self.min_rpm, self.max_rpm)
    
    # 2. 一阶动力学更新（使用 RK4 积分）
    self.current_rpm = self._rk4_integration(
        self.current_rpm,
        rpm_cmd_clamped,
        dt
    )
    
    # 3. 转速 → 推力
    thrust = self.thrust_coef * (self.current_rpm ** 2)
    
    return thrust

def _rk4_integration(self, rpm_current, rpm_command, dt):
    """RK4 (Runge-Kutta 4阶) 数值积分"""
    tau = self._get_time_constant(rpm_command > rpm_current)
    
    k1 = (rpm_command - rpm_current) / tau
    k2 = (rpm_command - (rpm_current + 0.5*dt*k1)) / tau
    k3 = (rpm_command - (rpm_current + 0.5*dt*k2)) / tau
    k4 = (rpm_command - (rpm_current + dt*k3)) / tau
    
    rpm_next = rpm_current + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    
    return torch.clamp(rpm_next, self.min_rpm, self.max_rpm)
```

### 3.3 非对称时间常数

电机加速和减速的响应速度不同：

```python
def _get_time_constant(self, increasing: torch.Tensor) -> torch.Tensor:
    """
    increasing: [num_envs, 4] bool tensor
    True = 转速增加, False = 转速减少
    """
    tau = torch.where(
        increasing,
        self.time_constant_up,      # 加速较慢 (如 0.15s)
        self.time_constant_down     # 减速较快 (如 0.05s)
    )
    return tau
```

---

## 完整控制流程

### 4.1 数据流图

```
                                  ┌─────────────────────┐
                                  │   Pilot Commands    │
                                  │  (throttle, rates)  │
                                  └──────────┬──────────┘
                                             │
                                             ▼
┌──────────────────┐            ┌────────────────────────┐
│  Current State   │            │   Rate Controller      │
│  - Angular Rate  │───────────▶│  (PID + Anti-Windup)   │
│  - Orientation   │            └────────────┬───────────┘
└──────────────────┘                         │
                                             │ [torque_sp]
                                             ▼
                                  ┌────────────────────────┐
                                  │  Control Allocation    │
                                  │  (Effectiveness Matrix)│
                                  └────────────┬───────────┘
                                               │ [motor_thrust_sp]
                                               ▼
                                  ┌────────────────────────┐
                                  │     Motor Model        │
                                  │  (First-Order Dynamics)│
                                  └────────────┬───────────┘
                                               │ [actual_thrust]
                                               ▼
                                  ┌────────────────────────┐
                                  │   Physics Simulation   │
                                  │  (Apply Forces/Torques)│
                                  └────────────────────────┘
```

### 4.2 代码实现

```python
def compute(
    self,
    desired_rates: torch.Tensor,  # [num_envs, 3] rad/s
    current_rates: torch.Tensor,  # [num_envs, 3] rad/s
    throttle: torch.Tensor,       # [num_envs, 1] 0-1
    dt: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    完整的控制流程
    
    Returns:
        forces: [num_envs, 3] 机体坐标系下的力 [N]
        torques: [num_envs, 3] 机体坐标系下的力矩 [N·m]
    """
    # 1. 角速度控制器: 期望角速度 → 期望力矩
    torque_sp = self.rate_controller.update(
        rate_setpoint=desired_rates,
        rate=current_rates,
        dt=dt
    )  # [num_envs, 3]
    
    # 2. 计算期望总推力
    max_thrust = self.motor_model.thrust_coef * (self.motor_model.max_rpm ** 2) * 4
    thrust_sp = throttle * max_thrust  # [num_envs, 1]
    
    # 3. 控制分配: 期望推力+力矩 → 各电机推力指令
    motor_thrust_sp = self.allocation.allocate(
        thrust_sp=thrust_sp,
        torque_sp=torque_sp
    )  # [num_envs, 4]
    
    # 4. 检测电机饱和
    saturated = (motor_thrust_sp < self.allocation.thrust_min) | \
                (motor_thrust_sp > self.allocation.thrust_max)
    
    # 5. 反馈饱和状态给角速度控制器
    if saturated.any():
        axis_saturated = saturated.any(dim=-1, keepdim=True).expand(-1, 3)
        self.rate_controller.set_saturation_status(axis_saturated)
    
    # 6. 电机模型: 推力指令 → 实际推力（考虑动力学延迟）
    actual_thrusts = self.motor_model.update_thrust(
        thrust_command=motor_thrust_sp,
        dt=dt
    )  # [num_envs, 4]
    
    # 7. 计算实际作用的力和力矩
    forces, torques = self._compute_forces_torques(actual_thrusts)
    
    return forces, torques

def _compute_forces_torques(self, motor_thrusts: torch.Tensor):
    """
    计算电机推力产生的总力和总力矩
    
    motor_thrusts: [num_envs, 4] 各电机推力 (N)
    
    Returns:
        forces: [num_envs, 3] 机体坐标系下的力 [Fx, Fy, Fz]
        torques: [num_envs, 3] 机体坐标系下的力矩 [τx, τy, τz]
    """
    num_envs = motor_thrusts.shape[0]
    
    # 总推力（向上）
    total_thrust = motor_thrusts.sum(dim=-1, keepdim=True)  # [num_envs, 1]
    forces = torch.cat([
        torch.zeros(num_envs, 2, device=motor_thrusts.device),  # Fx=0, Fy=0
        total_thrust  # Fz
    ], dim=-1)
    
    # 计算力矩: torque = B[:4, :] @ motor_thrusts
    # 这里直接用解析解
    L = self.allocation.arm_length
    c = self.allocation.moment_ratio
    
    # Roll torque (绕 x 轴)
    roll_torque = L / torch.sqrt(torch.tensor(2.0)) * (
        motor_thrusts[:, 0] - motor_thrusts[:, 1] -
        motor_thrusts[:, 2] + motor_thrusts[:, 3]
    )
    
    # Pitch torque (绕 y 轴)
    pitch_torque = L / torch.sqrt(torch.tensor(2.0)) * (
        -motor_thrusts[:, 0] - motor_thrusts[:, 1] +
        motor_thrusts[:, 2] + motor_thrusts[:, 3]
    )
    
    # Yaw torque (绕 z 轴)
    yaw_torque = c * (
        -motor_thrusts[:, 0] + motor_thrusts[:, 1] -
        motor_thrusts[:, 2] + motor_thrusts[:, 3]
    )
    
    torques = torch.stack([roll_torque, pitch_torque, yaw_torque], dim=-1)
    
    return forces, torques
```

### 4.3 时序图

```
Time Step n:
├─ 1. Read sensor data (angular rate)
├─ 2. Receive pilot commands (throttle, desired rates)
├─ 3. Rate Controller:
│   ├─ Compute error
│   ├─ Update integral (with anti-windup)
│   ├─ Compute derivative
│   └─ Output torque_sp
├─ 4. Control Allocation:
│   ├─ Build control vector [thrust_sp, torque_sp]
│   ├─ Apply effectiveness matrix inverse
│   ├─ Output motor_thrust_sp
│   └─ Check saturation
├─ 5. Motor Model:
│   ├─ Apply first-order dynamics
│   └─ Output actual_thrust
├─ 6. Physics Simulation:
│   ├─ Apply forces to body
│   ├─ Apply torques to body
│   └─ Integrate dynamics
└─ 7. Update states for next step

Time Step n+1: ...
```

---

## 参数参考表

### 角速度控制器参数

| 机型 | P Gain | I Gain | D Gain | 惯量 (kg·m²) |
|------|--------|--------|--------|--------------|
| Crazyflie (27g) | 0.08 | 0.05 | 0.002 | 1.4e-5 |
| Generic Quad (1kg) | 0.15 | 0.08 | 0.003 | 0.01 |
| Racing Drone (500g) | 0.20 | 0.10 | 0.005 | 0.005 |
| Large Quad (3kg) | 0.12 | 0.06 | 0.002 | 0.05 |

### 控制分配参数

| 机型 | Arm Length (m) | Moment Ratio | 单电机最大推力 (N) |
|------|----------------|--------------|-------------------|
| Crazyflie | 0.033 | 0.016 | 0.16 |
| Generic Quad | 0.15 | 0.05 | 6.0 |
| Racing Drone | 0.12 | 0.06 | 4.0 |
| Large Quad | 0.25 | 0.05 | 12.0 |

### 电机模型参数

| 机型 | τ_up (s) | τ_down (s) | Max RPM | Thrust Coef |
|------|----------|------------|---------|-------------|
| Crazyflie | 0.15 | 0.05 | 21702 | 3.16e-10 |
| Generic Quad | 0.20 | 0.08 | 12000 | 4.17e-8 |
| Racing Drone | 0.10 | 0.03 | 15000 | 1.78e-8 |
| Large Quad | 0.25 | 0.10 | 10000 | 1.20e-7 |

---

## 调试和优化建议

### 1. 角速度控制器调试

**症状**：振荡
- 减小 P gain
- 增加 D gain
- 检查时间步长是否过大

**症状**：响应慢
- 增加 P gain
- 增加 FF gain
- 检查是否有积分饱和

**症状**：稳态误差
- 增加 I gain
- 检查积分限幅是否合适

### 2. 控制分配调试

**症状**：某个轴控制无效
- 检查效用矩阵计算是否正确
- 检查旋翼配置（位置、方向）
- 验证 arm_length 和 moment_ratio

**症状**：频繁饱和
- 增加单电机最大推力
- 减小控制器增益
- 检查机体质量/惯量是否匹配

### 3. 电机模型调试

**症状**：响应延迟过大
- 减小时间常数 τ
- 使用 RK4 替代 Euler 积分
- 检查时间步长

**症状**：振荡
- 增加时间常数（增加阻尼）
- 检查控制器频率是否过高

---

## 参考资料

1. **PX4 源码**:
   - `src/lib/rate_control/rate_control.cpp`
   - `src/modules/mc_rate_control/`

2. **论文**:
   - "PID control for multirotor attitude stabilization" (ETH Zurich)
   - "Control allocation for overactuated systems"

3. **文档**:
   - [PX4 User Guide - Multicopter PID Tuning](https://docs.px4.io/main/en/config_mc/pid_tuning_guide_multicopter.html)
   - [Aerial Gym Simulator - Motor Model](https://github.com/ntnu-arl/aerial_gym_simulator)

---

## 附录：完整示例代码

完整的实现代码请参考：
- `dynamics/px4_rate_controller.py` - 角速度控制器
- `dynamics/px4_allocation.py` - 控制分配
- `dynamics/px4_motor.py` - 电机模型
- `dynamics/px4_control_pipeline.py` - 完整控制流程
- `dynamics/example_px4_pipeline.py` - 使用示例
