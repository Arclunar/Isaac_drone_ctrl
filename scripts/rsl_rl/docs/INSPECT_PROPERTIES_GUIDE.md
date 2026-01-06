# 无人机物理属性检查脚本使用指南

## 脚本说明

`inspect_drone_properties.py` - 用于检查 5-inch 无人机各组件的物理属性（质量、惯量、关节等）

## 功能

1. ✅ 检查无人机机身（body）的物理属性
2. ✅ 检查 4 个螺旋桨（prop1-4）的物理属性
3. ✅ 检查 4 个旋转关节（m1-4_joint）的配置
4. ✅ 检查碰撞形状配置
5. ✅ 显示运行时的实际质量和惯量值（PhysX 自动计算的）

## 使用方法

### 基本运行（带 GUI）
```bash
cd /workspace/isaac/isaac_drone_ctrl
python scripts/inspect_drone_properties.py
```

### 无头模式运行
```bash
python scripts/inspect_drone_properties.py --headless
```

## 输出说明

脚本会显示以下信息：

### 1. USD 文件中定义的属性
- `Mass: X kg` - 显式设置的质量
- `Mass: <not set, will be auto-calculated>` - 未设置，将自动计算
- `Diagonal Inertia: (Ixx, Iyy, Izz)` - 惯性张量对角元素
- `Center of Mass: (x, y, z)` - 质心位置

### 2. 运行时属性（PhysX 实际使用的值）
- `Runtime Masses` - 物理引擎中实际使用的质量
- `Runtime Inertias` - 物理引擎中实际使用的惯量

### 3. 自动计算规则

当 USD 文件中**未设置**质量或惯量时，PhysX 会：

1. **质量计算**：
   ```
   质量 = 体积 × 密度
   默认密度 = 1000 kg/m³（水的密度）
   ```

2. **惯量计算**：
   ```
   基于碰撞形状的几何分布自动计算
   使用标准的惯性张量公式
   ```

3. **螺旋桨质量问题**：
   - 如果螺旋桨未设置质量，会根据其碰撞网格自动计算
   - 可能不准确（取决于网格的体积）
   - **建议**：显式设置质量值

## 典型输出示例

```
================================================================================
  DRONE BODY
================================================================================
Inspecting: /World/Drone/body
✓ Has PhysicsRigidBodyAPI
✓ Has PhysicsMassAPI
  Mass: 0.5 kg
  Center of Mass: (0, 0, 0)
  Diagonal Inertia: <not set, will be auto-calculated>
✓ Has PhysicsArticulationRootAPI (Articulation Root)
✓ Has PhysxArticulationAPI
  Solver Position Iterations: 32
  Solver Velocity Iterations: 1

================================================================================
  PROPELLERS
================================================================================
Inspecting: /World/Drone/prop1
✓ Has PhysicsRigidBodyAPI
✓ Has PhysicsMassAPI
  Mass: <not set, will be auto-calculated>
  Center of Mass: <default (0,0,0)>
  Diagonal Inertia: <not set, will be auto-calculated>

... (prop2-4 类似)

================================================================================
  RUNTIME PROPERTIES (Isaac Lab API)
================================================================================
Number of bodies: 5
Device: cuda:0

Root State Shape: torch.Size([1, 13])
Position: [0. 0. 3.]
Orientation (quat): [1. 0. 0. 0.]

✓ Has PhysX View - Can access runtime properties
Runtime Masses Shape: torch.Size([1, 5])
Body Mass: [0.5 0.003 0.003 0.003 0.003] kg
Runtime Inertias Shape: torch.Size([1, 5, 9])
Body Inertia: [[Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz], ...] kg·m²
```

## 关键发现

1. **机身（body）**：
   - 质量显式设置为 0.5 kg ✓
   - 惯量未设置，将自动计算 ⚠️

2. **螺旋桨（prop1-4）**：
   - 质量未设置，将自动计算 ⚠️
   - 惯量未设置，将自动计算 ⚠️

## 建议修改

如果需要精确的 sim2real 转换，应在 USD 文件中添加：

```usda
over "prop1" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{
    float physics:mass = 0.005  # 添加显式质量（5克）
    float3 physics:diagonalInertia = (0.0001, 0.0001, 0.0001)  # 添加惯量
    
    def Xform "collisions" ...
}
```

## 故障排除

### 问题：脚本无法运行
**解决**：确保在 Isaac Lab 环境中运行
```bash
# 检查环境
which python
# 应该指向 Isaac Lab 的 Python
```

### 问题：找不到 drone
**解决**：检查路径是否正确
```python
# 在脚本中修改
drone_path = "/World/Drone"  # 确认此路径
```

### 问题：无法获取 PhysX 属性
**解决**：确保调用了 `sim.reset()` 以初始化物理引擎

## 相关文件

- USD 配置文件：`assets/5_in_drone/configuration/5_in_drone_physics_*.usda`
- 基础几何：`assets/5_in_drone/5_in_drone.usd`
- 无人机配置：`assets/five_in_drone.py`
