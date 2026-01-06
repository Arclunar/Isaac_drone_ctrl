# X500 Configuration for PX4 Control

This document describes the X500 quadrotor configuration for the PX4 control module, designed for sim2sim transfer between Isaac Sim and Gazebo Harmonic.

## Overview

The X500 configuration is based on the Holybro X500 V2 platform, a standard reference platform for PX4 development. The parameters match those used in:

1. **aerial_gym_simulator**: `aerial_gym/config/robot_config/x500_config.py`
2. **PX4 SITL**: Gazebo simulations with X500 model
3. **Real Hardware**: Holybro X500 V2 with PX4 flight controller

## Configuration Parameters

### Physical Parameters

| Parameter | Value | Unit | Description |
|-----------|-------|------|-------------|
| Mass | 1.5 | kg | All-up weight with battery |
| Arm Length | 0.13 | m | Center to motor distance |
| Ixx, Iyy | 0.029125 | kg·m² | Roll/Pitch inertia |
| Izz | 0.055225 | kg·m² | Yaw inertia |

### Motor Parameters

| Parameter | Value | Unit | Description |
|-----------|-------|------|-------------|
| Max Thrust (per motor) | 20.0 | N | Maximum thrust per motor |
| Thrust Constant | 8.54858e-6 | N/(RPS)² | Motor thrust coefficient |
| Moment Ratio | 0.025 | - | Torque/thrust ratio |
| Max RPM | ~4830 | RPM | Calculated from thrust |

### Motor Dynamics

| Parameter | Value | Unit | Description |
|-----------|-------|------|-------------|
| Time Constant (up) | 0.0125 | s | Acceleration time constant |
| Time Constant (down) | 0.025 | s | Deceleration time constant |
| Max Thrust Rate | 100000 | N/s | Maximum thrust change rate |

### Control Allocation Matrix

From aerial_gym X500 configuration:

```
[F_x  ]       [ 0.0    0.0    0.0    0.0  ]   [F1]
[F_y  ]       [ 0.0    0.0    0.0    0.0  ]   [F2]
[F_z  ] = B · [ 1.0    1.0    1.0    1.0  ] · [F3]
[τ_x  ]       [-0.13   0.13   0.13  -0.13 ]   [F4]
[τ_y  ]       [-0.13   0.13  -0.13   0.13 ]
[τ_z  ]       [-0.025  0.025 -0.025  0.025]
```

Motor arrangement (Quad-X):
```
        (CW)         (CCW)
          ↻  1   2  ↺
             \ /
              X (body center)
             / \
          ↺  4   3  ↻
        (CCW)         (CW)
```

## Usage

### 1. Using in Isaac Sim Environment

Edit `tasks/drone_racer/drone_px4_ctrl_env_cfg.py`:

```python
@configclass
class ActionsCfg:
    px4_control_action = mdp.PX4ControlActionCfg(
        asset_name="robot",
        robot_config_name="x500",  # Use X500 configuration
        debug_vis=False,
    )
```

### 2. Training with X500 Config

```bash
cd /workspace/isaac/isaac_drone_ctrl
python scripts/train.py --task Isaac-Drone-PX4-Control-v0 --num_envs 4096
```

### 3. Testing Trained Policy

```bash
python scripts/play.py --task Isaac-Drone-PX4-Control-Play-v0 --checkpoint /path/to/model.pt
```

### 4. Direct Usage in Code

```python
from dynamics.px4_ctrl import X500Config, PX4ControlPipeline

# Create X500 configuration
x500_config = X500Config()

# Create control pipeline with X500 parameters
pipeline = PX4ControlPipeline.from_config(
    robot_config_name="x500",
    num_envs=1,
    device="cuda:0"
)

# Use in control loop
forces, torques = pipeline.compute(
    desired_rates=desired_rates,  # [num_envs, 3]
    current_rates=current_rates,  # [num_envs, 3]
    throttle=throttle,            # [num_envs, 1]
    dt=0.01
)
```

## Sim2Sim Transfer to Gazebo Harmonic

### Prerequisites

1. **PX4 SITL with Gazebo Harmonic**:
   ```bash
   cd PX4-Autopilot
   make px4_sitl gz_x500
   ```

2. **Verify X500 Model**:
   ```bash
   gz model --info x500
   ```

### Parameter Mapping

The X500 configuration ensures consistent parameters between Isaac Sim and Gazebo:

| Parameter | Isaac Sim | Gazebo (SDF) | Match |
|-----------|-----------|--------------|-------|
| Mass | 1.5 kg | 1.5 kg | ✓ |
| Arm Length | 0.13 m | 0.13 m | ✓ |
| Inertia | [0.029, 0.029, 0.055] | Same | ✓ |
| Motor Thrust | 20 N | 20 N | ✓ |
| Moment Ratio | 0.025 | 0.025 | ✓ |

### Transfer Workflow

1. **Train in Isaac Sim**:
   ```bash
   python scripts/train.py --task Isaac-Drone-PX4-Control-v0 \
       --robot_config x500
   ```

2. **Export Policy**:
   ```python
   # Export to ONNX or TorchScript
   torch.onnx.export(model, ...)
   ```

3. **Deploy to PX4 SITL**:
   - Load policy in PX4 offboard mode
   - Use MAVLink for communication
   - Same action space: [throttle, roll_rate, pitch_rate, yaw_rate]

4. **Test in Gazebo**:
   ```bash
   # Terminal 1: Start PX4 SITL
   cd PX4-Autopilot
   make px4_sitl gz_x500
   
   # Terminal 2: Run your policy
   python scripts/deploy_to_px4.py --model model.pt
   ```

## Differences from Other Configurations

| Feature | Generic Quad | Crazyflie | X500 | Racing |
|---------|--------------|-----------|------|--------|
| Mass (kg) | 1.0 | 0.027 | 1.5 | 0.5 |
| Arm (m) | 0.17 | 0.023 | 0.13 | 0.125 |
| Max Thrust (N) | 20 | 0.64 | 80 | 12 |
| Time Const (s) | 0.02 | 0.015 | 0.0125 | 0.012 |
| Use Case | General | Nano | PX4 Dev | Racing |

## Troubleshooting

### Issue: Drone not hovering correctly

**Solution**: Check total thrust vs weight
```python
config = X500Config()
hover_thrust = config.get_hover_thrust()  # Should be ~14.7 N
max_thrust = config.get_total_max_thrust()  # Should be 80 N
thrust_to_weight_ratio = max_thrust / hover_thrust  # Should be ~5.4
```

### Issue: Oscillations in flight

**Solution**: Adjust PID gains in `control_config/px4_control_cfg.py`:
```python
# Reduce gains for heavier drone
rate_controller_config.p_gain = [0.12, 0.12, 0.10]  # Lower than default
rate_controller_config.d_gain = [0.002, 0.002, 0.001]
```

### Issue: Motors saturating

**Solution**: Check if control allocation is correct:
```python
# Verify allocation matrix arm length
config = X500Config()
print(f"Arm length: {config.arm_length}")  # Should be 0.13 m
print(f"Moment ratio: {config.moment_ratio}")  # Should be 0.025
```

## Validation

To verify your X500 configuration matches aerial_gym:

```python
from dynamics.px4_ctrl import X500Config

config = X500Config()

# Check key parameters
assert config.mass == 1.5
assert config.arm_length == 0.13
assert config.moment_ratio == 0.025
assert config.max_thrust_per_motor == 20.0
assert config.motor_thrust_constant == 8.54858e-6
assert config.motor_time_constant_increasing == 0.0125
assert config.motor_time_constant_decreasing == 0.025

print("✓ X500 configuration validated!")
```

## References

1. **Holybro X500 V2 Documentation**: https://docs.holybro.com/drone-development-kit/x500-v2-kit
2. **PX4 SITL Gazebo**: https://docs.px4.io/main/en/simulation/gazebo/
3. **aerial_gym_simulator**: https://github.com/ntnu-arl/aerial_gym_simulator
4. **PX4 Autopilot**: https://github.com/PX4/PX4-Autopilot

## Example: Complete Training Pipeline

```python
#!/usr/bin/env python3
"""
Complete example of training with X500 configuration.
"""

import torch
from dynamics.px4_ctrl import X500Config, PX4ControlPipeline

# 1. Load X500 configuration
config = X500Config()
print(f"Training with {config.name}")
print(f"Mass: {config.mass} kg")
print(f"Max thrust: {config.get_total_max_thrust()} N")
print(f"Hover thrust: {config.get_hover_thrust()} N")

# 2. Create control pipeline
pipeline = PX4ControlPipeline.from_config(
    robot_config_name="x500",
    num_envs=4096,
    device="cuda:0"
)

# 3. Run training
# ... your training code here ...

# 4. Test and validate
# ... your testing code here ...

print("✓ Training complete! Ready for Gazebo deployment.")
```

---

**Note**: This configuration is designed to facilitate sim2sim transfer. For real hardware deployment, additional calibration and safety measures are required.
