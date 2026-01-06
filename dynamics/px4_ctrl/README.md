# PX4 Control Module

PX4-style flight control components for Isaac Lab drone simulations.

## 🎯 Overview

This module provides physically accurate PX4 flight control stack implementation including:

- **Rate Controller**: PID angular rate control with anti-windup
- **Control Allocation**: Geometry-based rotor force allocation
- **Motor Model**: First-order motor dynamics with RK4 integration
- **Complete Pipeline**: End-to-end control from desired rates to forces/torques

## 📚 Documentation

**All documentation is in the [`docs/`](./docs/) folder.**

### Quick Links

- 📖 **[Start Here: Main Documentation](./docs/README_PX4_CONTROL.md)** - Setup and usage guide
- 🧮 **[Algorithm Details](./docs/PX4_ALGORITHM_EXPLANATION.md)** - Mathematics and implementation
- 🚁 **[X500 Configuration](./docs/X500_README.md)** - X500 setup and sim2sim transfer
- 📋 **[Documentation Index](./docs/README.md)** - Complete list of all documentation

## 🚀 Quick Start

### 1. Import and Use

```python
from dynamics.px4_ctrl import X500Config, PX4ControlPipeline

# Create control pipeline with X500 configuration
pipeline = PX4ControlPipeline.from_config(
    robot_config_name="x500",
    num_envs=4096,
    device="cuda:0",
    dt=0.01
)

# Compute control
forces, torques = pipeline.compute(
    desired_rates=desired_rates,  # [num_envs, 3]
    current_rates=current_rates,   # [num_envs, 3]
    angular_accel=angular_accel,   # [num_envs, 3]
    desired_thrust=desired_thrust, # [num_envs]
    landed=None
)
```

### 2. Available Robot Configurations

```python
# Choose from:
"generic_quad"  # 1.0 kg generic quadrotor
"crazyflie"     # 0.027 kg Crazyflie 2.x
"racing"        # 0.5 kg racing drone
"large_quad"    # 3.0 kg large quadrotor
"x500"          # 1.5 kg Holybro X500 (PX4 standard)
```

### 3. Test X500 Configuration

```bash
python dynamics/px4_ctrl/test_x500.py
```

## 📂 Module Structure

```
px4_ctrl/
├── README.md                       # This file
├── docs/                           # 📚 All documentation
│   ├── README.md                   # Documentation index
│   ├── README_PX4_CONTROL.md       # Main guide
│   ├── PX4_ALGORITHM_EXPLANATION.md
│   ├── X500_README.md
│   └── ...
├── config/                         # Configuration
│   ├── robot_config/               # Robot parameters
│   └── control_config/             # Controller parameters
├── px4_rate_controller.py          # Rate controller
├── px4_allocation.py               # Control allocation
├── px4_motor.py                    # Motor model
├── px4_control_pipeline.py         # Complete pipeline
├── example_px4_pipeline.py         # Examples
└── test_x500.py                    # X500 tests
```

## 🎮 Usage in Isaac Lab Environment

Edit your environment config (`tasks/drone_racer/drone_px4_ctrl_env_cfg.py`):

```python
@configclass
class ActionsCfg:
    px4_control_action = mdp.PX4ControlActionCfg(
        asset_name="robot",
        robot_config_name="x500",  # or "generic_quad", "crazyflie", etc.
        debug_vis=False,
    )
```

Then train:

```bash
python scripts/train.py --task Isaac-Drone-PX4-Control-v0 --num_envs 4096
```

## 🔄 Sim2Sim Transfer

The X500 configuration enables seamless transfer between Isaac Sim and Gazebo:

1. **Train in Isaac Sim** with X500 config
2. **Export policy** to ONNX/TorchScript
3. **Deploy to PX4 SITL** in Gazebo Harmonic
4. **Test in real hardware** with Holybro X500

See: **[X500 Sim2Sim Guide](./docs/X500_README.md)**

## ✅ Validation

All configurations are validated against:
- ✓ PX4 Autopilot source code
- ✓ aerial_gym_simulator parameters
- ✓ Real hardware specifications (X500)

## 📖 Learn More

- **New to the module?** → [docs/README_PX4_CONTROL.md](./docs/README_PX4_CONTROL.md)
- **Want to understand algorithms?** → [docs/PX4_ALGORITHM_EXPLANATION.md](./docs/PX4_ALGORITHM_EXPLANATION.md)
- **Using X500?** → [docs/X500_README.md](./docs/X500_README.md)
- **All documentation** → [docs/README.md](./docs/README.md)

## 🔗 References

- [PX4 Autopilot](https://github.com/PX4/PX4-Autopilot)
- [Aerial Gym Simulator](https://github.com/ntnu-arl/aerial_gym_simulator)
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)

---

**Version**: 1.0.0  
**Last Updated**: 2026-01-03
