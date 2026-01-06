# PX4 Control Module Documentation

This folder contains all documentation for the PX4 control module.

## 📚 Documentation Index

### Core Documentation

1. **[README_PX4_CONTROL.md](./README_PX4_CONTROL.md)**
   - Overview of the PX4 control module
   - Installation and setup guide
   - Basic usage examples
   - Configuration guide
   - **Start here if you're new to the module**

2. **[PX4_ALGORITHM_EXPLANATION.md](./PX4_ALGORITHM_EXPLANATION.md)**
   - Detailed explanation of PX4 rate controller algorithm
   - Control allocation mathematics and implementation
   - Motor model dynamics
   - Complete control pipeline flow
   - Parameter tuning guide
   - **Read this for understanding the algorithms**

3. **[PX4_ANGULAR_ACCELERATION_CALCULATION.md](./PX4_ANGULAR_ACCELERATION_CALCULATION.md)**
   - How PX4 calculates angular acceleration
   - Numerical differentiation and low-pass filtering
   - Why use angular acceleration instead of error derivative
   - Implementation details and parameter tuning
   - **Essential for understanding the D-term**

4. **[ANGULAR_ACCELERATION_FILTERING.md](./ANGULAR_ACCELERATION_FILTERING.md)**
   - User guide for angular acceleration filtering in isaac_drone_ctrl
   - Configuration and usage examples
   - Parameter tuning guide for different flight styles
   - Comparison with traditional PID
   - **Practical guide for using the feature**

5. **[PX4_INTEGRATION_SUMMARY.md](./PX4_INTEGRATION_SUMMARY.md)**
   - Integration summary and technical details
   - System architecture
   - Code structure and organization
   - API reference
   - **Reference for developers**

### Robot-Specific Documentation

4. **[X500_README.md](./X500_README.md)**
   - X500 quadrotor configuration guide
   - Physical parameters and specifications
   - Sim2Sim transfer guide (Isaac Sim → Gazebo Harmonic)
   - Training and deployment workflow
   - Troubleshooting for X500
   - **Essential for X500 users and sim2sim transfer**

### Project Documentation

5. **[MODULE_RESTRUCTURING_SUMMARY.md](./MODULE_RESTRUCTURING_SUMMARY.md)**
   - Module reorganization summary
   - File structure changes
   - Migration guide
   - What's new
   - **Read this if upgrading from previous versions**

## 🚀 Quick Start Guide

### For New Users

1. Start with **README_PX4_CONTROL.md** for basic setup
2. Choose your robot configuration:
   - X500: Read **X500_README.md**
   - Other robots: Check robot configs in `../config/robot_config/`
3. Understand the algorithms: **PX4_ALGORITHM_EXPLANATION.md**

### For Developers

1. **MODULE_RESTRUCTURING_SUMMARY.md** - Understand the module structure
2. **PX4_INTEGRATION_SUMMARY.md** - Technical architecture
3. **PX4_ALGORITHM_EXPLANATION.md** - Algorithm implementation details

### For Sim2Sim Transfer

1. **X500_README.md** - Complete sim2sim workflow
2. **PX4_ALGORITHM_EXPLANATION.md** - Parameter reference
3. **README_PX4_CONTROL.md** - Configuration and deployment

## 📂 Module Structure

```
px4_ctrl/
├── docs/                           # 📚 All documentation (you are here)
│   ├── README.md                   # This file
│   ├── README_PX4_CONTROL.md       # Main documentation
│   ├── PX4_ALGORITHM_EXPLANATION.md
│   ├── PX4_INTEGRATION_SUMMARY.md
│   ├── X500_README.md
│   └── MODULE_RESTRUCTURING_SUMMARY.md
├── config/                         # Configuration files
│   ├── robot_config/               # Robot physical parameters
│   │   └── quad_config.py          # Quadrotor configs (including X500)
│   └── control_config/             # Controller parameters
│       └── px4_control_cfg.py
├── px4_rate_controller.py          # Rate controller implementation
├── px4_allocation.py               # Control allocation
├── px4_motor.py                    # Motor model
├── px4_control_pipeline.py         # Complete control pipeline
├── example_px4_pipeline.py         # Usage examples
├── test_x500.py                    # X500 validation tests
└── __init__.py                     # Module exports
```

## 🎯 Common Tasks

### Training with PX4 Control

```bash
# Generic quad
python scripts/train.py --task Isaac-Drone-PX4-Control-v0

# With X500 config (edit drone_px4_ctrl_env_cfg.py first)
python scripts/train.py --task Isaac-Drone-PX4-Control-v0 --num_envs 4096
```

See: **README_PX4_CONTROL.md** → Training section

### Testing X500 Configuration

```bash
python dynamics/px4_ctrl/test_x500.py
```

See: **X500_README.md** → Validation section

### Understanding Algorithms

See: **PX4_ALGORITHM_EXPLANATION.md** → Section 1-4

### Sim2Sim Transfer

See: **X500_README.md** → Sim2Sim Transfer section

## 🔗 External References

- [PX4 Autopilot Documentation](https://docs.px4.io/)
- [Aerial Gym Simulator](https://github.com/ntnu-arl/aerial_gym_simulator)
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)
- [Holybro X500 V2](https://docs.holybro.com/drone-development-kit/x500-v2-kit)

## 📝 Document Status

| Document | Last Updated | Status |
|----------|--------------|--------|
| README_PX4_CONTROL.md | 2025-01 | ✅ Current |
| PX4_ALGORITHM_EXPLANATION.md | 2026-01-03 | ✅ Current |
| PX4_INTEGRATION_SUMMARY.md | 2025-01 | ✅ Current |
| X500_README.md | 2026-01-03 | ✅ Current |
| MODULE_RESTRUCTURING_SUMMARY.md | 2026-01-03 | ✅ Current |

## 🤝 Contributing

When adding new documentation:
1. Place markdown files in this `docs/` folder
2. Update this README.md index
3. Use clear section headers and code examples
4. Include cross-references to related docs

## ❓ Need Help?

1. **Can't find what you need?** Check the index above
2. **Algorithm questions?** → PX4_ALGORITHM_EXPLANATION.md
3. **X500 specific?** → X500_README.md
4. **Setup issues?** → README_PX4_CONTROL.md
5. **Still stuck?** Check the example files in `../`
