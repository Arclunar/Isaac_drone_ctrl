``

# High-Level Control Testing Module

This module implements PX4-style cascade controllers for testing the angular rate controller in Isaac Sim.

## Overview

The module provides a complete cascade control system:

```
Position Target → [Position Controller] → Velocity Setpoint
                                       ↓
                    Thrust + Attitude Target
                                       ↓
                    [Attitude Controller] → Rate Setpoint
                                       ↓
                    [Rate Controller] → Motor Commands
```

## Components

### 1. Position Controller (`position_controller.py`)

Implements PX4-style position and velocity control:
- **Position P-controller**: Converts position error to velocity setpoint
- **Velocity PID-controller**: Converts velocity error to thrust and attitude setpoint

**Key Features:**
- Separate gains for X, Y, Z axes
- Velocity limits (horizontal, up, down)
- Thrust saturation and limits
- Tilt angle限制
- Integral anti-windup

**Configuration Parameters:**
```python
PositionControllerConfig(
    pos_p_gains=[1.2, 1.2, 1.5],      # Position P gains [x, y, z]
    vel_p_gains=[3.0, 3.0, 4.0],       # Velocity P gains
    vel_i_gains=[0.5, 0.5, 0.6],       # Velocity I gains
    vel_d_gains=[0.2, 0.2, 0.0],       # Velocity D gains
    max_vel_horizontal=5.0,             # m/s
    max_vel_up=3.0,                     # m/s
    max_vel_down=2.0,                   # m/s
    hover_thrust=0.5,                   # Normalized
    max_tilt=1.0,                       # rad (~57°)
)
```

### 2. Attitude Controller (`attitude_controller.py`)

Implements quaternion-based attitude control following the paper:
> "Nonlinear Quadrocopter Attitude Control" (2013)  
> by Brescianini, Hehn, D'Andrea (ETH Zurich)

**Key Features:**
- Quaternion representation (avoids gimbal lock)
- Proportional control
- Rate limiting
- Yaw prioritization option

**Configuration Parameters:**
```python
AttitudeControllerConfig(
    p_gains=[6.0, 6.0, 3.0],           # [roll, pitch, yaw]
    rate_limit=[3.0, 3.0, 1.5],        # rad/s
    yaw_weight=0.4,                     # Deprioritize yaw
)
```

### 3. Test Script (`test_hover_control.py`)

Complete hover control test that:
1. Initializes Isaac Sim environment
2. Spawns X500 drone
3. Runs cascade control at 100 Hz
4. Commands drone to hover at target position
5. Records performance data
6. Generates analysis plots

## Usage

### Basic Usage

```bash
# Test hover at default position (0, 0, 1.5m)
python dynamics/px4_ctrl/high_level_control/test_hover_control.py

# Test at custom position
python dynamics/px4_ctrl/high_level_control/test_hover_control.py \
    --x 1.0 --y 0.5 --z 2.0 --yaw 45

# Test with different robot
python dynamics/px4_ctrl/high_level_control/test_hover_control.py \
    --robot racing --z 1.0 --duration 20
```

### Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--robot` | str | "x500" | Robot configuration name |
| `--x` | float | 0.0 | Target X position [m] |
| `--y` | float | 0.0 | Target Y position [m] |
| `--z` | float | 1.5 | Target Z position [m] |
| `--yaw` | float | 0.0 | Target yaw angle [deg] |
| `--duration` | float | 15.0 | Test duration [s] |
| `--device` | str | "cuda:0" | Torch device |

### Example Tests

#### 1. Basic Hover Test (X500)
```bash
python dynamics/px4_ctrl/high_level_control/test_hover_control.py \
    --robot x500 \
    --z 1.5 \
    --duration 15
```

#### 2. Position Tracking Test
```bash
python dynamics/px4_ctrl/high_level_control/test_hover_control.py \
    --x 2.0 \
    --y 1.0 \
    --z 2.0 \
    --yaw 90
```

#### 3. Racing Drone Test
```bash
python dynamics/px4_ctrl/high_level_control/test_hover_control.py \
    --robot racing \
    --z 1.0 \
    --duration 10
```

## Output

### Terminal Output

The script provides real-time status updates:
```
==================================================================
Starting Hover Control Test
==================================================================
Robot: x500
Target position: [0. 0. 1.5]
Target yaw: 0.00 rad (0.0°)
Duration: 15.0 seconds
==================================================================

Initializing simulation...
Controllers initialized:
  Position controller: P=[1.2, 1.2, 1.5]
  Velocity controller: P=[3.0, 3.0, 4.0], I=[0.5, 0.5, 0.6]
  Attitude controller: P=[6.0, 6.0, 3.0]
  Rate controller: x500 configuration
  Hover thrust: 0.349 (normalized)

Simulation initialized!
Control loop: 100 Hz

Starting control loop...
  t=0.0s: pos_error=1.500m, pos=[0.00, 0.00, 0.00]
  t=1.0s: pos_error=0.850m, pos=[0.05, -0.02, 0.75]
  t=2.0s: pos_error=0.320m, pos=[0.02, 0.01, 1.32]
  t=3.0s: pos_error=0.085m, pos=[-0.01, 0.02, 1.48]
  t=4.0s: pos_error=0.025m, pos=[0.00, 0.01, 1.51]
  ...
```

### Generated Plots

The script generates a comprehensive analysis plot with 8 subplots:

1. **Position Tracking**: X, Y, Z position vs target
2. **Velocity**: Linear velocities in all axes
3. **Attitude**: Roll, pitch, yaw angles vs target
4. **Angular Rates**: Body rates vs setpoints
5. **Position Error**: Total position error over time
6. **Thrust**: Total thrust vs hover thrust
7. **Control Torques**: Roll, pitch, yaw torques
8. **Performance Statistics**:
   - Settling time
   - Steady-state error
   - Maximum error
   - Final position

Plots are saved to: `dynamics/px4_ctrl/high_level_control/test_results/`

### Performance Metrics

Key metrics calculated:
- **Settling time**: Time to reach and stay within 5cm of target
- **Steady-state error**: Average error in final 1 second
- **Maximum error**: Peak position error during test
- **Position accuracy**: Final position vs target

## Tuning Guide

### Position Controller Tuning

**Position P-gains** (`pos_p_gains`):
- Increase: Faster response to position error
- Decrease: Smoother approach, less overshoot
- Typical range: 0.5 - 2.0

**Velocity P-gains** (`vel_p_gains`):
- Increase: Stronger velocity tracking
- Decrease: Gentler control
- Typical range: 2.0 - 5.0

**Velocity I-gains** (`vel_i_gains`):
- Increase: Better steady-state accuracy
- Decrease: Reduce oscillations
- Typical range: 0.2 - 1.0

**Velocity D-gains** (`vel_d_gains`):
- Increase: Better damping (Z-axis)
- Usually zero for X, Y (noisy)
- Typical range: 0.0 - 0.5

### Attitude Controller Tuning

**Proportional gains** (`p_gains`):
- Increase: Faster attitude response
- Decrease: Smoother, less aggressive
- Typical range: 3.0 - 8.0

**Rate limits** (`rate_limit`):
- Increase: Allow faster rotations
- Decrease: Limit aggressive maneuvers
- Typical range: 1.0 - 5.0 rad/s

### Rate Controller Tuning

Rate controller parameters are configured per robot in:
`dynamics/px4_ctrl/config/control_config/px4_control_cfg.py`

See main PX4 control documentation for rate controller tuning.

## Integration with RL Training

This module can be used to:

1. **Validate low-level controllers** before RL training
2. **Generate expert demonstrations** for imitation learning
3. **Provide baseline performance** for comparison
4. **Test sim2real transfer** with real PX4 parameters

### Using as RL Reference

```python
from high_level_control import (
    PositionController,
    AttitudeController,
    PositionControllerConfig,
    AttitudeControllerConfig,
)

# In your RL environment
pos_controller = PositionController(num_envs=4096, ...)
att_controller = AttitudeController(num_envs=4096, ...)

# During training, compare RL policy with expert
expert_action = compute_expert_action(pos_controller, att_controller, ...)
policy_action = rl_agent.get_action(obs)

# Compute imitation loss
imitation_loss = F.mse_loss(policy_action, expert_action)
```

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     Hover Control Test                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │   Position Controller         │
              │  (position_controller.py)     │
              │                               │
              │  Input:  position, velocity   │
              │  Output: thrust, attitude     │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │   Attitude Controller         │
              │  (attitude_controller.py)     │
              │                               │
              │  Input:  attitude (quat)      │
              │  Output: angular rates        │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │   Rate Controller             │
              │  (PX4ControlPipeline)         │
              │                               │
              │  Input:  rates, thrust        │
              │  Output: motor commands       │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │   Motor Allocation            │
              │   + Motor Model               │
              │   + Angular Accel Filter      │
              └───────────────┬───────────────┘
                              │
                              ▼
                        ┌─────────┐
                        │ X500    │
                        │ Drone   │
                        └─────────┘
```

## Troubleshooting

### Issue: Drone doesn't take off
**Solution:**
- Check `hover_thrust` parameter matches robot mass
- Verify robot configuration is correct
- Increase velocity I-gains for better steady-state

### Issue: Oscillations around target
**Solution:**
- Reduce position P-gains
- Reduce velocity P-gains
- Increase velocity D-gain (Z-axis only)
- Check rate controller tuning

### Issue: Slow convergence
**Solution:**
- Increase position P-gains
- Increase velocity P-gains
- Check velocity limits
- Verify rate limits are not too restrictive

### Issue: Overshoot
**Solution:**
- Decrease position P-gains
- Add or increase velocity D-gain
- Reduce velocity limits
- Check integral windup limits

## References

1. **PX4 Position Control**:
   - `PX4-Autopilot/src/modules/mc_pos_control/PositionControl/`
   
2. **PX4 Attitude Control**:
   - `PX4-Autopilot/src/modules/mc_att_control/AttitudeControl/`
   
3. **Attitude Control Paper**:
   - Brescianini, D., Hehn, M., & D'Andrea, R. (2013)
   - "Nonlinear Quadrocopter Attitude Control"
   - ETH Zurich, Institute for Dynamic Systems and Control

4. **PX4 Documentation**:
   - https://docs.px4.io/main/en/flight_stack/controller_diagrams.html

## Future Enhancements

- [ ] Trajectory following (not just position hold)
- [ ] Velocity mode (direct velocity control)
- [ ] Manual mode with stick inputs
- [ ] Multi-waypoint navigation
- [ ] Collision avoidance integration
- [ ] Wind disturbance rejection
- [ ] Adaptive gain tuning
- [ ] Model predictive control (MPC) variant

## Contact

For questions or issues, please refer to the main project documentation or create an issue in the repository.
