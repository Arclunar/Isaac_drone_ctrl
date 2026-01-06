# PX4 Control Environment for Isaac Drone Control

This document describes how to use the PX4-style control environment for training and testing drone agents.

## Overview

The PX4 control environment (`Isaac-Drone-PX4-Control-v0`) integrates the full PX4 control pipeline into IsaacLab:

1. **Rate Controller**: PID-based angular rate controller with integral anti-windup
2. **Control Allocation**: Rotor geometry-based control allocation
3. **Motor Model**: First-order motor dynamics with RPM mode
4. **Force/Torque Computation**: Physics-based thrust and torque calculation

## Action Space

The action space consists of 4 values, all normalized to [-1, 1]:

- `throttle` (0-1): Normalized thrust command (0 = no thrust, 1 = max thrust)
- `roll_rate` (-1 to 1): Desired roll rate scaled by max_rate
- `pitch_rate` (-1 to 1): Desired pitch rate scaled by max_rate
- `yaw_rate` (-1 to 1): Desired yaw rate scaled by max_rate

## Configuration

### Robot Configuration

The environment supports multiple predefined robot configurations in `dynamics/config/robot_config/quad_config.py`:

- **generic_quad**: Generic 1kg quadcopter
- **crazyflie**: Bitcraze Crazyflie 2.x (27g nano drone)
- **racing**: 500g racing drone
- **large_quad**: 3kg large quadcopter

To change the robot configuration, edit `tasks/drone_racer/drone_px4_ctrl_env_cfg.py`:

```python
@configclass
class ActionsCfg:
    px4_control_action = mdp.PX4ControlActionCfg(
        asset_name="robot",
        robot_config_name="crazyflie",  # Change this to your desired config
        debug_vis=False,
    )
```

### Control Parameters

Control gains and motor parameters are automatically scaled based on the robot configuration. To customize, modify `dynamics/config/control_config/px4_control_cfg.py`.

## Training

### Using RSL-RL

```bash
cd /workspace/isaac/isaac_drone_ctrl
python scripts/train.py --task Isaac-Drone-PX4-Control-v0 --num_envs 4096
```

### Using SKRL

```bash
cd /workspace/isaac/isaac_drone_ctrl
python scripts/train.py --task Isaac-Drone-PX4-Control-v0 --agent skrl_ppo --num_envs 4096
```

## Testing/Playing

To test a trained model:

```bash
cd /workspace/isaac/isaac_drone_ctrl
python scripts/play.py --task Isaac-Drone-PX4-Control-Play-v0 --checkpoint /path/to/model.pt
```

Or to test with random actions:

```bash
python scripts/play.py --task Isaac-Drone-PX4-Control-Play-v0
```

## Environment Files

- **Environment Config**: `tasks/drone_racer/drone_px4_ctrl_env_cfg.py`
- **Action Implementation**: `tasks/drone_racer/mdp/px4_actions.py`
- **Control Pipeline**: `dynamics/px4_control_pipeline.py`
- **Robot Configs**: `dynamics/config/robot_config/quad_config.py`
- **Control Configs**: `dynamics/config/control_config/px4_control_cfg.py`

## Key Features

### 1. Physically Accurate Control

The PX4 control pipeline replicates the actual PX4 flight controller behavior:
- PID rate controller with integral anti-windup
- I-term reduction for large errors (>400°)
- Rotor geometry-based control allocation
- First-order motor dynamics with asymmetric time constants

### 2. Sim2Real Transfer

The configuration-driven design enables easy sim2real transfer:
1. Train in simulation with generic_quad config
2. Fine-tune parameters to match real drone
3. Deploy the learned policy with minimal modifications

### 3. Debugging and Monitoring

The action term exposes internal states for debugging:
- `motor_thrusts`: Individual motor thrust outputs
- `rate_error`: Angular rate tracking errors
- `controller_integral`: Integral terms
- `throttle_frac`: Throttle fraction used

Access these in rewards/observations:

```python
# In your reward function
motor_thrusts = env.action_manager.get_term("px4_control_action").motor_thrusts
rate_error = env.action_manager.get_term("px4_control_action").rate_error
```

## Comparison with Position Control

| Feature | Position Control | PX4 Control |
|---------|-----------------|-------------|
| Action Space | Position + Yaw | Throttle + Rates |
| Control Level | High-level | Low-level |
| Sim2Real | Difficult | Easy |
| Learning Difficulty | Easier | Harder |
| Real-world Match | Approximate | Accurate |

## Troubleshooting

### Drone not responding to actions

- Check that `robot_config_name` matches your robot asset
- Verify control gains are appropriate for your robot mass/inertia
- Enable debug visualization: `debug_vis=True` in ActionsCfg

### Training instability

- Reduce learning rate in agent config
- Increase `entropy_loss_scale` for more exploration
- Adjust reward weights in `RewardsCfg`

### Motor saturation

- Reduce max_rate in control config
- Lower reward weights for aggressive maneuvers
- Increase motor time constants for smoother response

## Advanced Customization

### Creating Custom Robot Config

1. Add new config in `dynamics/config/robot_config/quad_config.py`:

```python
@dataclass
class MyDroneConfig(QuadrotorConfig):
    mass: float = 0.8
    arm_length: float = 0.15
    inertia: tuple = (0.005, 0.005, 0.008)
    # ... other parameters
```

2. Update `ALL_CONFIGS` dict:

```python
ALL_CONFIGS = {
    # ... existing configs
    "my_drone": MyDroneConfig(),
}
```

3. Use in environment: `robot_config_name="my_drone"`

### Modifying Control Pipeline

To customize the control behavior, edit `dynamics/px4_control_pipeline.py` or create a subclass of `PX4ControlPipeline`.

## References

- PX4 rate controller: `PX4-Autopilot/src/lib/rate_control/`
- Motor model: `aerial_gym_simulator/aerial_gym/control/motor_model.py`
- IsaacLab actions: [IsaacLab Documentation](https://isaac-sim.github.io/IsaacLab/)
