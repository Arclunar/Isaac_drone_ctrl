# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Drone-Racer-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_racer_env_cfg:DroneRacerEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Racer-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_racer_env_cfg:DroneRacerEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_cfg.yaml",
    },
)

gym.register(
    id="Isaac-Drone-Position-Control-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_pos_ctrl_env_cfg:DronePositionControlEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_pos_ctrl_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_pos_ctrl_cfg:DronePosCtrlPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-Position-Control-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_pos_ctrl_env_cfg:DronePositionControlEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_pos_ctrl_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_pos_ctrl_cfg:DronePosCtrlPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-PX4-Control-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_px4_ctrl_env_cfg:DronePX4ControlEnvCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_px4_ctrl_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_px4_ctrl_cfg:DronePX4CtrlPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Drone-PX4-Control-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drone_px4_ctrl_env_cfg:DronePX4ControlEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_px4_ctrl_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_px4_ctrl_cfg:DronePX4CtrlPPORunnerCfg",
    },
)

# ======================== L2F Hover ======================== #

gym.register(
    id="Isaac-L2F-Hover-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.l2f_env_cfg:L2FHoverEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_l2f_cfg:L2FHoverPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-L2F-Hover-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.l2f_env_cfg:L2FHoverEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_l2f_cfg:L2FHoverPPORunnerCfg",
    },
)