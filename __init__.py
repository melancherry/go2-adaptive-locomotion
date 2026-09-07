# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from .go2_demo import UnitreeGo2RoughEnvCfg
from .aer_env import AERManagerBasedRLEnv
from . import agents
##
# Register Gym environments.
##


gym.register(
    id="Go2-Demo-v0",   # 你自定义的任务名称
    entry_point=f"{__name__}:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # 指向你自己的配置类（在同一文件中）
        "env_cfg_entry_point": f"{__name__}:UnitreeGo2RoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-Distill-v0",                     # 环境ID
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",  # 环境类（AER 奖励管理器版本）
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoEnv",  # 环境配置类
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",  # 蒸馏训练配置
    }
)