from __future__ import annotations
import math
from dataclasses import MISSING

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    ranges: UniformVelocityCommandCfg.Ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 0.2),      # 初始上限 0.2 m/s
        lin_vel_y=(0.0, 0.2),
        ang_vel_z=(0.0, 0.2),
        heading=(0.0, 0.0),
    )
    
    limit_ranges: UniformVelocityCommandCfg.Ranges = UniformVelocityCommandCfg.Ranges( 
        lin_vel_x=(-0.5, 3.5),
        lin_vel_y=(-1.0, 1.0),
        ang_vel_z=(-1.0, 1.0),
        heading=(-math.pi, math.pi),
    )
