# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def energy_new_actual(env, asset_cfg=SceneEntityCfg("robot"), sigma_lin=1000.0, sigma_ang=500.0, clip_lin=0.2, clip_ang=0.2):
    """鼓励高效运动的能量奖励（防止偷懒不动）"""
    asset = env.scene[asset_cfg.name]
    # 关节速度和力矩
    joint_vel = asset.data.joint_vel
    joint_torque = asset.data.applied_torque
    # 分子：瞬时功率之和
    energy = torch.sum(torch.abs(joint_vel * joint_torque), dim=1)
    # 基座速度（局部坐标系）
    base_lin_vel_x = asset.data.root_lin_vel_b[:, 0]
    base_ang_vel_z = asset.data.root_ang_vel_b[:, 2]
    # 分母：速度归一化（防止静止时除以零）
    denom = (
        sigma_lin * torch.clamp(torch.abs(base_lin_vel_x), min=clip_lin)
        + sigma_ang * torch.clamp(torch.abs(base_ang_vel_z), min=clip_ang)
    )
    # 返回指数奖励 (0~1)
    return torch.exp(-energy / denom)

# ========== 足端滑动惩罚 ==========
def feet_slip(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold_force=0.1):
    """
    惩罚足端在接触地面时的水平滑动速度。
    - sensor_cfg: 接触传感器配置，通常指向 contact_forces
    - asset_cfg: 机器人配置，默认 "robot"
    - threshold_force: 接触力阈值，大于此值认为足端触地
    """
    # 1. 获取接触传感器数据
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w  # (num_envs, num_bodies, 3)

    # 2. 获取足端的身体索引（根据 body_names 过滤）
    body_ids = sensor_cfg.body_ids  # 列表或张量，表示足端在机器人 body 列表中的索引

    # 3. 获取机器人数据
    robot = env.scene[asset_cfg.name]

    # 4. 获取足端在世界坐标系中的线速度（仅取水平 x、y 分量）
    #    robot.data.body_lin_vel_w 形状: (num_envs, num_bodies, 3)
    lin_vel_w = robot.data.body_lin_vel_w[:, body_ids, :]  # (num_envs, num_feet, 3)
    horizontal_vel_sq = lin_vel_w[:, :, :2].pow(2).sum(dim=-1)  # (num_envs, num_feet)

    # 5. 判断足端是否接触地面（接触力大于阈值）
    force_mag = torch.norm(forces, dim=-1)  # (num_envs, num_bodies)
    # 只取足端对应的力
    foot_forces = force_mag[:, body_ids]  # (num_envs, num_feet)
    contact_mask = foot_forces > threshold_force  # (num_envs, num_feet)

    # 6. 计算滑动惩罚：只有触地的足端才算滑动
    slip_penalty = torch.sum(horizontal_vel_sq * contact_mask.float(), dim=-1)  # (num_envs,)

    # 7. 返回（惩罚）
    return slip_penalty

def action_second_order_l2(env, action_name: str = None):
    """
    二阶动作平滑性惩罚（动作加速度）

    Isaac Lab 3.x 的 ActionManager 只保留 ``_action`` 和 ``_prev_action``，
    这里自行维护上上步动作 ``_aer_prev_prev_action``。如果内部属性不存在，返回零惩罚。
    """
    action_mgr = env.action_manager
    a_t = getattr(action_mgr, "_action", None)
    a_t1 = getattr(action_mgr, "_prev_action", None)
    if a_t is None or a_t1 is None:
        return torch.zeros(env.num_envs, device=env.device)

    a_t2 = getattr(action_mgr, "_aer_prev_prev_action", None)
    if a_t2 is None:
        a_t2 = torch.zeros_like(a_t)
    # 环境 reset 后动作历史会被清零，避免第一帧用到旧 episode 的历史动作
    fresh = env.episode_length_buf <= 1
    if fresh.any():
        a_t2 = torch.where(fresh.unsqueeze(-1), torch.zeros_like(a_t2), a_t2)

    second_diff = a_t - 2 * a_t1 + a_t2
    # 供下一步使用：保存当前的上一步动作
    action_mgr._aer_prev_prev_action = a_t1.clone()
    return torch.sum(second_diff ** 2, dim=-1)