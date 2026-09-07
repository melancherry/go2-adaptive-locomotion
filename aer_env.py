from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from isaaclab.envs import ManagerBasedRLEnv
import torch
from isaaclab.managers import CommandManager, CurriculumManager, RewardManager, TerminationManager


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

class AERRewardManager(RewardManager):
    positive_terms = {"track_lin_vel_xy_exp","track_ang_vel_z_exp","feet_air_time","energy_new_actual"}
    sigma_aux = 0.2
    
    def compute(self, dt: float) -> torch.Tensor:
        # 1. 清空总奖励缓冲区
        self._reward_buf[:] = 0.0
        debug_values = {}

        # 2. 创建两个零张量，分别存放正奖励和负奖励
        positive_reward = torch.zeros_like(self._reward_buf)
        negative_reward = torch.zeros_like(self._reward_buf)

        # 3. 遍历所有奖励项
        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            # 跳过权重为0的项
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue

            # 计算该项的原始值（不含 dt）
            value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight

            # 更新 episode 累计奖励（含 dt，用于统计）
            self._episode_sums[name] += value * dt

            # 存储当前步的原始值（不含 dt，用于调试）
            self._step_reward[:, term_idx] = value

            # ----- 核心自定义逻辑 -----
            # 根据名称决定是正奖励还是负奖励
            if name in self.positive_terms:
                positive_reward += value
            else:
                negative_reward += value

            if name not in self.positive_terms:
                debug_values[name] = value.mean().item()

        # 4. 组合正负奖励：正奖励 × exp(负奖励 / sigma)
        self._reward_buf[:] = positive_reward * torch.exp(negative_reward / self.sigma_aux) * dt
        if self._env.common_step_counter % 100 == 0:
            print(f"\n[Step {self._env.common_step_counter}] 惩罚项贡献值:")
            for name, val in debug_values.items():
                print(f"  {name}: {val:.4f}")
            print(f"  negative 总和: {negative_reward.mean():.4f}")
            print(f"  total 奖励: {self._reward_buf.mean():.4f}")
        return self._reward_buf


class AERManagerBasedRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
    # note: this order is important since observation manager needs to know the command and action managers
    # and the reward manager needs to know the termination manager
    # -- command manager
        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)

        # call the parent class to load the managers for observations and actions.
        super().load_managers()

        # prepare the managers
        # -- termination manager
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        # -- reward manager
        self.reward_manager = AERRewardManager (self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        # -- curriculum manager
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)

        # setup the action and observation spaces for Gym
        self._configure_gym_env_spaces()

        # perform events at the start of the simulation
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

