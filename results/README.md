# 本地验证结果（2026-12-20）

环境：Isaac Sim 6.2.0 / Isaac Lab 3.0.0 / rsl-rl-lib 5.5.1，GPU NVIDIA L40。
这些产物是一次**快速验证**，不是完整训练结果。

## 文件

| 文件 | 说明 |
|---|---|
| `go2_rough_demo.mp4` | 10 s、50 fps、1280×720 的 Go2 粗糙地形行走视频 |
| `loss_curve.png` | 80 次 PPO 迭代的 loss 曲线 |
| `train_losses.csv` | 逐 iteration 的 value / surrogate / entropy / symmetry loss 与平均动作标准差 |
| `loss_terms_zero.csv` | 零动作 rollout 下 15 个奖励项的加权均值 |
| `loss_terms_random.csv` | 随机动作 rollout 下 15 个奖励项的加权均值 |

## 演示视频

- 环境与奖励使用本仓库 `Go2-Demo-v0`（`go2_demo.py` + `aer_env.py`）。
- 策略使用 Isaac Lab 官方预训练 checkpoint，**不是本仓库训练出的策略**：
  `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Rough-UnitreeGo2_physx_none_rsl_rl.pt`
  （Isaac-Velocity-Rough-UnitreeGo2，物理 PhysX、无渲染后端）。
- 为使官方 checkpoint 的动作与训练时一致，演示时把 `actions.joint_pos.scale` 设为官方使用的 `0.25`；观测噪声关闭；命令设为前进 `0.4–0.5 m/s`；初始地形等级设为 0；关闭命令调试标记。
- 录制结果：520 步（其中 500 步录制成 10 s 视频），0 次摔倒，前进 3.57 m，平均前进速度 0.342 m/s。
- 生成脚本：工作目录中的 `record_demo.py`。

## PPO loss（smoke test）

- 配置：`PPORunnerCfg` 原始 PPO 超参（`num_steps_per_env=24`、5 epochs、4 minibatches、
  `lr=1e-3` adaptive、开启 symmetry data augmentation），8 个环境，80 次迭代，共 15,360 条
  env transition，训练循环约 58 s。
- `value_loss`：0.065972 → 0.000083。
- `surrogate_loss`：0.096467 → -0.038253（后续在约 -0.02 到 -0.04 间波动）。
- `entropy`：17.035 → 17.167（rsl_rl console 中记为 "entropy loss"，实际是策略平均熵）。
- `symmetry_loss`：0.128929 → 0.009407。
- 这 80 次迭代中 `success_rate=0`，回合在约 88.6 步时 100% 因 `base_contact` 结束，
  `Mean reward` 显示 0.00。因此它只验证了 loss 管线与数值记录，没有训出可用策略。
  仓库原始配置为 `max_iterations=50000`。
- 仓库自带的统一训练入口在当前环境启动 Kit 时会崩溃挂起，因此用工作目录中的
  `train_probe.py`（同一套 `AppLauncher` 路径，直接构造 RSL-RL runner）记录 loss。

## 奖励项快照

规则：`step_reward = sum(positive) * exp(sum(negative) / 0.2) * dt`，`dt = 0.02`。
正项为 `track_lin_vel_xy_exp`、`track_ang_vel_z_exp`、`feet_air_time`、`energy_new_actual`。

| 指标 | 零动作 | 随机动作 |
|---|---:|---:|
| 正项合计 | 2.65434 | 1.34193 |
| 负项合计 | -0.19033 | -4.26088 |
| env step reward | 0.0239528 | 1.32e-06 |

4 个环境 × 200 步，由工作目录中的 `run_loss.py` 生成。

## Isaac Lab 3.0 兼容性修改

1. `mdp/__init__.py`：`isaaclab_tasks.manager_based.locomotion.velocity.mdp` →
   `isaaclab_tasks.core.velocity.mdp`。
2. `agents/rsl_rl_ppo_cfg.py`：symmetry 改用仓库自身的 `mdp.symmetry`；为 `PPORunnerCfg`
   补充 `obs_groups = {"actor": ["policy"], "critic": ["policy"]}`。
3. `mdp/rewards.py`：3.x 的 `ActionManager` 不再提供 `_prev_prev_action`，旧实现会静默返回 0；
   现在自行维护 `_aer_prev_prev_action`。
4. `mdp/symmetry.py`：补齐 policy 观测项名（`joint_pos`、`joint_vel`、`actions`、`height_scan`）。

`go2_demo.py` 未改动。
