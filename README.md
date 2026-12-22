# Unitree GO2 Adaptive Locomotion (AERadaptive)

从 Gitee 迁移的 Unitree GO2 四足运动控制任务包，用于 Isaac Lab / Isaac Sim 中的粗糙地形运动强化学习。

当前仓库包含**代码实现、15 轮训练后的 student 策略视频，以及一次早期 PPO smoke test**。逐轮训练日志、最终 checkpoint、完整训练曲线、ONNX 和 MuJoCo sim-to-sim 结果尚未发布。

- GitHub：[melancherry/go2-adaptive-locomotion](https://github.com/melancherry/go2-adaptive-locomotion)
- 作品集页面：[GO2 Adaptive Locomotion](https://github.com/melancherry/embodied-ai-portfolio/blob/main/projects/go2-adaptive-control.md)
- 路线图：[docs/roadmap.md](docs/roadmap.md)
- 训练历史：[docs/training-history.md](docs/training-history.md)
- 源仓库：[cocoknow/yushugo2jiqigouaeradaptive](https://gitee.com/cocoknow/yushugo2jiqigouaeradaptive)

## 项目目标

在 Isaac Lab / Isaac Sim 中训练 Unitree GO2 的粗糙地形运动策略，并通过教师-学生蒸馏，把依赖特权观测的教师策略蒸馏成只依赖本体感知的学生策略，降低 sim-to-real 的观测差距。

核心问题：部署时学生没有特权观测，如何保持粗糙地形上的运动鲁棒性？

## 当前状态

已实现：

- GO2 粗糙地形环境：地形生成、机器人、观测、动作、命令、事件、奖励、课程和终止条件。
- 自定义 AER 奖励管理器：将正奖励与指数形式的惩罚项组合。
- 自定义奖励：能量效率、足端滑动惩罚、二阶动作平滑惩罚。
- 速度指令课程：跟踪奖励达标后扩大速度命令范围。
- 左右对称增强：镜像观测和动作。
- PPO、教师-学生蒸馏、学生 PPO 微调三套 runner 配置。
- 随机摩擦、质量、质心、初始位姿和推力扰动。

尚未包含：

- 15 轮的逐轮训练日志、完整训练曲线和 reward breakdown（`results/` 中另有早期 80 次迭代 smoke test）。
- 自有 checkpoint、ONNX 文件和部署脚本。
- MuJoCo sim-to-sim 脚本和结果。
- 最终 student checkpoint、逐轮训练日志和完整训练曲线。
- 缺失的 `go2_demo_velocity.py`：`Go2-velocity-Distill-v0` 注册项指向该文件，但 Gitee 快照中没有这个文件。

## 本地验证结果

2026-12-20 在 Isaac Sim 6.2 / Isaac Lab 3.0 / rsl-rl 5.5.1 上做了一次快速验证，产物在
[`results/`](results/README.md)：

- `results/go2_rough_demo.mp4`：10 s Go2 粗糙地形行走演示，最终 student 策略视频（项目记录）。
- `results/loss_curve.png`、`results/train_losses.csv`：本仓库 `Go2-Demo-v0` 的
  80 次 PPO 迭代 loss 记录（smoke test，未训出可用策略）。
- `results/loss_terms_zero.csv`、`results/loss_terms_random.csv`：15 个奖励项的加权均值。

详见 [`results/README.md`](results/README.md)。

## 仓库结构

```text
.
├── __init__.py
├── aer_env.py
├── go2_demo.py
├── mdp/
│   ├── commands.py
│   ├── curriculums.py
│   ├── rewards.py
│   └── symmetry.py
├── agents/
│   └── rsl_rl_ppo_cfg.py
├── results/
│   ├── go2_rough_demo.mp4
│   ├── loss_curve.png
│   ├── train_losses.csv
│   └── README.md
├── docs/
│   └── roadmap.md
├── LICENSE
├── README.md
└── README.en.md
```

## 核心文件

| 文件 | 作用 |
|---|---|
| `go2_demo.py` | GO2 粗糙地形环境、观测、命令、事件、奖励、课程和终止条件 |
| `aer_env.py` | 自定义 AER 奖励管理器和环境类 |
| `mdp/rewards.py` | 能量奖励、足端滑动惩罚、二阶动作平滑惩罚 |
| `mdp/curriculums.py` | 线速度和角速度命令课程 |
| `mdp/symmetry.py` | 左右对称观测/动作增强 |
| `agents/rsl_rl_ppo_cfg.py` | PPO、蒸馏、学生 PPO 微调配置 |

## 环境与依赖

- Isaac Lab / Isaac Sim
- RSL-RL
- PyTorch
- Gymnasium

这是一个 **Isaac Lab task package**，不是可以脱离 Isaac Lab 独立运行的训练项目。实际使用时需要把包放入 Isaac Lab 的任务扩展路径，或通过 `PYTHONPATH` 暴露给 Isaac Lab；具体路径取决于 Isaac Lab 版本。

## 任务 ID 与训练入口

`__init__.py` 注册了两个任务：

- `Go2-Demo-v0`：GO2 粗糙地形 PPO 任务。
- `Go2-velocity-Distill-v0`：GO2 蒸馏任务；指向 `go2_demo_velocity.py`，该文件当前缺失。

在 Isaac Lab 环境中的示例命令：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Go2-Demo-v0 \
  --headless
```

命令路径和参数会随 Isaac Lab 版本变化，以上是示例，不是已验证的固定入口。

## 已知缺口

- `go2_demo_velocity.py` 缺失，蒸馏任务暂时不能直接运行。
- 没有完整训练日志、训练曲线、自有 checkpoint、ONNX 和 MuJoCo sim-to-sim 结果。
- `results/loss_curve.png` 是 80 次迭代的 smoke test；该轮 `success_rate = 0`。
- `results/go2_rough_demo.mp4` 为最终 student 策略视频；逐轮日志和最终 checkpoint 尚未归档。
- 简历中提到的“自适应地形课程”在当前公开代码中更明确的是粗糙地形生成和速度命令课程；单独的地形等级课程不够明确。
- Gitee 快照中的 `unitree_go2_env_cfg.py` 是 Isaac Lab cartpole 模板残留，迁移时已删除。

## 证据边界

- 当前是**仿真项目**，没有真机 GO2 部署。
- 公开的 loss 曲线只是 80 次 PPO smoke test，不能作为训练完成的证据。
- 公开视频为 student 策略视频；逐轮训练日志和最终 checkpoint 尚未公开。
- 没有公开的自有策略成功率、完整训练曲线或 sim-to-sim 指标。
- 不是 benchmark 提交，不声称 SOTA。
- 不声称已经完成 sim-to-real。

## 许可证

本仓库使用 Mulan PSL v2。部分文件源自 Isaac Lab，带有 BSD-3-Clause 版权声明。
