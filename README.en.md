# Unitree GO2 Adaptive Locomotion (AERadaptive)

A Unitree GO2 quadruped locomotion task package migrated from Gitee for Isaac Lab / Isaac Sim.

The repository currently contains **implementation code, a video of the student policy after 15 training runs, and an early PPO smoke test**. Per-run training logs, the final checkpoint, full training curves, ONNX files, and MuJoCo sim-to-sim results are not published yet.

- GitHub: [melancherry/go2-adaptive-locomotion](https://github.com/melancherry/go2-adaptive-locomotion)
- Portfolio page: [GO2 Adaptive Locomotion](https://github.com/melancherry/embodied-ai-portfolio/blob/main/projects/go2-adaptive-control.md)
- Roadmap: [docs/roadmap.md](docs/roadmap.md)
- Training history: [docs/training-history.md](docs/training-history.md)
- Source: [cocoknow/yushugo2jiqigouaeradaptive](https://gitee.com/cocoknow/yushugo2jiqigouaeradaptive)

## Project Goal

Train a robust rough-terrain locomotion policy for Unitree GO2 in Isaac Lab / Isaac Sim, then distill a privileged teacher policy into a student policy that uses only proprioceptive observations at deployment time.

Core question: how can a legged policy stay robust on rough terrain when the deployed student does not have the teacher's privileged observations?

## Current Status

Implemented:

- GO2 rough-terrain environment: terrain generation, robot, observations, actions, commands, events, rewards, curriculum, and terminations.
- Custom AER reward manager: combines positive rewards with an exponential penalty term.
- Custom rewards: energy efficiency, foot-slip penalty, and second-order action smoothness.
- Velocity-command curriculum: expands the command range after tracking reward is high.
- Left-right symmetry augmentation for observations and actions.
- Three runner configs: PPO, teacher-student distillation, and student PPO fine-tuning.
- Randomized friction, mass, center of mass, reset pose, and push disturbances.

Not included yet:

- Per-run training logs, full training curves, and reward breakdown for the 15-run training (`results/` also contains an early 80-iteration smoke test).
- Checkpoints trained in this repository, ONNX files, and deployment scripts.
- MuJoCo sim-to-sim scripts and results.
- The final student checkpoint, per-run training logs, and full training curves.
- The missing `go2_demo_velocity.py` file: `Go2-velocity-Distill-v0` points to it, but the Gitee snapshot does not contain it.

## Local Validation Results

A quick validation run on 2026-12-20 used Isaac Sim 6.2, Isaac Lab 3.0, and rsl-rl 5.5.1. The artifacts are in [`results/`](results/README.md):

- `results/go2_rough_demo.mp4`: 10 s rough-terrain Go2 walking demo of the final student policy (project record).
- `results/loss_curve.png` and `results/train_losses.csv`: 80 PPO iterations of this repository's `Go2-Demo-v0` (smoke test; no usable policy yet).
- `results/loss_terms_zero.csv` and `results/loss_terms_random.csv`: weighted means of 15 reward terms.

## Repository Layout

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

## Core Files

| File | Purpose |
|---|---|
| `go2_demo.py` | GO2 rough-terrain environment, observations, commands, events, rewards, curriculum, and terminations |
| `aer_env.py` | Custom AER reward manager and environment class |
| `mdp/rewards.py` | Energy reward, foot-slip penalty, and second-order action smoothness penalty |
| `mdp/curriculums.py` | Linear and angular velocity command curriculum |
| `mdp/symmetry.py` | Left-right symmetric observation/action augmentation |
| `agents/rsl_rl_ppo_cfg.py` | PPO, distillation, and student PPO fine-tuning configs |

## Requirements

- Isaac Lab / Isaac Sim
- RSL-RL
- PyTorch
- Gymnasium

This is an **Isaac Lab task package**, not a standalone training project. It must be placed in an Isaac Lab task extension path or exposed to Isaac Lab through `PYTHONPATH`; the exact path depends on the Isaac Lab version.

## Task IDs and Training Entry Point

`__init__.py` registers two tasks:

- `Go2-Demo-v0`: GO2 rough-terrain PPO task.
- `Go2-velocity-Distill-v0`: GO2 distillation task; it points to `go2_demo_velocity.py`, which is currently missing.

Example command inside an Isaac Lab environment:

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Go2-Demo-v0 \
  --headless
```

The script path and arguments depend on the Isaac Lab version. The command above is an example, not a fixed verified entry point.

## Known Gaps

- `go2_demo_velocity.py` is missing, so the distillation task cannot run yet.
- No full training logs, full training curves, checkpoints trained in this repository, ONNX files, or MuJoCo sim-to-sim results.
- `results/loss_curve.png` is an 80-iteration smoke test; `success_rate = 0` in that run.
- `results/go2_rough_demo.mp4` shows the final student policy; per-run logs and the final checkpoint are not archived yet.
- The "adaptive terrain curriculum" described in the resume is only partly represented in the public code: the repository has rough-terrain generation and a velocity-command curriculum, but a separate terrain-level curriculum is not clearly present.
- `unitree_go2_env_cfg.py` in the Gitee snapshot was an unused Isaac Lab cartpole template and was removed during migration.

## Boundary Statement

- This is a **simulation-only** project; there is no real GO2 deployment.
- The published loss curve is an 80-iteration PPO smoke test, not evidence of a completed training run.
- The published video shows the student policy; per-run training logs and the final checkpoint are not published.
- There are no published self-trained success rates, full training curves, or sim-to-sim metrics.
- This is not a benchmark submission and does not claim SOTA.
- No claim of completed sim-to-real transfer.

## License

Mulan PSL v2. Some files originate from Isaac Lab and carry BSD-3-Clause headers.
