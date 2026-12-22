> 本文是 2026-12-20 左右的路线图记录；其中“只有 80 次 smoke test / 官方 checkpoint 视频”等状态已由后续 15 轮训练和 student 视频更新，当前状态以 README 和 [training-history.md](training-history.md) 为准。

# GO2 项目路线图

目标是让 GO2 四足运动控制项目形成可复现、可展示、可验证的算法证据：从当前代码和环境验证，推进到自有策略、教师-学生蒸馏、ONNX/MuJoCo sim-to-sim 和完整项目报告。

参考模板：`xiaoms22/soarm101` 的项目页和文档结构。其 GitHub 中没有独立的 GO2 项目，只有作品集里的四足机器人经历摘要；因此 GO2 的具体实验规划按 SO-ARM101 模板适配。

## 模板映射

| 参考模板 | GO2 对应内容 | 当前状态 |
|---|---|---|
| Portfolio project page | `projects/go2-adaptive-control.md` | 已有，需要补结果链接和阶段状态 |
| `README.md` | 仓库入口、结果、运行方式 | 已有，需要更新结果描述 |
| `docs/project-report.md` | GO2 项目报告 | 待补 |
| `docs/project-roadmap.md` | 本文件 | 已补 |
| `docs/experiment-log-template.md` | 训练和评估记录 | 待补 |
| `docs/collect-log.md` | 训练日志 | 待补 |
| `docs/data-collection-protocol.md` | 数据采集协议 | 不适用；改为环境与地形协议 |
| `docs/local-deployment-smoke-test.md` | PPO smoke test / 渲染检查 | 待补 |
| `docs/live-deployment-smoke-test.md` | ONNX / MuJoCo sim-to-sim | 待补 |
| `docs/hilserl-usage-and-interview-guide.md` | 在线 RL 指南 | 不适用；当前路线是 PPO + 蒸馏 |

## 当前基线

已完成：

- GO2 粗糙地形环境、AER 奖励管理器、能量/足滑/动作平滑奖励、速度课程、对称性增强。
- PPO、教师-学生蒸馏、学生微调配置。
- Isaac Sim 6.2 / Isaac Lab 3.0 / rsl-rl 5.5.1 下的 80 次 PPO 迭代 smoke test。
- 80 次迭代的 loss 曲线和奖励项快照。
- 使用 Isaac Lab 官方预训练 GO2 checkpoint 的 10 秒粗糙地形演示视频。

尚未完成：

- 本仓库训练出的可用策略。
- 完整 PPO 训练曲线、reward 曲线和成功率。
- 自有 checkpoint 的抓取/行走视频。
- `go2_demo_velocity.py` 和教师-学生蒸馏结果。
- ONNX 导出和 MuJoCo sim-to-sim。
- 消融实验。

## Phase 0：证据标注与模板对齐

任务：

- 在 README、作品集和视频说明中标注：当前视频使用 Isaac Lab 官方预训练 checkpoint，不是本仓库训练出的策略。
- 把 `results/loss_curve.png` 明确标为 80 次迭代的 PPO smoke test，不是训练结果。
- 补 `docs/project-report.md`、`docs/experiment-log.md`、`docs/smoke-test.md`。
- 在作品集项目页加入 Report、Demo、结果链接和边界说明。

验收标准：

- 任何“训练成功”或“策略效果”表述都能对应到自有 checkpoint 或明确标注的官方 checkpoint。
- 读者能区分：环境验证、官方 checkpoint 演示、本仓库 PPO smoke test、完整训练、蒸馏、sim-to-sim。

## Phase 1：可复现 PPO 基线

任务：

- 在 Isaac Lab 3.0 环境中复现 `Go2-Demo-v0` 训练。
- 先跑 80 次迭代确认 loss 管线，再跑 1,000、5,000 和完整 50,000 次迭代。
- 记录：actor/value/surrogate loss、mean reward、mean episode length、success rate、base_contact 终止率、平均前进速度。
- 保存每个阶段的 checkpoint。
- 用本仓库训练出的 checkpoint 录制 10 秒视频。

验收标准：

- 有完整训练曲线和 reward 曲线。
- 成功率或前进距离相对初始策略有可测变化。
- 视频明确对应本仓库 checkpoint。
- 不把 80 次 smoke test 当成训练结果。

## Phase 2：教师-学生蒸馏

任务：

- 恢复 `go2_demo_velocity.py`，确认 `Go2-velocity-Distill-v0` 可以启动。
- 训练并保存教师 checkpoint。
- 运行蒸馏，得到仅依赖本体感知的学生策略。
- 如有需要，运行学生 PPO 微调。
- 对比教师和学生的速度跟踪、姿态稳定、足端滑移和对抗扰动表现。

验收标准：

- 有一条可复现的教师→学生链路。
- 有教师和学生各自的 checkpoint、评估曲线和失败模式。
- 明确区分教师特权观测与学生部署观测。

## Phase 3：ONNX 与 MuJoCo sim-to-sim

任务：

- 导出学生策略到 ONNX。
- 编写或恢复 MuJoCo sim-to-sim 脚本。
- 在 MuJoCo 中测试平地、斜坡、粗糙地形和固定速度指令。
- 对比 Isaac Lab 与 MuJoCo 的速度跟踪、姿态稳定和摔倒率。

验收标准：

- 有 ONNX 文件、加载脚本和 sim-to-sim 指标。
- 能解释 Isaac Lab 与 MuJoCo 的差异来源。
- 不把 sim-to-sim 写成真机 sim-to-real。

## Phase 4：消融实验

任务：

- AER 奖励管理器 vs 普通加权求和。
- 能量奖励、足滑惩罚、二阶动作平滑的逐项消融。
- 对称性增强 vs 无增强。
- 速度课程 vs 固定速度命令。
- 如有条件，加入地形等级课程对照。

验收标准：

- 每个消融至少记录 reward、success rate、摔倒率和训练稳定性。
- 结论对应具体实验，不把未跑过的结果写成经验结论。

## Phase 5：项目报告与展示

任务：

- 完成 `docs/project-report.md`：目标、环境、奖励、模型、训练、结果、失败、边界、下一步。
- 完成作品集项目页更新和 30 秒项目简介。
- 准备 3 张核心图：环境/地形、训练曲线、教师-学生对比。
- 准备 1 段自有策略视频和 1 段失败案例视频。

验收标准：

- 报告中的每个结果都能对应代码、日志、checkpoint 或视频。
- 边界清楚：仿真、固定任务、无真机 GO2、无 SOTA 宣称。

## 验收分级

| 等级 | 内容 | 用途 |
|---|---|---|
| 最低线 | 80 次 smoke test + 官方 checkpoint 演示 + 明确标注 | 证明环境和奖励管线能跑 |
| 推荐线 | 自有 PPO checkpoint + reward/成功率曲线 + 自有策略视频 | 证明能训练和评估 |
| 加分线 | 教师-学生蒸馏 + ONNX/MuJoCo sim-to-sim + 消融 | 证明算法链路的完整性 |
