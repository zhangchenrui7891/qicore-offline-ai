# 五小时续训任务

从仓库根目录，使用已安装本项目和 PyTorch 的 Python 环境运行。首次启动需要已有的 100M 工程指令检查点，生成命令见[仓库说明](../README.md)。

```bash
python scripts/engineering_cycle.py --repeat
```

首次启动立即执行。调度器把下次计划时间（Unix 时间戳）原子写入 `runs/engineering-cycle/schedule.json`。重启后沿用原来的五小时间隔。主机离线错过多个时段时，恢复后补跑一轮。单次手动续训可省略 `--repeat`。同一输出目录共用文件锁，训练和评测子进程也持锁，第二个实例启动时会退出。

每轮从 `latest.pt` 继续训练 10 步，首次使用 `runs/engineering-100m/checkpoint.pt`。候选模型完成留出集评测后成为新的 `latest.pt`，评测结果与训练指标写入对应的 `step-<步数>.json`。如果评测失败，下一次执行会重试已训练的候选模型。中断发生在模型和报告先后发布之间时，下一次执行会补发报告。为保留足够的写入空间，请按仓库说明预留约 3.6 GB 用于三个完整检查点。

启动命令需要一个持续运行的 Linux 进程。工作区重建后，应恢复 `runs/engineering-cycle/` 并重新运行同一命令。对长期在线的主机，可将这条命令交给已有的进程管理器，并使用安装该项目的 Python 解释器绝对路径。检查日志中的 `Next engineering cycle at`（UTC）可查看下次计划时间，检查 `step-*.json` 可确认已经完成的训练轮次。
