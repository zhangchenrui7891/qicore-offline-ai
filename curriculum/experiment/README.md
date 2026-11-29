# 94 条工程指令的追加训练实验

此实验从五小时续训的第 20 步检查点开始。使用原有 8 条和新增 86 条原创工程指令。冻结编码路径，只更新末层 SwiGLU 的下投影和最终 RMSNorm，共 3,750,000 个参数。完整模型为 100,000,000 个参数。冻结路径的缓存仅为减少 CPU 重复计算。

从仓库根目录运行。在已有第 20 步检查点时直接用该文件。若需重建，先按根目录 README 运行第一个 100M 训练任务，再用 `scripts/engineering_cycle.py` 单次续训；从空的调度输出目录开始会产生第 20 步。已完成的实验在输出目录内保留了对应源文件 `source.pt`。

```bash
python curriculum/experiment/train.py --source runs/engineering-cycle/latest.pt --output runs/engineering-reproduction
python curriculum/benchmark.py runs/engineering-reproduction/checkpoint.pt
```

输出目录须为新目录。实验检查点保存推理所需权重，常驻续训沿用自己的完整优化器检查点。运行记录包含原始检查点哈希、语料哈希、训练步数及训练集上的答案字节损失。使用六道留出题报告泛化成绩。见[评分规则](../benchmark.md)。
