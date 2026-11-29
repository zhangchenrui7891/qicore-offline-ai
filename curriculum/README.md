# 中文软件工程指令课程

目标是让模型在给定接口、允许修改的范围和输出格式下交付能验证的结果。当前小实验覆盖短指令、代码、命令、审查和澄清。后续仓库级任务需另行准备能容纳仓库上下文的模型和测试环境。

## 从公开资料设计练习

| 课程与来源 | 给模型的任务 | 如何验收 |
|---|---|---|
| Exercism Python，MIT；已选用四个答案 | 将中文规格实现为指定签名的函数，只交付 Python 源码 | 用题目原有测试验收行为，同时独立检查签名和格式。[固定版本](https://github.com/exercism/python/tree/479f11b44b02337b0413e805b948491c2179615a/exercises/practice) |
| Software Carpentry，《Version Control with Git》，教材 CC BY 4.0，示例软件通常为 MIT；课程索引 | 从“记录变更”“历史”“冲突”依次设计练习。例如要求只查看已暂存的改动，输出一条命令 | 在临时仓库里同时制造 staged 和 unstaged 差异，检查命令的输出和执行前后索引。[课程章节](https://github.com/swcarpentry/git-novice/tree/ae48b336d0b820525f8370262d10b745ec3e99ad/episodes) · [许可](https://github.com/swcarpentry/git-novice/blob/ae48b336d0b820525f8370262d10b745ec3e99ad/LICENSE.md) |
| Google Engineering Practices，CC BY 3.0；课程索引 | 给出函数契约和待审补丁，要求指出一个可复现的错误，提交最小回归断言。再给一条规格不全的工单，要求先澄清 | 回归断言在旧实现上失败、修正后通过；澄清问题应解决影响实现的歧义。[代码评审课](https://github.com/google/eng-practices/blob/3bb3ec25b3b0199f4940b1aa75f0ac5c5753301c/review/reviewer/looking-for.md) · [许可](https://github.com/google/eng-practices/blob/3bb3ec25b3b0199f4940b1aa75f0ac5c5753301c/LICENSE) |
| SWE-Gym，后续仓库级训练候选 | 从真实 issue、起始提交和测试环境构造修复任务。作者报告约 2,400 个任务，来自 11 个 Python 仓库 | 补丁须通过故障复现和原有测试，并遵守工单的修改范围。采集前逐项核对原仓库、补丁和轨迹的许可，按上游说明清理可泄露答案的 Git 历史。[项目说明](https://github.com/SWE-Gym/SWE-Gym/tree/005c2fbeda594d329f53770707b2ae7832aa6ac8) |

## 数据来源与切分

- `train.jsonl` 包含 8 条中文指令。前四条的答案取自 Exercism 的 leap、reverse-string、hamming、isogram 参考实现，中文指令为本次编写。每条记录的 `source` 给出上述固定版本中的原始路径。复制时仅去掉文件末尾换行，保留版权与许可。[MIT 声明](LICENSE-Exercism.txt)
- 其余四条为本次编写的 Git、代码审查和需求澄清任务。课程文档仅作教学参考。SWE-Gym 属于后续课程，当前训练集不包含其轨迹。
- `heldout.jsonl` 为两条另写的格式约束题，分别要求一条 Git 命令和一个 Python 表达式。训练命令只读取 train 文件。扩展到仓库级数据时，先按来源仓库和任务家族分组切分，再去除重复 issue、近似补丁和翻译副本；新建独立盲测集，用于最终报告。
- 四个 Exercism 参考答案通过所选版本的 39 项原题测试。这衡量的是标签质量。模型输出另行评测。

## 复现实验

在仓库根目录完成主 README 中的 CPU 安装步骤后运行：

```bash
torchrun --standalone --nproc-per-node=1 --module qicore_training.trainer.cli \
  --instructions curriculum/train.jsonl --output-dir runs/engineering
python curriculum/evaluate.py runs/engineering/checkpoint.pt > runs/engineering/eval.json
```

训练从随机初始化开始，使用 115,008 个参数、2 条/批和 512 字节窗口，逐行读取 JSONL。交叉熵只计算答案和结束符；指令及右侧填充被屏蔽。10 步一共取样 20 条，包含循环读取的重复样本。评测使用贪心解码，最多生成 64 字节；完整答案和结束符都匹配才算通过。这里选择了输出形式明确的短题。开放式代码任务应以行为测试和约束满足情况分别打分。

本次 CPU 训练首末步 loss 为 5.449890 和 5.207989；两条留出题均生成了重复换行，精确匹配 0/2。后续比较指令能力时，应分别报告隐藏测试通过率、输出格式通过率、越界修改率，以及确需澄清时能否问中缺失条件。

## 扩充训练语料与独立评测

追加实验使用 94 条训练指令，涵盖 Git、测试、故障排查、格式约束和需求澄清。六道留出题按 Git 参数、JSON、Python 语法树或指定选项评分。模型输出仅作为文本解析。[追加实验](experiment/README.md) · [评分规则](benchmark.md)
