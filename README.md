# qicore-offline-ai
栖核离线 AI · 浏览器本地推理、中文证据问答与突显网络工作台

## 快速开始（本地 CPU 验证）

仓库中的 `index.html` 和 `QiCore_SN.html` 是浏览器工作台。Python 包 `qicore_training` 是独立的训练参考实现，使用自己的字节语料和权重格式。以下命令适用于 Linux、Python 3.12 和 CPU 版 PyTorch，从仓库根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install -e '.[dev]'
pytest -q
torchrun --standalone --nproc-per-node=1 --module qicore_training.trainer.cli
```

默认模型有 115,008 个可训练参数，使用两层 decoder、64 维隐藏状态、4 个查询头和 2 个 KV 头。注意力采用 RoPE 和因果掩码，前馈层采用 SwiGLU，残差分支使用预置 RMSNorm。输出投影复用输入嵌入。模型配置会在分配权重前校验 100M 参数和 2048 序列长度上限。

训练器从包内的 967 字节中文语料中按序读取字节，文件结束后循环读取。每批 2 条序列，每条有 128 个输入字节，以右移一位的字节作为目标。固定种子 42，进行 10 次 AdamW 更新，共计算 2,560 个目标字节的交叉熵。重复出现的语料只用于检查训练管道。

命令逐步打印 loss，并将完整曲线、最终 loss 和训练循环耗时写入 `runs/tiny/metrics.json`。同目录的 `checkpoint.pt` 保存模型参数、优化器状态和步数。可用 `--output-dir` 为每次运行指定单独目录。源码入口见 [Trainer](src/trainer/loop.py) 和 [后端契约](src/backends/base.py)。

## 在 GitHub Actions 上运行 CI

向分支 push 或打开 pull request 会启动四个相互独立的 CPU 作业。可以在 **Actions → Training reference** 查看 Ruff、单元测试、10 步训练和双进程 Gloo 的结果。冒烟训练使用默认的 115,008 参数模型；产物 `cpu-smoke-metrics` 记录参数量、每步 loss、最终 loss 和训练循环耗时。工作流设置 10 或 15 分钟的单作业超时，托管运行的排队和下载耗时以当次记录为准。[工作流定义](.github/workflows/ci.yml)

本地复现双进程检查：

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 scripts/verify_distributed.py
```

## 阅读 HPC 迁移路线图

[HPC 迁移白皮书](HPC_MIGRATION.md) 给出当前实现与十万亿参数训练的能力差距、逐阶段硬件配置及租赁预算，并区分总参数、每 token 激活参数和实际训练计算量。HPC 部分属于规划，仓库中运行的模型上限为 100,000,000 个参数。

## 中文软件工程指令训练

开放语料的来源、许可、分级练习，以及 10 步答案监督训练和留出评测命令见[软件工程指令课程](curriculum/README.md)。

### 运行 1 亿参数指令模型

从仓库根目录执行以下命令。模型从种子 42 随机初始化，在 8 条中文工程指令上进行 10 步全参数 AdamW 更新，每批 2 条，窗口为 512 字节。评测脚本从检查点读取架构并运行两条留出题。

```bash
torchrun --standalone --nproc-per-node=1 --module qicore_training.trainer.cli \
  --model 100m --instructions curriculum/train.jsonl --output-dir runs/engineering-100m
python curriculum/evaluate.py runs/engineering-100m/checkpoint.pt
```

配置为 7 层、宽度 1000、10 个查询头、5 个 KV 头、SwiGLU 中间宽度 3749。共享词嵌入有 256,000 个参数，每层有 14,249,000 个参数，末层 RMSNorm 有 1,000 个参数，合计 100,000,000。FP32 权重占 400 MB，保存 AdamW 状态后的检查点约 1.2 GB。训练指标与检查点保存在指定输出目录中。

### 每五小时继续训练和评测

在装好依赖的 Linux 环境中，从仓库根目录运行 `python scripts/engineering_cycle.py --repeat`。首次启动立即执行一轮。重启后沿用已保存的五小时计划，错过多个时段时补跑一轮。首次使用 `runs/engineering-100m/checkpoint.pt`，请先完成上一节。运行需要持续在线的 CPU 主机，磁盘需容纳起始权重、上轮权重和候选检查点（合计约 3.6 GB）。同一工作目录仅允许一个调度进程。

每轮恢复模型和 AdamW 状态，按已完成步数定位数据流，再训练 10 步。运行两条格式约束题后，将可续训权重轮换到 `runs/engineering-cycle/latest.pt`，按累计步数保留 JSON 格式的 loss、得分和生成字节。该权重表示最近完成评测的实验版本。评测脚本失败时保留上轮权重。单轮执行使用 `python scripts/engineering_cycle.py`。停止常驻进程后，可用同一命令加 `--repeat` 恢复；云实例暂停期间调度也会暂停。长期比较需要另外保留从未用于调参的盲测任务；现有两题用于追踪回归。

调度状态、故障恢复及常驻运行条件见[五小时续训任务](scripts/README.md)。

## 本地中文连续对话

使用 Qwen2.5-0.5B-Instruct 的 Q4_K_M 预训练指令权重，配合 llama.cpp 在 CPU 推理。终端会逐段显示模型回复，并在内存中保留最近八轮问答。输入 `/clear` 开始新会话，输入 `/quit` 退出。这个约 5 亿参数的模型用于本地聊天，原有 CI 的 1 亿参数训练上限继续适用。

在 Linux 上准备 Git、C/C++ 编译器和 CMake 3.25+。从仓库根目录运行以下命令，首次构建和下载后可以断网使用。

```bash
git clone --depth 1 --branch b7389 https://github.com/ggml-org/llama.cpp.git .venv/llama.cpp
cmake -S .venv/llama.cpp -B .venv/llama.cpp/build \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF
cmake --build .venv/llama.cpp/build --target llama-server -j 4

mkdir -p runs/chat
curl -fL --retry 2 \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -o runs/chat/model.gguf.part &&
  mv runs/chat/model.gguf.part runs/chat/model.gguf

.venv/llama.cpp/build/bin/llama-server -m runs/chat/model.gguf \
  --alias qicore-zh --host 127.0.0.1 --port 8765 -c 4096 -t 4 -ngl 0
```

服务显示 ready 后，从另一个终端运行 `python3 scripts/chat_zh.py`。例如先输入“我叫小林，正在学 Python”，再输入“我叫什么？请用一句话复述我在学什么”。也可传入 `--prompt '用一句话解释什么是单元测试'`，回答一次后退出。若云端下载返回 403，需要先在环境设置中应用 Hugging Face 下载域名的访问权限。[权重来源](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [推理引擎](https://github.com/ggml-org/llama.cpp/tree/b7389)
