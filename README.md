# Anonymous-Swift: 基于 ms-swift 的 Qwen2-Audio 语音关系抽取训练项目

本项目源于 [modelscope/ms-swift](https://github.com/modelscope/ms-swift) 框架，并在其基础上针对语音关系抽取任务进行了二次开发。项目主要面向 CSRTE 数据集，使用 Qwen2-Audio-7B 作为基础模型，支持监督微调（SFT）和基于 GRPO 的强化学习训练。

与原始 ms-swift 框架相比，本项目的重点不在于保留通用大模型训练框架的完整说明，而在于构建一套可用于语音关系三元组抽取实验的训练流程、奖励函数和 Qwen2-Audio 适配逻辑。

## 项目背景

原始 ms-swift 框架已经提供了丰富的大模型和多模态模型训练能力，但在 Qwen2-Audio 的实际训练过程中存在一个关键兼容性问题：

- 原始框架中 Qwen2-Audio 对高版本 `transformers` 的支持不完整；
- 为了稳定处理 Qwen2-Audio，旧方案通常需要使用 `transformers==4.48`；
- 但 `transformers 4.48` 无法兼容新版 `trl` 库；
- 新版 `trl` 是 GRPO/RLHF 训练流程的重要依赖，因此在原始依赖组合下只能较稳定地完成普通 SFT 微调，无法直接完成 GRPO 训练。

为了解决这个问题，本项目对 Qwen2-Audio 在框架中的处理逻辑进行了重构，使其能够在更高版本的 `transformers` 和新版 `trl` 环境下运行。同时，本项目重写了面向语音关系抽取任务的 GRPO 奖励函数，从而支持从 SFT checkpoint 继续进行 GRPO 优化。

当前实验环境中使用的主要版本包括：

- `ms-swift 4.2.0.dev0`
- `transformers 4.57.6`
- `trl 0.29.1`
- `torch 2.9.0`
- `vllm 0.12.0`

## 主要改造

### Qwen2-Audio 处理逻辑重构

本项目对 Qwen2-Audio 在 ms-swift 中的音频输入处理、模板编码和模型加载逻辑进行了适配，使 `<audio>` / `<|AUDIO|>` 占位符、音频特征提取、输入编码和训练 batch 构造能够在新版依赖环境下配合工作。

这部分改造的目标是打通 Qwen2-Audio 从 SFT 到 GRPO 的训练链路，而不只是停留在低版本 `transformers` 下的简单监督微调。

### 自定义 GRPO 奖励函数

本项目在 `grpo_plugins/speechre_reward_simple.py` 中重写了奖励函数，并注册为：

\```text
speechre_simple_reward
\```

该奖励函数面向语音关系抽取输出格式设计，综合考虑以下信号：

- 输出格式是否符合 `<think>...</think><answer>...</answer>` 结构；
- 关系三元组是否满足 `头实体##关系##尾实体` 格式；
- 多个三元组是否使用 `$$` 分隔；
- 三元组级别 F1；
- 实体级别 F1；
- 关系级别 F1；
- CoT 中 `pronunciation` 与 `pause` 字段和标注信息的相似度；
- 过长输出、重复异常片段、格式错误输出等异常情况的惩罚。

奖励函数的核心目标是让 GRPO 不只优化最终三元组是否正确，也约束模型保持稳定、可解析、可评估的输出格式。

## 训练流程

### 1. SFT 监督微调

SFT 训练脚本为根目录下的：

\```bash
bash CSRTE-base.sh
\```

该脚本使用 `swift.cli.sft` 对 Qwen2-Audio-7B 进行 LoRA 微调。核心配置如下：

\```text
基础模型: /home/Anonymous/model/Qwen2-Audio-7B
训练数据: /home/Anonymous/data/SRTE_data/CSRTE/train_sft.jsonl
验证数据: /home/Anonymous/data/SRTE_data/CSRTE/dev_sft.jsonl
输出目录: /home/Anonymous/Anonymous-Swift/output/CSRTE/Qwen2-Audio-7B
训练方式: LoRA SFT
评估指标: triple_f1
\```

主要训练参数包括：

\```text
num_train_epochs = 10
per_device_train_batch_size = 2
per_device_eval_batch_size = 4
learning_rate = 2e-4
lora_rank = 8
lora_alpha = 32
gradient_accumulation_steps = 16
max_length = 2048
max_new_tokens = 512
\```

SFT 阶段用于获得一个能够完成 CSRTE 语音关系抽取任务的初始 adapter，后续 GRPO 会在该 adapter 的基础上继续优化。

### 2. GRPO 强化学习训练

GRPO 训练脚本为根目录下的：

\```bash
bash CSRTE-base-grpo.sh
\```

该脚本使用 `swift rlhf --rlhf_type grpo` 启动 GRPO 训练，并加载自定义奖励插件。核心配置如下：

\```text
基础模型: /home/Anonymous/model/Qwen2-Audio-7B
初始 adapter: /home/Anonymous/Anonymous-Swift/output/CSRTE/Qwen2-Audio-7B/Anonymous-CSRTE-CoT-ALL/checkpoint-Anonymous
训练数据: /home/Anonymous/data/SRTE_data/CSRTE/no_relations/train_grpo.jsonl
验证数据: /home/Anonymous/data/SRTE_data/CSRTE/no_relations/dev_grpo.jsonl
奖励插件: /home/Anonymous/Anonymous-Swift/grpo_plugins/speechre_reward_simple.py
奖励函数: speechre_simple_reward
输出目录: /home/Anonymous/Anonymous-Swift/output/CSRTE/Qwen2-Audio-7B-grpo/CoT/
\```

主要训练参数包括：

\```text
num_train_epochs = 5
per_device_train_batch_size = 8
per_device_eval_batch_size = 8
num_generations = 4
num_generations_eval = 1
gradient_accumulation_steps = 8
learning_rate = 5e-6
temperature = 0.7
top_p = 0.9
max_length = 2048
max_new_tokens = 512
beta = 0.04
use_vllm = true
vllm_mode = colocate
vllm_gpu_memory_utilization = 0.5
vllm_max_model_len = 2304
\```

GRPO 脚本会为每次运行创建独立目录：

\```text
/home/Anonymous/Anonymous-Swift/output/CSRTE/Qwen2-Audio-7B-grpo/CoT/Anonymous_YYYYMMDD_HHMMSS
\```

同时，终端输出会保存到该目录下的：

\```text
terminal.log
\```

## 快速运行

进入项目目录并激活环境：

\```bash
cd /home/Anonymous/Anonymous-Swift
source /home/Anonymous/miniconda3/etc/profile.d/conda.sh
conda activate swift-grpo
\```

运行 SFT：

\```bash
bash CSRTE-base.sh
\```

运行 GRPO：

\```bash
bash CSRTE-base-grpo.sh
\```

如需更换 GRPO 的初始 SFT adapter，请修改 `CSRTE-base-grpo.sh` 中的：

\```bash
ADAPTER_PATH="/home/Anonymous/Anonymous-Swift/output/CSRTE/Qwen2-Audio-7B/Anonymous-CSRTE-CoT-ALL/checkpoint-Anonymous"
\```

## 数据格式

CSRTE 数据使用 JSONL 格式组织。每条样本通常包含：

- `messages`: 文本 prompt，其中包含 `<audio>` 标记和关系抽取指令；
- `audios`: 音频文件路径；
- `solution`: 标准答案，使用 `头实体##关系##尾实体` 表示一个三元组，多个三元组使用 `$$` 分隔。

示例输出格式：

\```text
头实体##关系##尾实体$$头实体##关系##尾实体
\```

在带 CoT 的 GRPO 数据中，模型输出还会被约束为包含思考字段和答案字段，例如：

\```text
<think>{"pronunciation": "...", "pause": "...", "entities_bg": "..."}</think>
<answer>头实体##关系##尾实体</answer>
\```

## 目录说明

\```text
Anonymous-Swift/
├── CSRTE-base.sh                  # CSRTE SFT 训练脚本
├── CSRTE-base-grpo.sh             # CSRTE GRPO 训练脚本
├── grpo_plugins/
│   └── speechre_reward_simple.py  # 自定义 GRPO 奖励函数
├── data/                          # 项目内数据样例与处理结果
├── scripts/                       # 推理、评测和分析脚本
├── output/                        # SFT/GRPO 训练输出
├── eval_results/                  # 推理与评测结果
└── swift/                         # 基于 ms-swift 修改后的框架代码
\```

## 与 ms-swift 的关系

本项目不是从零实现训练框架，而是在 `modelscope/ms-swift` 的基础上进行任务定制和兼容性改造。ms-swift 提供了 SFT、RLHF、LoRA、多模态模型加载、推理和评估等基础能力；本项目主要补充和修改了以下部分：

- 面向 CSRTE 语音关系抽取任务的训练脚本；
- 面向 Qwen2-Audio 的新版依赖兼容处理；
- 面向 GRPO 的自定义奖励函数；
- 面向语音关系三元组抽取的评测与实验流程。

感谢 ModelScope 社区和 ms-swift 项目提供的基础框架。
