# QueryForge V2

> 在统一 Harness 下研究：SFT 与 GRPO 能否提升小模型完成多轮 SQL 工具调用的可靠性，以及这种提升能否迁移到训练未见的组合查询。

QueryForge V2 是一个面向单张 RTX 4090 的 Agentic RL 实验项目。它不宣称“强化学习让所有 Agent 都更强”，而是在冻结的 Northwind SQLite 环境中，严格比较同一个 Qwen 模型的三种状态：

```text
Qwen baseline -> Qwen + verified SFT -> Qwen + verified SFT + GRPO
```

每个模型都必须完成同一条 ReAct 式工具轨迹：先读 schema、再执行只读 SQL、最后提交结构化答案。Harness 负责约束状态与执行工具；模型只负责按协议决策下一步动作。

## 当前进度

Windows 阶段已经完成：冻结环境、任务集构建与验证、Harness、DeepSeek Teacher 轨迹采集、以及 SFT 数据重放筛选。下一阶段将在 Ubuntu + RTX 4090 上实现 Qwen baseline、QLoRA SFT、GRPO 与统一评测。

| 项目 | 当前状态 |
| --- | --- |
| 正式任务集 | `northwind_structured_v4_clear_language` |
| Train / IID / Compositional OOD | `140 / 40 / 40` |
| 任务族 | 22 个训练任务族；12 个训练未见的 OOD 查询结构 |
| 数据验证 | `220 / 220` 条 gold SQL 可执行且答案一致 |
| DeepSeek Teacher（train） | `140 / 140` 成功，协议正确率 `100%` |
| 正式 SFT 记录 | `140 / 140` 经 Harness replay 后接受 |
| 已完成训练 | 尚未开始 Qwen SFT / GRPO，避免把未做的结果写成结论 |

正式 SFT 数据位于：`artifacts/sft/northwind_v4_train_full_t02.jsonl`。

## 为什么需要 Harness

如果只让模型直接输出 SQL，训练和评测无法区分“模型会写查询”与“模型会在 Agent 约束下调用工具”。QueryForge 将这件事拆开：

```text
任务 question
    |
    v
QueryForge Harness
  - system prompt 与 JSON action contract
  - 强制首步 describe_schema
  - Tool Registry 调度
  - 只读 SQLite 执行与 50 行结果上限
  - 最多 8 个 Agent step
  - 隐藏答案的语义验证与 reward
    |
    v
模型 action: describe_schema / execute_sql / final_answer
```

这样 DeepSeek Teacher、未训练 Qwen、SFT Qwen、GRPO Qwen 面对完全相同的 prompt、工具定义、数据库、任务切分和答案判定。唯一变化是 policy 或模型权重。

`gold_sql` 与 `gold_answer` 只由环境保存，用于执行验证；Harness 从不把它们发送给模型。

## 数据流

```text
Northwind DB + task JSONL (hidden gold)
                 |
                 v
      DeepSeek Teacher + QueryForge Harness
                 |
                 v
        complete Teacher trace JSONL
                 |
                 v
 same Harness replay and correctness filtering
                 |
                 v
       verified multi-turn SFT JSONL
                 |
                 v
     Qwen QLoRA SFT -> Qwen GRPO rollout / update
                 |
                 v
       IID and compositional OOD evaluation
```

Teacher 必须在 Harness 内运行。它只能看到任务问题、协议和工具观察结果，不能看到标准 SQL 或答案；因此教师轨迹与后续 Qwen 轨迹处在同一行为空间，才可以公平地用于 SFT 与比较。

## 三类数据文件

### 1. 环境任务：task JSONL

正式目录：`artifacts/task_sets/northwind_structured_v4_clear_language/`

| 文件 | 用途 |
| --- | --- |
| `northwind_train.jsonl` | Teacher rollout、GRPO rollout、SFT 训练来源 |
| `northwind_iid_test.jsonl` | 同任务结构、未见实体值，只做 IID 评测 |
| `northwind_compositional_ood.jsonl` | 训练未见查询结构，只做组合 OOD 评测 |
| `manifest.json` | 切分策略、任务族、数据库 hash |
| `validation.json` | 220 条题目的重新执行验证结果 |

每行是一个环境题。`question` 发给模型，`gold_sql`、`gold_answer` 保持隐藏：

```json
{
  "task_id": "northwind_structured_v4_clear_language_train_00001",
  "question": "员工 Fuller 处理的订单平均运费是多少？",
  "gold_sql": "SELECT ROUND(AVG(o.Freight), 2) AS average_freight ...",
  "gold_answer": {"columns": ["average_freight"], "rows": [[248.3]]},
  "task_family": "average_freight_by_employee",
  "difficulty": "medium",
  "skills": ["join", "filter", "avg"],
  "split": "train"
}
```

V4 的 IID 切分在每个参数池内采用真实实体值的 70/30 不重叠切分；组合 OOD 则保留 12 个完全不出现在 train 的 SQL 结构，包括 anti-join、相关子查询、HAVING 与多表时间排名。

### 2. 教师轨迹：trace JSONL

文件：`artifacts/traces/deepseek_teacher.jsonl`

一行是一道题在 Harness 下完整执行的 episode，包括每轮模型原始输出、解析后的 action、工具观察、最终状态与 reward。它可以成功，也可以失败；它不是直接生成的一条 SQL。

当前 DeepSeek `deepseek-chat` 在 train split、temperature `0.2` 下完成了 140 条轨迹：140 条成功、协议正确率 100%、SQL 有效率 100%、平均工具步数 3.01。详见 `artifacts/reports/teacher_train_summary.json`。

### 3. SFT 样本：SFT JSONL

文件：`artifacts/sft/northwind_v4_train_full_t02.jsonl`

该文件只来自 train split 的成功教师轨迹。`scripts/build_sft_records.py` 不会信任 trace 中的成功标记，而是将每轮 `raw_model_output` 重新喂给相同的 Harness 执行；只有再次通过协议、工具执行和隐藏答案验证的整条多轮 messages 才被接纳。

```text
system: Harness 规则与工具 JSON schema
user:   任务问题
assistant: {"tool":"describe_schema", ...}
user:   TOOL_OBSERVATION: ...
assistant: {"tool":"execute_sql", ...}
user:   TOOL_OBSERVATION: ...
assistant: {"tool":"final_answer", ...}
```

IID 与 OOD trace 会被明确拒绝，不能进入 SFT，防止评测泄漏。

## 项目结构

```text
queryforge_v2/
├── contracts.py              # JSON action 格式、解析与参数检查
├── harness.py                # ReAct 状态机与 episode 执行入口
├── tool_registry.py          # 声明工具名到运行时 handler 的注册表
├── tools.py                  # 只读 SQLite：schema 查询与 SQL 执行
├── verifier.py               # 最终答案语义验证（忽略别名、规范化数值）
├── environment.py            # Task 定义与 task JSONL 加载
├── reporting.py              # trace 指标汇总
├── deepseek_policy.py        # OpenAI-compatible DeepSeek policy
├── qwen_policy.py            # 本地 Qwen/Qwen3.5 policy，同一 Harness 接口
├── sft_data.py               # verified-SFT 审计与 assistant-only labels
├── scripts/
│   ├── prepare_northwind.py           # 冻结 DB、导出 schema、生成 manifest
│   ├── generate_tasks.py              # 由审阅后的任务族实例化 V4 task JSONL
│   ├── validate_dataset.py            # 重放 gold SQL 并验证环境
│   ├── run_teacher_rollouts.py        # DeepSeek 在 Harness 内运行教师轨迹
│   ├── build_sft_records.py           # replay trace 并生成 verified SFT
│   └── run_deepseek_iid_validation.py # 独立 IID Teacher 评测
│   ├── inspect_sft_lengths.py          # Qwen chat-template 长度审计
│   ├── train_qwen_sft.py               # verified SFT QLoRA
│   ├── train_qwen_grpo.py              # train-only Harness-in-the-loop GRPO
│   └── evaluate_qwen.py                # IID/OOD-only Qwen evaluation
├── artifacts/
│   ├── database/northwind.sqlite
│   ├── schema/northwind_schema.json
│   ├── manifests/northwind_manifest.json
│   ├── task_sets/northwind_structured_v4_clear_language/
│   ├── traces/deepseek_teacher.jsonl
│   ├── reports/teacher_train_summary.json
│   └── sft/northwind_v4_train_full_t02.jsonl
├── docs/harness_architecture.md
├── tests/test_harness.py
└── 清单.md                     # Ubuntu 迁移、SFT、GRPO 的完整执行清单
```

历史 v1/v2/v3 任务集、旧 SFT 文件和旧评测目录仅保留为开发记录，不纳入正式训练与对比表。

## 在 Windows 上验证已有资产

在项目根目录运行：

```powershell
python -m unittest discover -s tests -v

python scripts/validate_dataset.py `
  --tasks-dir artifacts\task_sets\northwind_structured_v4_clear_language
```

预期是 Harness 单元测试通过，并看到：

```text
Validation passed: 220 tasks
```

如需重新生成正式任务集，可运行：

```powershell
python scripts/generate_tasks.py
```

如需调用 DeepSeek 重新跑 train 教师轨迹：

```powershell
$env:DEEPSEEK_API_KEY = "your-key"
python scripts/run_teacher_rollouts.py --split train --temperature 0.2
python scripts/build_sft_records.py --traces artifacts/traces/deepseek_teacher.jsonl
```

不要覆盖已有实验报告。独立 IID 评测可运行：

```powershell
python scripts/run_deepseek_iid_validation.py
```

它固定使用 V4 IID 文件，并将 trace 与报告写入独立的 evaluation 目录。评测轨迹不能进入 SFT。

## Ubuntu + RTX 4090：下一阶段

训练数据、Harness 与 Qwen 训练/评测入口已准备好。到 Ubuntu 后按以下顺序推进：

1. 复制完整项目，先重跑单元测试与 220 条环境验证。
2. 为 Qwen 实现同一 Harness 的 policy，记录 baseline 在 IID 与 OOD 上的结果。
3. 用 `northwind_v4_train_full_t02.jsonl` 做 QLoRA SFT：仅对 assistant action token 计算 loss，system、任务问题与 `TOOL_OBSERVATION` 都 mask 为 `-100`。
4. 在同一 Harness 下运行 SFT checkpoint 的 IID/OOD 评测。
5. 用 `northwind_train.jsonl` 做 GRPO：同一任务采样多个 rollout，Harness 执行工具并给出可验证 reward，再在 rollout group 内计算相对优势。
6. 汇总 baseline、SFT、GRPO 的成功率、协议正确率、有效 SQL 率、平均步数、IID 与 OOD 表现。

GRPO 的核心不是把教师 trace 再训练一遍：它使用 train task 让当前 Qwen 自己生成多条 action 轨迹，并依据隐藏答案、协议和工具执行结果给予 reward。若一个 rollout group 全部成功或全部失败，没有相对差异，就不会产生有用的 GRPO 学习信号，需要记录并分析。

先执行长度审计；当前本地 Qwen3.5-4B tokenizer 的 V4 样本最大长度为 3388，因此可以从不截断的 `--max-length 4096` 开始：

```bash
python scripts/inspect_sft_lengths.py --model-path /path/to/Qwen3.5-4B

python scripts/evaluate_qwen.py --model-path /path/to/Qwen3.5-4B \
  --task-file artifacts/task_sets/northwind_structured_v4_clear_language/northwind_iid_test.jsonl \
  --output-dir artifacts/evaluation/qwen4b_baseline_iid
python scripts/evaluate_qwen.py --model-path /path/to/Qwen3.5-4B \
  --task-file artifacts/task_sets/northwind_structured_v4_clear_language/northwind_compositional_ood.jsonl \
  --output-dir artifacts/evaluation/qwen4b_baseline_ood

python scripts/train_qwen_sft.py --model-path /path/to/Qwen3.5-4B \
  --output-dir artifacts/training/qwen4b_sft --max-length 4096

# 首先用 1 step 验证 rollout、反传和 checkpoint，再跑正式预算。
python scripts/train_qwen_grpo.py --model-path /path/to/Qwen3.5-4B \
  --sft-adapter artifacts/training/qwen4b_sft/checkpoint-final \
  --output-dir artifacts/training/qwen4b_sft_grpo --steps 1 --group-size 4
```

SFT 会记录 task 切分、冻结数据 hash、LoRA 参数和 token 长度；GRPO 会拒绝非 V4 train 文件，并写出每条 Harness trace。无 reward 方差的 group 会记录为 `update_applied: false`，不会伪造学习更新；评测入口只接受两个冻结的 held-out 文件。

完整的文件迁移白名单、SFT masking 规则、建议 reward、日志与结果表格式见 [清单.md](清单.md)。

## 研究边界与预期结论

- 结果只对固定的 Northwind、当前 Harness、当前任务集和所选 Qwen checkpoint 有效。
- SFT / GRPO 可能显著提升工具协议遵从与 IID 成功率，但组合 OOD 不一定同步提升。
- 若 OOD 与 baseline 持平，这不是应该被掩盖的失败，而是一个可分析的结论：当前 reward、任务覆盖或模型容量尚未带来结构泛化。
- 所有正式对比只使用 V4 数据；IID 与 OOD 不进入 SFT、GRPO、prompt 调优或超参数选择。

## 进一步阅读

- [Harness 架构说明](docs/harness_architecture.md)
- [Ubuntu SFT / GRPO 迁移清单](清单.md)
