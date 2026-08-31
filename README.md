# QueryForge V2：多轮 SQL Agent 的 SFT / GRPO 实验

QueryForge V2 在冻结的 Northwind SQLite 环境中研究：SFT 与 GRPO 能否让 Qwen3.5-4B 更可靠地完成多轮 SQL 工具调用。

这不是“直接生成 SQL”的评测。模型必须在同一个 Harness 中输出 JSON action、读取工具 observation、执行只读 SQL，最后提交可验证的结构化答案：

```text
Qwen baseline → verified SFT → SFT + GRPO
```

当前可复核结论：**verified SFT 将 IID 成功率从 0.375（15/40）提升到 0.900（36/40）**。GRPO 训练闭环已实现，但尚无可报告的性能增益；README 保留了这一负结果和已定位的训练问题。

## 项目做了什么

- 构建固定 Northwind SQLite 数据库与 220 道程序化验证任务。
- 实现状态化 Harness，约束 `describe_schema`、`execute_readonly_sql`、`final_answer` 三类 JSON action。
- 在 train split 中采集 DeepSeek Teacher 轨迹，并经同一 Harness replay 得到 140 条 verified 多轮 SFT 记录。
- 完成 Qwen3.5-4B 的 baseline、4-bit QLoRA SFT、GRPO rollout/reward/优势归一化/KL reference/LoRA 更新实现。
- 严格隔离 train、IID 与 compositional OOD：评测题及其 trace 不进入 SFT、GRPO 或超参数选择。

## Agent 协议

模型只能看到问题、协议和工具返回；`gold_sql`、`gold_answer` 只保存在环境中。

```text
问题 → 模型 JSON action → QueryForge Harness
                         ├─ action 与参数校验
                         ├─ schema / SQLite SELECT-WITH 执行
                         ├─ observation 写回上下文
                         └─ 隐藏答案验证 final_answer
                       → success / wrong_answer / step_limit + trace
```

典型有效轨迹：

```json
{"tool":"describe_schema","arguments":{"table":null}}
{"tool":"execute_readonly_sql","arguments":{"sql":"SELECT ..."}}
{"tool":"final_answer","arguments":{"answer":{"columns":[...],"rows":[...]}}}
```

## 数据与实验隔离

正式数据位于 `artifacts/task_sets/northwind_structured_v4_clear_language/`。

| Split | 数量 | 含义 | 是否允许训练 |
| --- | ---: | --- | --- |
| train | 140 | Teacher、SFT、GRPO 来源 | 是 |
| IID test | 40 | 同任务族、未见实体值 | 否，仅评测 |
| compositional OOD | 40 | 12 种训练未见查询结构 | 否，仅评测 |

train/IID 在每个参数池中按真实实体值 70/30 不重叠切分；OOD 含 anti-join、相关子查询、HAVING 与多表时间排名。`validation.json` 已重放验证 220/220 条 gold SQL 与答案一致。

SFT 文件 `artifacts/sft/northwind_v4_train_full_t02.jsonl` 不是直接拼接参考 SQL：Teacher 先在 Harness 中完成 episode，`scripts/build_sft_records.py` 再逐轮 replay 模型原始 action。只有再次通过协议、工具执行与隐藏答案验证的成功轨迹才被接纳。

## 代码结构

```text
queryforge_v2/
├── environment.py            # 冻结 Task JSONL 加载
├── contracts.py              # JSON action 与参数契约
├── harness.py                # 多轮状态机和 trace
├── tool_registry.py          # action → 工具调度
├── tools.py                  # schema、只读 SQLite、compact schema index
├── verifier.py               # 最终答案语义验证
├── qwen_policy.py            # 本地 Qwen3.5 policy / processor
├── sft_data.py               # verified SFT 与 assistant-only labels
├── reporting.py              # 统一指标汇总
├── scripts/
│   ├── prepare_northwind.py          # 冻结 DB / schema manifest
│   ├── generate_tasks.py             # 生成 V4 train / IID / OOD
│   ├── validate_dataset.py           # 重放 gold SQL
│   ├── run_teacher_rollouts.py       # Teacher rollout
│   ├── build_sft_records.py          # Harness replay → SFT
│   ├── inspect_sft_lengths.py        # token 长度审计
│   ├── train_qwen_sft.py             # QLoRA SFT
│   ├── select_grpo_frontier.py       # train 内 base 失败题池
│   ├── train_qwen_grpo.py            # Harness-in-the-loop GRPO
│   └── evaluate_qwen.py              # IID/OOD-only 评测
├── artifacts/
│   ├── task_sets/ traces/ sft/
│   ├── evaluation/                   # summary.json + traces.jsonl
│   └── training/                     # adapter、manifest、rollout trace
└── tests/
```

## 方法

### Baseline

基座 Qwen3.5-4B 在固定 prompt、Harness、数据库与 `temperature=0` 下运行；唯一变化是是否加载 adapter。

### SFT

- 数据：140 条 verified train trace，按 `task_id` 切分 train/validation。
- 训练：4-bit QLoRA，rank 16，attention 与 MLP projection 为 target modules。
- loss：只计算 assistant JSON action token；system、问题与 `TOOL_OBSERVATION` 均为 `-100`。

### GRPO

GRPO 从 SFT adapter 开始。同一 train task 采样 rollout group，Harness 根据终局正确性、有效 SQL、无效 action 与步数返回可审计 reward；仅组内 reward 有方差时更新。

当前实现额外包含：

- 仅从 **train 中 base 贪婪失败**的任务建候选池（最近扫描：76/140）。
- schema-first 塑形奖励只归属第一轮 action。
- KL reference 是冻结 SFT adapter，而不是裸 base Qwen。
- rollout 强制 `model.eval()`，反传时才 `model.train()`。

## 实验结果

所有数字来自保存的 `summary.json` / `training_results.json`。

### IID 主结果（40 题，temperature=0）

| 模型 / schema | 成功率 | 协议正确率 | 有效 SQL 率 | 无效 action 率 | 平均步数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen baseline / full | 0.375 | 0.375 | 0.900 | 0.5528 | 6.15 |
| Qwen + SFT / full | **0.900** | **1.000** | **1.000** | **0.0000** | **3.00** |
| Qwen + SFT / compact-index | **0.900** | 0.900 | 1.000 | 0.0000 | 4.60 |

对应产物：

- `artifacts/evaluation/qwen4b_baseline_iid/summary.json`
- `artifacts/evaluation/qwen4b_sft_iid/summary.json`
- `artifacts/evaluation/qwen4b_compact_index_sft_iid/summary.json`

SFT 的提升来自更稳定的 JSON/protocol 遵从与更短的有效工具路径，而非跳过工具的直接 SQL 评测。

### OOD baseline（40 题，temperature=0）

| 模型 | 成功率 | 协议正确率 | 有效 SQL 率 | 平均步数 |
| --- | ---: | ---: | ---: | ---: |
| Qwen baseline / full | 0.225 | 0.625 | 0.825 | 6.08 |

尚未完成可发布的 SFT/GRPO OOD 对照，因此不对结构泛化作结论。

## 消融与负结果

| 实验 | 观察 | 结论 |
| --- | --- | --- |
| full vs compact-index SFT | IID 都是 36/40 成功；compact-index 平均步数 4.60，full 为 3.00 | compact index 是上下文/显存诊断模式，不替代正式 full-schema 主对照 |
| compact-index GRPO audit（10 step，group 4） | 仅第 1 组有方差并更新：std 0.0472、grad norm 0.0719；之后 9 组都是 reward -0.5、std 0 | 该 run 不可作为有效 GRPO 性能实验 |
| audit adapter IID | 成功率 0.900，与 compact SFT 相同 | 没有证据表明 audit GRPO 带来增益 |
| 训练态 rollout | 首个 update 后，`train()` 状态的 generation 出现 invalid JSON；独立评测重新加载 adapter 并 `eval()` 后仍正常 | 已定位 rollout 模式错误；须先完成 eval-mode smoke 再扩展训练 |

因此目前可信结论是：**SFT 在 IID 上有效；GRPO 仍在训练稳定性验证阶段。**

## 复现

```bash
# 数据与 Harness
python -m unittest discover -s tests -v
python scripts/validate_dataset.py \
  --tasks-dir artifacts/task_sets/northwind_structured_v4_clear_language

# IID baseline（评测题不进入训练）
python scripts/evaluate_qwen.py --model-path /path/to/Qwen3.5-4B \
  --task-file artifacts/task_sets/northwind_structured_v4_clear_language/northwind_iid_test.jsonl \
  --output-dir artifacts/evaluation/qwen4b_baseline_iid

# verified SFT
python scripts/inspect_sft_lengths.py --model-path /path/to/Qwen3.5-4B
python scripts/train_qwen_sft.py --model-path /path/to/Qwen3.5-4B \
  --output-dir artifacts/training/qwen4b_sft --max-length 4096

# train-only base 失败题池
python scripts/select_grpo_frontier.py --model-path /path/to/Qwen3.5-4B \
  --sft-adapter artifacts/training/qwen4b_compact_index_sft_seed20260830/checkpoint-final \
  --base-only --max-candidates 140 --schema-mode compact-index \
  --output artifacts/training/qwen4b_compact_index_base_failures.json

# 先进行 2 组 smoke；确认第 2 组仍有 JSON action 后再扩大预算
python scripts/train_qwen_grpo.py --model-path /path/to/Qwen3.5-4B \
  --sft-adapter artifacts/training/qwen4b_compact_index_sft_seed20260830/checkpoint-final \
  --frontier-file artifacts/training/qwen4b_compact_index_base_failures.json \
  --output-dir artifacts/training/qwen4b_compact_index_grpo_smoke \
  --steps 2 --group-size 8 --temperature 1.0 --learning-rate 1e-6 \
  --kl-beta 0.02 --train-targets attention --schema-mode compact-index
```

训练入口只接受 `northwind_train.jsonl`；评测入口只接受冻结 IID/OOD 文件。实现细节见 [Harness 架构说明](docs/harness_architecture.md) 与 [迁移清单](清单.md)。

## 研究边界

- 结论只适用于当前 Northwind、Harness、任务集、Qwen checkpoint 与解码设置。
- 不把 IID SFT 提升外推为 OOD 泛化，也不把“GRPO 更新过参数”外推为能力提升。
- 所有 run 使用独立目录保存，不覆盖历史结果。
