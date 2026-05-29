# Experiments

这个目录用于保存工作中的实验记录、压测数据、报告、启动脚本和临时但值得沉淀的工具。

## 当前目录

| 目录 | 内容 |
| --- | --- |
| `pd-qwen35b-h20-16k2k/` | Qwen3.5-35B-A3B 在 H20 上做 PD 分离、16k 输入 / 2k 输出压测与调优记录。 |
| `kv-cache-minimax-m25-agent/` | MiniMax-M2.5 Agent serving 的 KV cache / FP8 / HiCache / MoE kernel 优化压测记录。 |
| `taiji-inference-platform-design/` | 太极推理平台方案文档、图和导出脚本。 |
| `_shared/` | 跨实验复用的小工具、启动模板、profiling 脚本和 stress 脚本。 |

## 维护规范

一个实验主题一个目录。不要把某次实验的数据、报告和脚本拆到多个顶层目录里。

推荐结构:

```text
experiments/<topic>/
  README.md          # 这组实验的目的、环境、结论、重要文件入口
  data/              # 原始数据、压测 CSV、jsonl、kernel configs
  reports/           # 人看的结论报告，HTML/Markdown/截图均可
  scripts/           # 可复现脚本、报告生成脚本、启动命令
  assets/            # 图片、图表、截图，只在需要时创建
  notes/             # 零散排障记录，只在需要时创建
```

命名建议:

- 顶层实验目录使用小写 kebab-case: `pd-qwen35b-h20-16k2k`。
- 实验目录名包含主题、模型或业务对象、硬件/关键条件，不塞太多参数。
- `data/` 里的压测文件可以适当改短；kernel config 这类文件名本身承载配置含义时，保留 `E=...`、`N=...`、`device_name=...` 等信息，但不要把 shell 引号写进真实文件名。
- `reports/` 只放面向阅读的结果，`scripts/` 只放可执行或可复现的东西。
- 确认无价值的缓存、`__pycache__`、空结果文件和重复旧脚本可以直接删除。

新增实验最少要做两件事:

1. 新建 `experiments/<topic>/README.md`，写清实验目的、环境、当前结论。
2. 把数据放 `data/`，报告放 `reports/`，复现命令放 `scripts/`。
