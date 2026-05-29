# MiniMax-M2.5 Agent KV Cache Benchmark

这组实验记录 MiniMax-M2.5 Agent serving 的 vLLM/SGLang 基线、FP8 KV、HiCache/CPU KV、MoE kernel 优化收益。

## 目录

| 路径 | 内容 |
| --- | --- |
| `data/` | 各方案压测 CSV。 |
| `data/kernel-configs/` | MoE kernel JSON 配置，真实文件名不带 shell 引号。 |
| `reports/index.html` | 离线 HTML 报告。 |
| `scripts/build_report.py` | 从 `data/` 重新生成 HTML 报告。 |

重新生成报告:

```bash
python3 experiments/kv-cache-minimax-m25-agent/scripts/build_report.py
```
