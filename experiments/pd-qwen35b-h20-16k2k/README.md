# Qwen3.5-35B-A3B PD on H20

这组实验记录 Qwen3.5-35B-A3B 在 H20 上做 PD 分离时的 16k 输入 / 2k 输出压测、P/D 单独基线、1P1D/1P2D 联合压测和 staging buffer 调优。

## 目录

| 路径 | 内容 |
| --- | --- |
| `data/press-16k-2k/` | 各实验点的压测 CSV，文件名保留关键变量。 |
| `data/kernel-configs/` | PD 相关 kernel JSON 配置，真实文件名不带 shell 引号。 |
| `scripts/pd_h20_tune_tp4_in16k_out2k.sh` | 实验记录和各实验点启动命令。 |
| `scripts/bench_sweep.sh` | 阶梯并发压测脚本。 |
| `scripts/bench_report.py` | JSONL 压测结果报告生成脚本。 |
| `reports/` | 后续生成的 Markdown/CSV/HTML 报告放这里。 |

旧的 `pd_disaggregation/` 目录已经合并到这里；空结果和重复启动脚本已删除。
