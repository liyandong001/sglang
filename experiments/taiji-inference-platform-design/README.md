# Taiji Inference Platform Design

这组资料是企微推理平台方案文档，包含太极 GPU Task、WWKE CPU 服务、Router、Endpoint Store、Prometheus 和 Profile 的设计说明。

## 目录

| 路径 | 内容 |
| --- | --- |
| `design.md` | 方案正文。 |
| `assets/` | 文档引用的架构图、前端截图和监控截图。 |
| `reports/` | 导出的 docx 等可阅读产物。 |
| `scripts/generate_diagrams.py` | 生成架构图。 |
| `scripts/export_docx.py` | 从 Markdown 导出 docx。 |

脚本依赖: `export_docx.py` 需要 `python-docx`，`generate_diagrams.py` 需要 `Pillow`。
