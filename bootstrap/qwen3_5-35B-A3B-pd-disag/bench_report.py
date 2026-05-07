#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 sglang.bench_serving 的 `--output-file` JSONL 产物，生成"压力阶梯对比表"。

两种使用姿势：

(A) 一次 sweep 多个档位（推荐）——
    用 bench_sweep.sh 对同一个 --output-file 跑 N 档 max-concurrency，
    bench_serving 自己是 append 追加写，于是一个文件里会有 N 行结果。
    本脚本读到多行后，自动渲染成 "一行一档位、列是指标" 的宽表。

(B) 单档位报告 ——
    只传一份单行 jsonl，脚本会退化成 "一项一行" 的单档详情表。

用法：
    python3 python/sglang/bench_report.py sweep.jsonl                 # 打印到终端
    python3 python/sglang/bench_report.py sweep.jsonl --md r.md       # 落盘 Markdown
    python3 python/sglang/bench_report.py sweep.jsonl --csv r.csv     # 落盘 CSV（Excel 友好）
    python3 python/sglang/bench_report.py sweep.jsonl --md r.md --csv r.csv --html r.html
    python3 python/sglang/bench_report.py run_a.jsonl run_b.jsonl     # 多文件合并
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple


# =============================================================================
# 1. 加载 JSONL
# =============================================================================
def load_records(paths: List[str]) -> List[Dict[str, Any]]:
    """读多个 JSONL 文件，每一行 → 一条结果记录。"""
    records: List[Dict[str, Any]] = []
    for path in paths:
        if not os.path.exists(path):
            print(f"[WARN] file not found, skip: {path}", file=sys.stderr)
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[WARN] {path}:{line_no} bad json, skip: {e}", file=sys.stderr)
                    continue
                rec["__source_file__"] = os.path.basename(path)
                rec["__source_line__"] = line_no
                records.append(rec)
    return records


# =============================================================================
# 2. 派生字段
# =============================================================================
def _safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    try:
        if a is None or b is None or b == 0:
            return None
        return a / b
    except Exception:
        return None


def _derive_max_itl_ms(rec: Dict[str, Any]) -> Optional[float]:
    """老版本没落 max_itl_ms 字段时，从 output-details 的 itls 里现算。"""
    if rec.get("max_itl_ms") is not None:
        return rec["max_itl_ms"]
    itls = rec.get("itls")
    if not itls:
        return None
    try:
        flat: List[float] = []
        # itls 在 --output-details 下是 list[list[float]]
        if itls and isinstance(itls[0], list):
            for row in itls:
                if row:
                    flat.extend(row)
        else:
            flat = list(itls)
        if not flat:
            return None
        return max(flat) * 1000.0  # 秒 → ms
    except Exception:
        return None


def _derive_errors(rec: Dict[str, Any]) -> int:
    """错误请求数。output-details 下 errors 是每个请求一项的字符串列表，空串代表成功。"""
    errors = rec.get("errors")
    if errors is None:
        return 0
    return sum(1 for e in errors if e)


def _derive_per_concurrency_tp(rec: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """
    平均并发下每并发的 token/s —— 图里那组 "每并发发起/输出/总 t/s"。
    用平均 concurrency 做除数比用 max_concurrency 更贴近"实际单并发的效率"。
    """
    concur = rec.get("concurrency") or 0
    if not concur:
        concur = rec.get("max_concurrency")
    return {
        "per_conc_input_tps":  _safe_div(rec.get("input_throughput"),  concur),
        "per_conc_output_tps": _safe_div(rec.get("output_throughput"), concur),
        "per_conc_total_tps":  _safe_div(rec.get("total_throughput"),  concur),
    }


def _derive_qpm(rec: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """req/min（req/s × 60），以及按 "响应侧" 计的完成 QPM。"""
    rps = rec.get("request_throughput")
    return {
        "qpm_resp":  (rps * 60.0) if rps is not None else None,
        "qps_resp":  rps,
    }


def _derive_label(rec: Dict[str, Any]) -> str:
    """
    档位标签：优先用 max_concurrency（图里叫"线程数"），其次用 tag/文件名。
    这是阶梯表最左列的行 ID。
    """
    if rec.get("tag"):
        return str(rec["tag"])
    mc = rec.get("max_concurrency")
    if mc:
        return str(mc)
    return f"{rec.get('__source_file__','?')}#L{rec.get('__source_line__', '?')}"


def expand_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """往 rec 上补齐派生字段，方便后面统一取数。"""
    rec = dict(rec)  # 浅拷贝
    rec["__label__"] = _derive_label(rec)
    rec["max_itl_ms_effective"] = _derive_max_itl_ms(rec)
    rec["error_count"] = _derive_errors(rec)
    rec.update(_derive_per_concurrency_tp(rec))
    rec.update(_derive_qpm(rec))
    return rec


# =============================================================================
# 3. 列定义（完全对标你参考图里的那些列）
#    每列 = (key, 显示名, 分组, 格式化器)
# =============================================================================
def _fmt_int(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{int(round(float(v))):,}"
    except Exception:
        return str(v)


def _fmt_f2(v: Any) -> str:
    if v is None:
        return "-"
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return f"{x:,.2f}"
    except Exception:
        return str(v)


def _fmt_raw(v: Any) -> str:
    if v is None:
        return "-"
    return str(v)


# (key, 列名, 分组, 格式化器)
# 分组用来在 Markdown 里拉开视觉层次，CSV 里只用作元数据。
COLUMNS: List[Tuple[str, str, str, Callable[[Any], str]]] = [
    # ——— 压力档位 ———
    ("__label__",                     "并发档位",         "压力",   _fmt_raw),
    ("completed",                     "总请求数",         "压力",   _fmt_int),
    ("error_count",                   "错误数",           "压力",   _fmt_int),
    ("duration",                      "总耗时(s)",        "压力",   _fmt_f2),

    # ——— QPS / QPM ———
    ("qps_resp",                      "响应QPS",          "吞吐",   _fmt_f2),
    ("qpm_resp",                      "响应QPM",          "吞吐",   _fmt_f2),

    # ——— 端到端延迟 ———
    ("mean_e2e_latency_ms",           "平均耗时(ms)",     "延迟",   _fmt_f2),
    ("median_e2e_latency_ms",         "中位耗时(ms)",     "延迟",   _fmt_f2),
    ("p90_e2e_latency_ms",            "P90耗时(ms)",      "延迟",   _fmt_f2),
    ("p99_e2e_latency_ms",            "P99耗时(ms)",      "延迟",   _fmt_f2),

    # ——— TTFT（首字）———
    ("mean_ttft_ms",                  "平均首字(ms)",     "首字",   _fmt_f2),
    ("median_ttft_ms",                "中位首字(ms)",     "首字",   _fmt_f2),
    ("p99_ttft_ms",                   "P99首字(ms)",      "首字",   _fmt_f2),

    # ——— TPOT / ITL（token 间隔）———
    ("mean_tpot_ms",                  "平均TPOT(ms)",     "TPOT/ITL", _fmt_f2),
    ("p99_tpot_ms",                   "P99TPOT(ms)",      "TPOT/ITL", _fmt_f2),
    ("median_itl_ms",                 "中位ITL(ms)",      "TPOT/ITL", _fmt_f2),
    ("p99_itl_ms",                    "P99ITL(ms)",       "TPOT/ITL", _fmt_f2),
    ("max_itl_ms_effective",          "最大ITL(ms)",      "TPOT/ITL", _fmt_f2),

    # ——— Token 总量 ———
    ("total_input_tokens",            "总输入token",      "Token量", _fmt_int),
    ("total_output_tokens",           "总输出token",      "Token量", _fmt_int),
    # total_input + total_output（宽表里更直观）：
    # bench_serving 里的 total_throughput 是用二者相加后 / duration，所以
    # 用它 × duration 还原出总 token 是准确的；这里干脆直接相加即可。

    # ——— 吞吐（t/s）———
    ("input_throughput",              "每秒输入t/s",      "吞吐t/s", _fmt_f2),
    ("output_throughput",             "每秒输出t/s",      "吞吐t/s", _fmt_f2),
    ("total_throughput",              "每秒总t/s",        "吞吐t/s", _fmt_f2),
    ("max_output_tokens_per_s",       "峰值输出t/s",      "吞吐t/s", _fmt_f2),

    # ——— 每并发吞吐（t/s per 并发）———
    ("per_conc_input_tps",            "每并发输入t/s",    "每并发",  _fmt_f2),
    ("per_conc_output_tps",           "每并发输出t/s",    "每并发",  _fmt_f2),
    ("per_conc_total_tps",            "每并发总t/s",      "每并发",  _fmt_f2),

    # ——— 并发观测 ———
    ("concurrency",                   "实际平均并发",     "并发",   _fmt_f2),
    ("max_concurrent_requests",       "峰值并发",         "并发",   _fmt_int),
]


# =============================================================================
# 4. 渲染 Markdown
# =============================================================================
def _common_header_md(records: List[Dict[str, Any]]) -> List[str]:
    """报告开头的"本次压测基本配置"小表，从第一条记录抽公共字段。"""
    r = records[0]
    server = r.get("server_info") or {}
    rows = [
        ("Backend",              r.get("backend")),
        ("Dataset",              r.get("dataset_name")),
        ("Request rate",         r.get("request_rate")),
        ("Input len (random)",   r.get("random_input_len")),
        ("Output len (random)",  r.get("random_output_len")),
        ("Range ratio",          r.get("random_range_ratio")),
        ("Model",                server.get("served_model_name") or server.get("model_path")),
        ("TP size",              server.get("tp_size")),
        ("DP size",              server.get("dp_size")),
        ("Attention backend",    server.get("attention_backend")),
        ("Disaggregation",       server.get("disaggregation_mode")),
        ("Chunked prefill size", server.get("chunked_prefill_size")),
        ("Max prefill tokens",   server.get("max_prefill_tokens")),
        ("Max running requests", server.get("max_running_requests")),
        ("SGLang version",       server.get("version")),
    ]
    lines = ["## 本次压测配置", "", "| 项 | 值 |", "|---|---|"]
    for k, v in rows:
        lines.append(f"| {k} | {v if v is not None else '-'} |")
    lines.append("")
    return lines


def render_markdown(records: List[Dict[str, Any]]) -> str:
    if not records:
        return "_No records_"
    expanded = [expand_record(r) for r in records]
    multi = len(expanded) > 1

    out: List[str] = []
    title = "# 压测报告（压力阶梯对比）" if multi else "# 压测报告（单档位）"
    out.append(title)
    out.append("")
    out.append(f"_Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_")
    out.append("")
    out.extend(_common_header_md(expanded))

    # -------- 阶梯宽表（多档 → 并发档位为行；单档 → 单行）--------
    out.append("## 性能阶梯")
    out.append("")
    # 表头
    headers = [col_name for _k, col_name, _g, _f in COLUMNS]
    # 在分组切换处用一个空的 "分组标题行" 拉开层次：Markdown 不支持合并单元格，
    # 但可以在 header 的第一行加一行括号分组，作为视觉提示。
    group_row_cells: List[str] = []
    prev_group = None
    for _k, _col_name, group, _f in COLUMNS:
        if group != prev_group:
            group_row_cells.append(f"〔{group}〕")
            prev_group = group
        else:
            group_row_cells.append("")
    # 如果表太宽（列多），group row 反而会看起来乱，这里简单保留，有需要可以注释掉
    out.append("| " + " | ".join(group_row_cells) + " |")
    out.append("| " + " | ".join(headers) + " |")
    out.append("|" + "|".join(["---"] * len(headers)) + "|")

    # 数据行：按并发档位升序稳定排序（数值能转 int 就转，不能就按字符串）
    def _sort_key(r: Dict[str, Any]):
        try:
            return (0, int(r["__label__"]))
        except Exception:
            return (1, str(r["__label__"]))

    for r in sorted(expanded, key=_sort_key):
        cells = [fmt(r.get(k)) for k, _col_name, _g, fmt in COLUMNS]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")

    # -------- 指标名词说明 --------
    out.append("## 指标说明")
    out.append("")
    out.append("- **并发档位**: 本次压测设定的 `--max-concurrency`（客户端侧最大同时在飞请求数）。")
    out.append("- **响应 QPS/QPM**: 平均每秒/每分钟完成的请求数 (= 成功请求数 / 总耗时)。")
    out.append("- **平均/中位/P90/P99 耗时**: 端到端延迟（从请求发出到完整响应）。P99 反映长尾体验。")
    out.append("- **首字 (TTFT)**: Time To First Token —— 用户按回车到看到第一个字的延迟。")
    out.append("- **TPOT**: Time Per Output Token —— 剔除首 token 后，平均每个输出 token 的耗时。")
    out.append("- **ITL**:  Inter-Token Latency —— 相邻两个 token 之间的时间间隔。")
    out.append("- **每秒 t/s**: 每秒 token 数（吞吐）；**峰值输出 t/s** 是 1 秒粒度下的最高值。")
    out.append("- **每并发 t/s**: `每秒 t/s ÷ 平均并发`，反映单路请求的有效算力。")
    out.append("- **实际平均并发 / 峰值并发**: 压测期间客户端侧的并发统计，理想情况下贴近 `--max-concurrency`。")
    out.append("")
    out.append("### 如何看这张表（经验）")
    out.append("- **拐点**: QPS 随并发增长 → 到某档后 QPS 几乎不再增长，但 P99 延迟暴涨，这一档就是服务甜蜜点的上界。")
    out.append("- **SLO 取数**: 给 `P99 首字 < X ms` 和 `P99 耗时 < Y ms` 画一条红线，落在红线内的最大并发档位就是可用容量。")
    out.append("- **每并发 t/s**: 在并发没打满 GPU 之前，这个值应该相对稳定；一旦开始下降，说明已经进入排队 / 资源争抢区间。")
    out.append("")
    return "\n".join(out)


# =============================================================================
# 5. 渲染 CSV（Excel 友好：一行一档，不带中文逗号千分位）
# =============================================================================
def write_csv(records: List[Dict[str, Any]], csv_path: str) -> None:
    expanded = [expand_record(r) for r in records]

    def _sort_key(r: Dict[str, Any]):
        try:
            return (0, int(r["__label__"]))
        except Exception:
            return (1, str(r["__label__"]))

    expanded.sort(key=_sort_key)

    headers = [col_name for _k, col_name, _g, _f in COLUMNS]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in expanded:
            row = []
            for key, _col_name, _g, _fmt in COLUMNS:
                v = r.get(key)
                # CSV 写原始数值（Excel 打开后好做公式计算），不套千分位
                if isinstance(v, float):
                    if math.isnan(v) or math.isinf(v):
                        row.append("")
                    else:
                        row.append(f"{v:.4f}")
                elif v is None:
                    row.append("")
                else:
                    row.append(v)
            w.writerow(row)
    print(f"[OK] CSV written to: {csv_path}")


# =============================================================================
# 6. 可选渲染 HTML（直接双击浏览器打开，适合发给不看 Markdown 的同事）
# =============================================================================
HTML_CSS = """
<style>
body { font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
       padding: 24px; color:#222; }
h1 { border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { margin-top: 28px; color:#1a4f9e; }
table { border-collapse: collapse; margin: 12px 0 24px; font-size: 13px; }
th, td { border: 1px solid #bbb; padding: 6px 10px; text-align: right; }
th { background: #f3f6fb; font-weight: 600; white-space: nowrap; }
td:first-child, th:first-child { text-align: center; font-weight: 600; background:#fafafa; }
tr:nth-child(even) td { background: #fbfcfe; }
.group-row th { background:#e8eef8; color:#1a4f9e; font-style: italic; font-weight: 500; }
.meta { color:#666; font-size: 12px; }
.note { background:#fffbe6; border-left:4px solid #f5c518; padding:10px 14px; margin: 12px 0; font-size: 13px; }
</style>
"""


def render_html(records: List[Dict[str, Any]]) -> str:
    if not records:
        return "<p>No records</p>"
    expanded = [expand_record(r) for r in records]

    def _sort_key(r: Dict[str, Any]):
        try:
            return (0, int(r["__label__"]))
        except Exception:
            return (1, str(r["__label__"]))

    expanded.sort(key=_sort_key)

    r0 = expanded[0]
    server = r0.get("server_info") or {}
    cfg_rows = [
        ("Backend", r0.get("backend")),
        ("Dataset", r0.get("dataset_name")),
        ("Input len (random)", r0.get("random_input_len")),
        ("Output len (random)", r0.get("random_output_len")),
        ("Range ratio", r0.get("random_range_ratio")),
        ("Model", server.get("served_model_name") or server.get("model_path")),
        ("TP size", server.get("tp_size")),
        ("Attention backend", server.get("attention_backend")),
        ("Chunked prefill size", server.get("chunked_prefill_size")),
        ("Max running requests", server.get("max_running_requests")),
        ("SGLang version", server.get("version")),
    ]

    html: List[str] = []
    html.append("<html><head><meta charset='utf-8'><title>Bench Report</title>")
    html.append(HTML_CSS)
    html.append("</head><body>")
    html.append("<h1>压测报告（压力阶梯对比）</h1>")
    html.append(f"<div class='meta'>Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>")

    # 配置
    html.append("<h2>本次压测配置</h2>")
    html.append("<table>")
    for k, v in cfg_rows:
        html.append(f"<tr><th>{k}</th><td style='text-align:left'>{'' if v is None else v}</td></tr>")
    html.append("</table>")

    # 主表
    html.append("<h2>性能阶梯</h2>")
    html.append("<table>")
    # group row
    html.append("<tr class='group-row'>")
    prev_group = None
    for _k, _col_name, group, _f in COLUMNS:
        label = f"〔{group}〕" if group != prev_group else ""
        html.append(f"<th>{label}</th>")
        prev_group = group
    html.append("</tr>")
    # header
    html.append("<tr>")
    for _k, col_name, _g, _f in COLUMNS:
        html.append(f"<th>{col_name}</th>")
    html.append("</tr>")
    # body
    for r in expanded:
        html.append("<tr>")
        for key, _col_name, _g, fmt in COLUMNS:
            html.append(f"<td>{fmt(r.get(key))}</td>")
        html.append("</tr>")
    html.append("</table>")

    html.append("<div class='note'><b>怎么看这张表？</b> "
                "QPS 随并发增长，到某档后 QPS 接近水平线但 P99 耗时陡增 —— 这就是服务的甜蜜点上界。"
                "结合 SLO（例如 P99 首字 &lt; 500ms）画红线，就能读出服务的可用容量。</div>")

    html.append("</body></html>")
    return "\n".join(html)


# =============================================================================
# 7. CLI
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render bench_serving JSONL into a human-friendly sweep table."
    )
    parser.add_argument("inputs", nargs="+", help="One or more bench_serving JSONL files.")
    parser.add_argument("--md", default=None, help="Write Markdown report to file.")
    parser.add_argument("--csv", default=None, help="Write CSV to file (Excel friendly).")
    parser.add_argument("--html", default=None, help="Write a self-contained HTML report.")
    parser.add_argument("--stdout", action="store_true",
                        help="Print Markdown to stdout even if --md is given.")
    args = parser.parse_args()

    records = load_records(args.inputs)
    if not records:
        print("No records loaded, exit.", file=sys.stderr)
        sys.exit(1)

    md = render_markdown(records)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"[OK] Markdown written to: {args.md}")
        if args.stdout:
            print()
            print(md)
    else:
        print(md)

    if args.csv:
        write_csv(records, args.csv)

    if args.html:
        html = render_html(records)
        with open(args.html, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"[OK] HTML written to: {args.html}")


if __name__ == "__main__":
    main()
