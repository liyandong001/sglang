#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an offline HTML report from MiniMax-M2.5 KV cache benchmark CSV files."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any


SLA_TTFT_SECONDS = 1.5
EXCLUDED_FROM_SLA_BEST_THREADS = {60}


@dataclass(frozen=True)
class Config:
    key: str
    label: str
    short: str
    color: str
    filename: str
    conclusion: str


CONFIGS = [
    Config(
        key="vllmBase",
        label="vLLM 基线",
        short="vLLM Base",
        color="#4c5b6f",
        filename="vllm_baseline.csv",
        conclusion="线上基线，可上线最佳点代表当前线上容量基准。",
    ),
    Config(
        key="vllmFp8",
        label="vLLM FP8 KV",
        short="vLLM FP8",
        color="#2367b3",
        filename="vllm_kvfp8.csv",
        conclusion="KV cache footprint 下降，SLA 内 QPM 明显提升。",
    ),
    Config(
        key="sglFp8",
        label="SGLang FP8 KV",
        short="SGL FP8",
        color="#0b8f84",
        filename="sglang_kvfp8.csv",
        conclusion="吞吐接近 vLLM FP8，同等负载下延迟路径更有优化空间。",
    ),
    Config(
        key="sglCpuKv",
        label="SGLang CPU KV Cache",
        short="SGL CPU KV",
        color="#c56b17",
        filename="sglang_kvfp8_h2x_pg_mf92_r64_c32k.csv",
        conclusion="GPU KV 不足时扩容量，把 SLA 内可上线并发推高。",
    ),
    Config(
        key="sglMoeOpt",
        label="SGLang MoE Kernel Opt",
        short="SGL MoE Opt",
        color="#248a48",
        filename="sglang_fp8_h2x_pg_m92_r64_moeopt.csv",
        conclusion="当前最有效增益：同并发下吞吐和延迟同时改善。",
    ),
]


CSV_COLUMNS = {
    "c": "线程数",
    "submitted": "提交请求",
    "responses": "响应请求",
    "err": "错误数",
    "elapsed": "总耗时",
    "submitQps": "提交qps",
    "submitQpm": "提交qpm",
    "qps": "响应qps",
    "qpm": "响应qpm",
    "lat": "平均耗时",
    "p99lat": "p99耗时",
    "p999lat": "p999耗时",
    "ttft": "平均首字",
    "p99ttft": "p99首字",
    "p999ttft": "p999首字",
    "inputTokens": "总输入token",
    "hit": "token缓存命中率",
    "outputTokens": "总输出token",
    "inputTps": "总输入t/s",
    "out": "总输出t/s",
    "avgInput": "平均输入token",
    "avgOutput": "平均输出token",
}


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MiniMax-M2.5 Agent Serving 优化收益报告</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #647084;
      --line: #d9e0ea;
      --soft-line: #edf1f6;
      --blue: #2367b3;
      --green: #248a48;
      --amber: #c56b17;
      --red: #b64735;
      --shadow: 0 14px 34px rgba(23, 32, 51, 0.08);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
      letter-spacing: 0;
    }

    .page {
      width: min(1440px, calc(100vw - 40px));
      margin: 0 auto;
      padding: 28px 0 52px;
    }

    header {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 24px;
      align-items: start;
      margin-bottom: 22px;
    }

    .eyebrow {
      margin: 0 0 8px;
      color: var(--blue);
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
    }

    h1 {
      margin: 0;
      font-size: clamp(30px, 4vw, 48px);
      line-height: 1.08;
      font-weight: 800;
    }

    .subtitle {
      margin: 14px 0 0;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.7;
      max-width: 900px;
    }

    .report-meta {
      min-width: 206px;
      padding: 14px 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      color: var(--muted);
      box-shadow: var(--shadow);
      font-size: 13px;
      line-height: 1.7;
    }

    .report-meta strong {
      display: block;
      color: var(--ink);
      font-size: 20px;
      line-height: 1.3;
    }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }

    .kpi, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .kpi {
      padding: 17px 18px;
      min-height: 128px;
    }

    .kpi .label {
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
    }

    .kpi .value {
      margin-top: 12px;
      font-size: 34px;
      line-height: 1;
      font-weight: 800;
    }

    .kpi .delta {
      margin-top: 12px;
      color: var(--green);
      font-size: 13px;
      font-weight: 700;
    }

    .kpi .delta.warn { color: var(--amber); }

    .grid-2 {
      display: grid;
      grid-template-columns: minmax(0, 1.16fr) minmax(0, 0.84fr);
      gap: 16px;
      margin-top: 16px;
    }

    .grid-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin-top: 16px;
    }

    .panel {
      padding: 18px;
      min-width: 0;
    }

    .section-head {
      display: flex;
      justify-content: space-between;
      gap: 18px;
      align-items: flex-start;
      margin-bottom: 12px;
    }

    h2 {
      margin: 0;
      font-size: 19px;
      line-height: 1.3;
    }

    .note, .chart-note {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }

    .summary-list {
      display: grid;
      gap: 10px;
      margin: 4px 0 0;
      padding: 0;
      list-style: none;
    }

    .summary-list li {
      padding-left: 18px;
      position: relative;
      color: #26334a;
      line-height: 1.7;
      font-size: 14px;
    }

    .summary-list li::before {
      content: "";
      position: absolute;
      left: 0;
      top: 12px;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--blue);
    }

    .tag-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 14px;
    }

    .tag {
      display: inline-flex;
      align-items: center;
      min-height: 26px;
      padding: 4px 9px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #f8fafc;
      color: #39465a;
      font-size: 12px;
      font-weight: 700;
    }

    .chart {
      width: 100%;
      min-height: 320px;
    }

    .chart.tall { min-height: 410px; }

    svg {
      display: block;
      width: 100%;
      height: 100%;
      overflow: visible;
      font-family: inherit;
    }

    .legend {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }

    .legend span {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
    }

    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      display: inline-block;
    }

    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      min-width: 1080px;
      font-size: 13px;
    }

    th, td {
      padding: 11px 12px;
      border-bottom: 1px solid var(--soft-line);
      text-align: right;
      white-space: nowrap;
    }

    th {
      position: sticky;
      top: 0;
      background: #f7f9fc;
      color: #47566c;
      font-size: 12px;
      font-weight: 800;
    }

    th:first-child, td:first-child,
    th:last-child, td:last-child { text-align: left; }

    tbody tr:last-child td { border-bottom: 0; }

    .gain { color: var(--green); font-weight: 800; }
    .loss { color: var(--red); font-weight: 800; }
    .neutral { color: var(--muted); font-weight: 700; }

    .callout {
      border-left: 4px solid var(--green);
      background: #f2fbf6;
      padding: 13px 15px;
      border-radius: 8px;
      line-height: 1.7;
      color: #254735;
      font-size: 14px;
    }

    .risk {
      border-left-color: var(--amber);
      background: #fff8ed;
      color: #5a3a13;
    }

    .step-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-height: 158px;
      background: #fbfcfe;
    }

    .step-card strong {
      display: block;
      margin-bottom: 8px;
      font-size: 15px;
    }

    .step-card p {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.65;
    }

    footer {
      margin-top: 18px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.7;
    }

    @media (max-width: 1100px) {
      .kpi-grid, .grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid-2 { grid-template-columns: 1fr; }
    }

    @media (max-width: 760px) {
      .page {
        width: min(100vw - 24px, 720px);
        padding-top: 18px;
      }
      header { grid-template-columns: 1fr; }
      .kpi-grid, .grid-3 { grid-template-columns: 1fr; }
      .section-head { display: block; }
      .chart { min-height: 360px; }
    }
  </style>
</head>
<body>
  <div class="page">
    <header>
      <div>
        <p class="eyebrow">Agent Serving Performance Report</p>
        <h1>MiniMax-M2.5 Agent Serving 优化收益报告</h1>
        <p class="subtitle">
          目标是评估 SGLang 在 Agent 场景下相对线上 vLLM 的吞吐、首字和尾延迟收益。报告口径：完整展示压测曲线；阶段收益按“平均首字 &lt;= 1.5s”作为可上线 SLA 标准取最佳点。
        </p>
      </div>
      <div class="report-meta">
        <strong>4 卡压测</strong>
        模型：MiniMax-M2.5<br />
        SLA：平均首字 &lt;= <span id="slaValue"></span>s<br />
        生成日期：<span id="reportDate"></span>
      </div>
    </header>

    <section class="kpi-grid" id="kpis"></section>

    <section class="grid-2">
      <article class="panel">
        <div class="section-head">
          <div>
            <h2>结论摘要</h2>
            <p class="note">以下结论由 build_report.py 从 CSV 离线计算生成；完整曲线保留所有压测点。</p>
          </div>
        </div>
        <ul class="summary-list" id="summaryList"></ul>
        <div class="tag-row" id="tagRow"></div>
      </article>

      <aside class="panel">
        <h2>推荐上线配置</h2>
        <p class="note" id="servingNote" style="margin-top: 10px;"></p>
        <div style="height: 12px;"></div>
        <div class="callout" id="slaNote"></div>
        <div style="height: 12px;"></div>
        <div class="callout risk" id="dataNote"></div>
      </aside>
    </section>

    <section class="panel" style="margin-top: 16px;">
      <div class="section-head">
        <div>
          <h2>TPOT 口径补充</h2>
          <p class="chart-note" id="tpotIntro"></p>
        </div>
      </div>
      <div class="callout" id="tpotFormula"></div>
      <div style="height: 12px;"></div>
      <div class="table-wrap">
        <table id="tpotTable"></table>
      </div>
    </section>

    <section class="panel" style="margin-top: 16px;">
      <div class="section-head">
        <div>
          <h2>SLA 口径下的阶段收益</h2>
          <p class="chart-note">每个方案取平均首字 &lt;= 1.5s 时 QPM 最高的点；柱顶展示相对上一步的 QPM 收益。</p>
        </div>
      </div>
      <div class="chart tall" id="stageChart"></div>
      <div class="legend" id="stageLegend"></div>
    </section>

    <section class="grid-2">
      <article class="panel">
        <div class="section-head">
          <div>
            <h2>完整吞吐曲线</h2>
            <p class="chart-note">展示所有压测点，包括超过 SLA 的点；错误点使用空心标记。</p>
          </div>
        </div>
        <div class="chart" id="qpmCurve"></div>
        <div class="legend" id="curveLegend"></div>
      </article>

      <article class="panel">
        <div class="section-head">
          <div>
            <h2>首字延迟曲线</h2>
            <p class="chart-note">虚线是平均首字 SLA。曲线越早穿线，说明可上线并发上限越低。</p>
          </div>
        </div>
        <div class="chart" id="ttftCurve"></div>
        <div class="legend" id="ttftLegend"></div>
      </article>
    </section>

    <section class="grid-2">
      <article class="panel">
        <div class="section-head">
          <div>
            <h2>输出吞吐曲线</h2>
            <p class="chart-note">用于观察 decode 侧 token/s 和高并发压力边界。</p>
          </div>
        </div>
        <div class="chart" id="outCurve"></div>
        <div class="legend" id="outLegend"></div>
      </article>

      <article class="panel">
        <div class="section-head">
          <div>
            <h2>尾延迟曲线</h2>
            <p class="chart-note">用于观察 CPU KV 和 kernel 调优对长尾耗时的影响。</p>
          </div>
        </div>
        <div class="chart" id="p99Curve"></div>
        <div class="legend" id="p99Legend"></div>
      </article>
    </section>

    <section class="panel" style="margin-top: 16px;">
      <div class="section-head">
        <div>
          <h2>阶段收益明细表</h2>
          <p class="chart-note">收益列均由 Python 离线计算；延迟收益为“下降为正、上升为负”。</p>
        </div>
      </div>
      <div class="table-wrap">
        <table id="stageTable"></table>
      </div>
    </section>

    <section class="grid-2">
      <article class="panel">
        <div class="section-head">
          <div>
            <h2>关键对比</h2>
            <p class="chart-note">同并发对比用于看 kernel/系统路径收益；SLA 最佳点对比用于看可上线容量收益。</p>
          </div>
        </div>
        <div class="table-wrap">
          <table id="matchedTable"></table>
        </div>
      </article>

      <article class="panel">
        <div class="section-head">
          <div>
            <h2>方案诊断</h2>
            <p class="chart-note">由阶段数据归纳，帮助解释每一步为什么有效。</p>
          </div>
        </div>
        <ul class="summary-list" id="diagnosisList"></ul>
      </article>
    </section>

    <section class="panel" style="margin-top: 16px;">
      <div class="section-head">
        <div>
          <h2>下一步调优方向</h2>
          <p class="chart-note">按“最可能继续带来收益”和“风险可控”排序。</p>
        </div>
      </div>
      <div class="grid-3" id="nextSteps"></div>
    </section>

    <footer id="footerNote"></footer>
  </div>

  <script type="application/json" id="data-json">__DATA_JSON__</script>
  <script type="application/json" id="report-json">__REPORT_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("data-json").textContent);
    const REPORT = JSON.parse(document.getElementById("report-json").textContent);
    const SLA_TTFT = REPORT.slaTtft;
    const SERIES = REPORT.series;

    function fmt(n, digits = 1) {
      return Number(n).toLocaleString("zh-CN", {maximumFractionDigits: digits, minimumFractionDigits: digits});
    }

    function signedPct(value) {
      const sign = value >= 0 ? "+" : "";
      return `${sign}${fmt(value, 1)}%`;
    }

    function clsFor(value) {
      if (Math.abs(value) < 0.05) return "neutral";
      return value > 0 ? "gain" : "loss";
    }

    function renderTextBlocks() {
      document.getElementById("slaValue").textContent = fmt(REPORT.slaTtft, 1);
      document.getElementById("reportDate").textContent = REPORT.generatedAt;
      document.getElementById("servingNote").textContent = REPORT.servingNote;
      document.getElementById("slaNote").textContent = REPORT.slaNote;
      document.getElementById("dataNote").textContent = REPORT.dataNote;
      document.getElementById("tpotIntro").textContent = REPORT.tpotIntro;
      document.getElementById("tpotFormula").textContent = REPORT.tpotFormula;
      document.getElementById("footerNote").textContent = REPORT.footerNote;
      document.getElementById("summaryList").innerHTML = REPORT.summaryBullets.map(item => `<li>${item}</li>`).join("");
      document.getElementById("diagnosisList").innerHTML = REPORT.diagnosis.map(item => `<li>${item}</li>`).join("");
      document.getElementById("tagRow").innerHTML = REPORT.tags.map(item => `<span class="tag">${item}</span>`).join("");
      document.getElementById("nextSteps").innerHTML = REPORT.nextSteps.map(item => `
        <div class="step-card">
          <strong>${item.title}</strong>
          <p>${item.body}</p>
        </div>
      `).join("");
    }

    function renderKpis() {
      document.getElementById("kpis").innerHTML = REPORT.kpis.map(card => `
        <article class="kpi">
          <div class="label">${card.label}</div>
          <div class="value">${card.value}</div>
          <div class="delta ${card.warn ? "warn" : ""}">${card.delta}</div>
        </article>
      `).join("");
    }

    function makeSvg(targetId, width = 820, height = 360) {
      const el = document.getElementById(targetId);
      el.innerHTML = "";
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute("role", "img");
      el.appendChild(svg);
      return {svg, width, height};
    }

    function add(svg, tag, attrs = {}, text = "") {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
      if (text) node.textContent = text;
      svg.appendChild(node);
      return node;
    }

    function ticks(max, count = 5) {
      const step = Math.ceil(max / count / 5) * 5 || 1;
      const out = [];
      for (let v = 0; v <= max + step * 0.4; v += step) out.push(v);
      return out;
    }

    function drawAxes(svg, dims, xTicks, yTicks, xScale, yScale, yLabel, xLabel) {
      const {left, right, top, bottom, width, height} = dims;
      add(svg, "line", {x1:left, y1:height-bottom, x2:width-right, y2:height-bottom, stroke:"#cbd5e1"});
      add(svg, "line", {x1:left, y1:top, x2:left, y2:height-bottom, stroke:"#cbd5e1"});
      yTicks.forEach(t => {
        const y = yScale(t);
        add(svg, "line", {x1:left, y1:y, x2:width-right, y2:y, stroke:"#edf1f6"});
        add(svg, "text", {x:left-10, y:y+4, fill:"#647084", "font-size":"12", "text-anchor":"end"}, fmt(t, t < 10 ? 1 : 0));
      });
      xTicks.forEach(t => {
        const x = xScale(t);
        add(svg, "line", {x1:x, y1:height-bottom, x2:x, y2:height-bottom+5, stroke:"#cbd5e1"});
        add(svg, "text", {x:x, y:height-bottom+22, fill:"#647084", "font-size":"12", "text-anchor":"middle"}, String(t));
      });
      add(svg, "text", {x:left, y:20, fill:"#47566c", "font-size":"12", "font-weight":"700"}, yLabel);
      add(svg, "text", {x:width-right, y:height-8, fill:"#47566c", "font-size":"12", "font-weight":"700", "text-anchor":"end"}, xLabel);
    }

    function drawStageChart() {
      const {svg, width, height} = makeSvg("stageChart", 1080, 410);
      const dims = {left:58, right:28, top:34, bottom:92, width, height};
      const data = REPORT.stageRows;
      const maxY = Math.ceil(Math.max(...data.map(d => d.best.qpm)) * 1.12 / 10) * 10;
      const yScale = y => dims.top + (maxY - y) / maxY * (height - dims.top - dims.bottom);
      const band = (width - dims.left - dims.right) / data.length;
      drawAxes(svg, dims, [], ticks(maxY, 5), x => x, yScale, "QPM", "");

      data.forEach((d, i) => {
        const x = dims.left + i * band + band * 0.18;
        const w = band * 0.64;
        const y = yScale(d.best.qpm);
        const h = height - dims.bottom - y;
        add(svg, "rect", {x, y, width:w, height:h, rx:5, fill:DATA[d.key].color});
        add(svg, "text", {x:x+w/2, y:y-10, fill:"#172033", "font-size":"14", "font-weight":"800", "text-anchor":"middle"}, fmt(d.best.qpm, 1));
        add(svg, "text", {x:x+w/2, y:height-dims.bottom+25, fill:"#26334a", "font-size":"12", "font-weight":"700", "text-anchor":"middle"}, d.name);
        add(svg, "text", {x:x+w/2, y:height-dims.bottom+43, fill:"#647084", "font-size":"12", "text-anchor":"middle"}, `${d.best.c} 并发 / 首字 ${fmt(d.best.ttft, 2)}s`);
        const label = i ? signedPct(d.gainVsPrev.qpm) : "base";
        add(svg, "text", {x:x+w/2, y:y+18, fill:"#ffffff", "font-size":"13", "font-weight":"800", "text-anchor":"middle"}, label);
      });

      const final = data[data.length - 1].best;
      const base = data[0].best;
      add(svg, "path", {
        d: `M ${dims.left + band * 0.5} ${yScale(base.qpm)} C ${dims.left + band * 1.6} ${yScale(base.qpm - 4)}, ${dims.left + band * 3.2} ${yScale(final.qpm + 8)}, ${dims.left + band * 4.5} ${yScale(final.qpm)}`,
        fill:"none", stroke:"#1f2937", "stroke-width":"2", "stroke-dasharray":"5 5"
      });
      add(svg, "text", {x:width-34, y:yScale(final.qpm)-22, fill:"#172033", "font-size":"14", "font-weight":"800", "text-anchor":"end"}, `累计 ${signedPct(data[data.length - 1].gainVsBase.qpm)} QPM`);

      document.getElementById("stageLegend").innerHTML = data.map(d => `
        <span><i class="swatch" style="background:${DATA[d.key].color}"></i>${d.name}</span>
      `).join("");
    }

    function drawLineChart(targetId, options) {
      const {svg, width, height} = makeSvg(targetId, 760, 340);
      const dims = {left:56, right:26, top:34, bottom:54, width, height};
      const allRows = options.series.flatMap(key => DATA[key].rows);
      const xMax = Math.max(...allRows.map(r => r.c));
      const yMaxRaw = Math.max(...allRows.map(r => r[options.y]));
      const yMax = Math.ceil(yMaxRaw * 1.08 / options.roundTo) * options.roundTo;
      const xScale = x => dims.left + x / xMax * (width - dims.left - dims.right);
      const yScale = y => dims.top + (yMax - y) / yMax * (height - dims.top - dims.bottom);
      drawAxes(svg, dims, [1,10,20,30,40,50,60,64], ticks(yMax, 5), xScale, yScale, options.yLabel, "并发");

      if (options.slaLine) {
        const y = yScale(options.slaLine.value);
        add(svg, "line", {x1:dims.left, y1:y, x2:width-dims.right, y2:y, stroke:"#b64735", "stroke-width":"2", "stroke-dasharray":"5 5"});
        add(svg, "text", {x:width-dims.right, y:y-8, fill:"#b64735", "font-size":"12", "font-weight":"800", "text-anchor":"end"}, options.slaLine.label);
      }

      options.series.forEach(key => {
        const rows = DATA[key].rows.slice().sort((a, b) => a.c - b.c);
        const d = rows.map((r, i) => `${i ? "L" : "M"} ${xScale(r.c)} ${yScale(r[options.y])}`).join(" ");
        add(svg, "path", {d, fill:"none", stroke:DATA[key].color, "stroke-width":"2.5"});
        rows.forEach(r => {
          add(svg, "circle", {
            cx:xScale(r.c),
            cy:yScale(r[options.y]),
            r:r.err ? 5.4 : 4.2,
            fill:r.err ? "#ffffff" : DATA[key].color,
            stroke:DATA[key].color,
            "stroke-width":r.err ? 2.4 : 1.6
          });
        });
      });
    }

    function drawLegends() {
      const html = SERIES.map(key => `<span><i class="swatch" style="background:${DATA[key].color}"></i>${DATA[key].label}</span>`).join("");
      const htmlWithErrors = html + `<span><i class="swatch" style="background:#ffffff;border:2px solid #647084"></i>错误点</span>`;
      document.getElementById("curveLegend").innerHTML = htmlWithErrors;
      document.getElementById("ttftLegend").innerHTML = html;
      document.getElementById("outLegend").innerHTML = htmlWithErrors;
      document.getElementById("p99Legend").innerHTML = htmlWithErrors;
    }

    function metricCell(value) {
      return `<td class="${clsFor(value)}">${signedPct(value)}</td>`;
    }

    function renderStageTable() {
      const body = REPORT.stageRows.map((d, i) => `
        <tr>
          <td><strong>${d.name}</strong></td>
          <td>${d.best.c}</td>
          <td>${fmt(d.best.qpm, 1)}</td>
          ${i ? metricCell(d.gainVsPrev.qpm) : `<td class="neutral">base</td>`}
          <td>${fmt(d.best.out, 1)}</td>
          ${i ? metricCell(d.gainVsPrev.out) : `<td class="neutral">base</td>`}
          <td>${fmt(d.best.ttft, 2)}s</td>
          ${i ? metricCell(d.gainVsPrev.ttftLatency) : `<td class="neutral">base</td>`}
          <td>${fmt(d.best.lat, 1)}s</td>
          ${i ? metricCell(d.gainVsPrev.avgLatency) : `<td class="neutral">base</td>`}
          <td>${fmt(d.best.p99lat, 1)}s</td>
          ${i ? metricCell(d.gainVsPrev.p99Latency) : `<td class="neutral">base</td>`}
          <td>${fmt(d.best.hit * 100, 1)}%</td>
          <td>${d.conclusion}</td>
        </tr>
      `).join("");
      document.getElementById("stageTable").innerHTML = `
        <thead>
          <tr>
            <th>方案</th>
            <th>最佳并发</th>
            <th>QPM</th>
            <th>QPM 收益</th>
            <th>输出 t/s</th>
            <th>输出收益</th>
            <th>平均首字</th>
            <th>首字收益</th>
            <th>平均耗时</th>
            <th>平均耗时收益</th>
            <th>p99 耗时</th>
            <th>p99 收益</th>
            <th>KV 命中</th>
            <th>结论</th>
          </tr>
        </thead>
        <tbody>${body}</tbody>
      `;
    }

    function renderTpotTable() {
      const body = REPORT.tpotRows.map(row => `
        <tr>
          <td><strong>${row.threshold}</strong></td>
          <td>${row.point}</td>
          <td>${fmt(row.qpm, 1)}</td>
          <td>${fmt(row.ttft, 2)}s</td>
          <td>${fmt(row.avgTpotMs, 1)}ms</td>
          <td>${fmt(row.p99TpotMsEst, 1)}ms</td>
          <td>${fmt(row.out, 1)}</td>
          <td>${row.note}</td>
        </tr>
      `).join("");
      document.getElementById("tpotTable").innerHTML = `
        <thead>
          <tr>
            <th>TPOT 门槛</th>
            <th>推荐点</th>
            <th>QPM</th>
            <th>平均首字</th>
            <th>平均 TPOT</th>
            <th>p99 TPOT 估算</th>
            <th>输出 t/s</th>
            <th>说明</th>
          </tr>
        </thead>
        <tbody>${body}</tbody>
      `;
    }

    function renderMatchedTable() {
      const body = REPORT.matchedRows.map(row => `
        <tr>
          <td><strong>${row.title}</strong></td>
          <td>${row.leftLabel}</td>
          <td>${row.rightLabel}</td>
          ${metricCell(row.gains.qpm)}
          ${metricCell(row.gains.out)}
          ${metricCell(row.gains.ttftLatency)}
          ${metricCell(row.gains.avgLatency)}
          ${metricCell(row.gains.p99Latency)}
          <td>${row.note}</td>
        </tr>
      `).join("");
      document.getElementById("matchedTable").innerHTML = `
        <thead>
          <tr>
            <th>对比</th>
            <th>对照组</th>
            <th>优化组</th>
            <th>QPM</th>
            <th>输出 t/s</th>
            <th>首字收益</th>
            <th>平均耗时收益</th>
            <th>p99 收益</th>
            <th>备注</th>
          </tr>
        </thead>
        <tbody>${body}</tbody>
      `;
    }

    renderTextBlocks();
    renderKpis();
    drawStageChart();
    drawLineChart("qpmCurve", {series: SERIES, y:"qpm", yLabel:"QPM", roundTo:10});
    drawLineChart("ttftCurve", {series: SERIES, y:"ttft", yLabel:"平均首字 / s", roundTo:2, slaLine:{value:SLA_TTFT, label:`SLA ${fmt(SLA_TTFT, 1)}s`}});
    drawLineChart("outCurve", {series: SERIES, y:"out", yLabel:"输出 token/s", roundTo:50});
    drawLineChart("p99Curve", {series: SERIES, y:"p99lat", yLabel:"p99 耗时 / s", roundTo:20});
    drawLegends();
    renderTpotTable();
    renderStageTable();
    renderMatchedTable();
  </script>
</body>
</html>
"""


def to_float(value: str | None) -> float:
    if value is None or value == "":
        return 0.0
    return float(value)


def to_int(value: str | None) -> int:
    if value is None or value == "":
        return 0
    return int(float(value))


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            item: dict[str, Any] = {}
            for out_key, csv_key in CSV_COLUMNS.items():
                if out_key in {"c", "submitted", "responses", "err", "inputTokens", "outputTokens"}:
                    item[out_key] = to_int(raw.get(csv_key))
                else:
                    item[out_key] = to_float(raw.get(csv_key))
            item["sourceFile"] = path.name
            output_denom = max(item["avgOutput"] - 1.0, 1.0)
            item["avgTpotMs"] = max(item["lat"] - item["ttft"], 0.0) / output_denom * 1000.0
            # This is an estimate from aggregate p99 latency and average output length.
            # A strict p99 TPOT requires per-request latency and token counts.
            item["p99TpotMsEst"] = max(item["p99lat"] - item["p99ttft"], 0.0) / output_denom * 1000.0
            rows.append(item)
    rows.sort(key=lambda row: row["c"])
    return rows


def pct_increase(now: float, base: float) -> float:
    if base == 0:
        return 0.0
    return (now / base - 1.0) * 100.0


def latency_gain(now: float, base: float) -> float:
    if base == 0:
        return 0.0
    return (1.0 - now / base) * 100.0


def signed_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1f}%"


def fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def best_sla(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        row
        for row in rows
        if row["ttft"] <= SLA_TTFT_SECONDS
        and row["c"] not in EXCLUDED_FROM_SLA_BEST_THREADS
    ]
    if not candidates:
        raise ValueError("No row satisfies SLA for a config")
    return max(candidates, key=lambda row: row["qpm"])


def max_row(rows: list[dict[str, Any]], metric: str, exclude_threads: set[int] | None = None) -> dict[str, Any]:
    excluded = exclude_threads or set()
    return max((row for row in rows if row["c"] not in excluded), key=lambda row: row[metric])


def gains(now: dict[str, Any], base: dict[str, Any]) -> dict[str, float]:
    return {
        "qpm": pct_increase(now["qpm"], base["qpm"]),
        "out": pct_increase(now["out"], base["out"]),
        "ttftLatency": latency_gain(now["ttft"], base["ttft"]),
        "avgLatency": latency_gain(now["lat"], base["lat"]),
        "p99Latency": latency_gain(now["p99lat"], base["p99lat"]),
        "p99TtftLatency": latency_gain(now["p99ttft"], base["p99ttft"]),
        "hit": pct_increase(now["hit"], base["hit"]),
    }


def row_at(rows: list[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    for row in rows:
        if row["c"] == concurrency:
            return row
    raise KeyError(f"Missing row for concurrency={concurrency}")


def make_kpis(stage_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base = stage_rows[0]["best"]
    vllm_fp8 = stage_rows[1]["best"]
    final = stage_rows[-1]["best"]
    final_vs_base = gains(final, base)
    final_vs_vllm_fp8 = gains(final, vllm_fp8)
    return [
        {
            "label": "SLA 内推荐 QPM",
            "value": fmt(final["qpm"], 1),
            "delta": f"{signed_pct(final_vs_base['qpm'])} vs vLLM 基线",
        },
        {
            "label": "相对 vLLM FP8 KV",
            "value": signed_pct(final_vs_vllm_fp8["qpm"]),
            "delta": f"QPM {fmt(vllm_fp8['qpm'], 1)} -> {fmt(final['qpm'], 1)}",
        },
        {
            "label": "推荐上线并发",
            "value": str(final["c"]),
            "delta": f"平均首字 {fmt(final['ttft'], 2)}s",
            "warn": True,
        },
        {
            "label": "输出吞吐",
            "value": fmt(final["out"], 1),
            "delta": f"{signed_pct(final_vs_base['out'])} vs vLLM 基线",
        },
    ]


def make_matched_rows(data: dict[str, dict[str, Any]], stage_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def compare(title: str, left_key: str, left_c: int, right_key: str, right_c: int, note: str) -> dict[str, Any]:
        left = row_at(data[left_key]["rows"], left_c)
        right = row_at(data[right_key]["rows"], right_c)
        return {
            "title": title,
            "leftLabel": f"{data[left_key]['short']} @{left_c}",
            "rightLabel": f"{data[right_key]['short']} @{right_c}",
            "left": left,
            "right": right,
            "gains": gains(right, left),
            "note": note,
        }

    final = stage_rows[-1]["best"]
    base = stage_rows[0]["best"]
    final_vs_base = gains(final, base)
    return [
        compare(
            "SGLang FP8 KV vs vLLM FP8",
            "vllmFp8",
            20,
            "sglFp8",
            20,
            "同为 FP8 KV 的引擎路径对比。",
        ),
        compare(
            "CPU KV Cache 容量收益",
            "sglFp8",
            20,
            "sglCpuKv",
            40,
            "对比 SGLang FP8 SLA 最佳点和 CPU KV Cache SLA 最佳点。",
        ),
        compare(
            "MoE kernel 调优收益",
            "sglCpuKv",
            40,
            "sglMoeOpt",
            40,
            "同 40 并发，直接观察 kernel 调优收益。",
        ),
        {
            "title": "最终方案 vs vLLM 基线",
            "leftLabel": f"{data['vllmBase']['short']} @{base['c']}",
            "rightLabel": f"{data['sglMoeOpt']['short']} @{final['c']}",
            "left": base,
            "right": final,
            "gains": final_vs_base,
            "note": "SLA 口径下最佳点对比，衡量可上线容量收益。",
        },
    ]


def best_tpot_point(
    data: dict[str, dict[str, Any]],
    metric: str,
    threshold_ms: float,
    require_ttft_sla: bool = False,
) -> tuple[str, dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any]]] = []
    for key, config_data in data.items():
        for row in config_data["rows"]:
            if row["c"] in EXCLUDED_FROM_SLA_BEST_THREADS:
                continue
            if row["err"] > 0:
                continue
            if require_ttft_sla and row["ttft"] > SLA_TTFT_SECONDS:
                continue
            if row[metric] <= threshold_ms:
                candidates.append((key, row))
    if not candidates:
        raise ValueError(f"No TPOT point found for {metric}<={threshold_ms}")
    return max(candidates, key=lambda item: item[1]["qpm"])


def make_tpot_rows(data: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        {
            "threshold": "平均 TPOT <= 60ms",
            "metric": "avgTpotMs",
            "limit": 60.0,
            "requireTtft": False,
            "note": "偏低延迟口径，适合保守上线或 latency-sensitive 流量。",
        },
        {
            "threshold": "平均 TPOT <= 90ms",
            "metric": "avgTpotMs",
            "limit": 90.0,
            "requireTtft": False,
            "note": "当前最均衡的 TPOT 门槛，仍能命中最终推荐点。",
        },
        {
            "threshold": "平均 TPOT <= 100ms",
            "metric": "avgTpotMs",
            "limit": 100.0,
            "requireTtft": False,
            "note": "吞吐优先口径；当前最佳仍是 40 并发而不是更高并发。",
        },
        {
            "threshold": "p99 TPOT 估算 <= 300ms",
            "metric": "p99TpotMsEst",
            "limit": 300.0,
            "requireTtft": False,
            "note": "偏保守尾延迟口径；p99 TPOT 为聚合指标估算。",
        },
        {
            "threshold": "p99 TPOT 估算 <= 450ms",
            "metric": "p99TpotMsEst",
            "limit": 450.0,
            "requireTtft": True,
            "note": "同时满足平均首字 SLA 的均衡尾延迟口径。",
        },
    ]
    rows: list[dict[str, Any]] = []
    for spec in specs:
        key, row = best_tpot_point(
            data,
            metric=spec["metric"],
            threshold_ms=spec["limit"],
            require_ttft_sla=spec["requireTtft"],
        )
        rows.append(
            {
                "threshold": spec["threshold"],
                "point": f"{data[key]['label']} @{row['c']}",
                "qpm": row["qpm"],
                "ttft": row["ttft"],
                "avgTpotMs": row["avgTpotMs"],
                "p99TpotMsEst": row["p99TpotMsEst"],
                "out": row["out"],
                "note": spec["note"],
            }
        )
    return rows


def build_report(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    stage_rows: list[dict[str, Any]] = []
    base_best: dict[str, Any] | None = None
    prev_best: dict[str, Any] | None = None
    for config in CONFIGS:
        best = best_sla(data[config.key]["rows"])
        if base_best is None:
            base_best = best
        stage_rows.append(
            {
                "key": config.key,
                "name": config.label,
                "best": best,
                "conclusion": config.conclusion,
                "gainVsPrev": gains(best, prev_best) if prev_best else {},
                "gainVsBase": gains(best, base_best),
            }
        )
        prev_best = best

    base = stage_rows[0]["best"]
    vllm_fp8 = stage_rows[1]["best"]
    sgl_fp8 = stage_rows[2]["best"]
    cpu_kv = stage_rows[3]["best"]
    final = stage_rows[-1]["best"]
    final_vs_base = gains(final, base)
    final_vs_vllm_fp8 = gains(final, vllm_fp8)
    moe_vs_cpu_40 = gains(row_at(data["sglMoeOpt"]["rows"], 40), row_at(data["sglCpuKv"]["rows"], 40))
    low_latency = max(
        (row for row in data["sglMoeOpt"]["rows"] if row["ttft"] <= 1.0 and row["c"] not in EXCLUDED_FROM_SLA_BEST_THREADS),
        key=lambda row: row["qpm"],
    )
    pressure_peak = max_row(data["sglMoeOpt"]["rows"], "out", exclude_threads=EXCLUDED_FROM_SLA_BEST_THREADS)
    tpot_rows = make_tpot_rows(data)

    summary_bullets = [
        (
            f"推荐上线点是 <strong>{data['sglMoeOpt']['label']} @ {final['c']} 并发</strong>："
            f"QPM {fmt(final['qpm'], 1)}，平均首字 {fmt(final['ttft'], 2)}s，"
            f"平均 TPOT {fmt(final['avgTpotMs'], 1)}ms/token，"
            f"p99 TPOT 估算 {fmt(final['p99TpotMsEst'], 1)}ms/token，"
            f"输出吞吐 {fmt(final['out'], 1)} token/s。"
        ),
        (
            f"相对 vLLM 基线，SLA 内 QPM 从 {fmt(base['qpm'], 1)} 提升到 {fmt(final['qpm'], 1)}，"
            f"累计收益 <strong>{signed_pct(final_vs_base['qpm'])}</strong>；"
            f"相对 vLLM FP8 KV，QPM 收益 <strong>{signed_pct(final_vs_vllm_fp8['qpm'])}</strong>。"
        ),
        (
            f"CPU memory KV Cache 把 SGLang 可上线最佳并发从 {sgl_fp8['c']} 推到 {cpu_kv['c']}；"
            f"MoE kernel 调优在 40 并发下继续带来 QPM {signed_pct(moe_vs_cpu_40['qpm'])}、"
            f"平均耗时收益 {signed_pct(moe_vs_cpu_40['avgLatency'])}、p99 耗时收益 {signed_pct(moe_vs_cpu_40['p99Latency'])}。"
        ),
        (
            f"{pressure_peak['c']} 并发能看到输出吞吐 {fmt(pressure_peak['out'], 1)} token/s，"
            f"但平均首字 {fmt(pressure_peak['ttft'], 2)}s 已超过 SLA，应作为压力边界，不建议作为当前上线点。"
        ),
    ]

    diagnosis = [
        (
            f"<strong>vLLM FP8 KV</strong>：SLA QPM 从 {fmt(base['qpm'], 1)} 到 {fmt(vllm_fp8['qpm'], 1)}，"
            f"收益 {signed_pct(gains(vllm_fp8, base)['qpm'])}，说明 KV footprint 是线上基线的重要瓶颈。"
        ),
        (
            f"<strong>SGLang FP8 KV</strong>：SLA QPM 为 {fmt(sgl_fp8['qpm'], 1)}，"
            f"接近 vLLM FP8；后续收益主要来自容量路径和 kernel。"
        ),
        (
            f"<strong>CPU memory KV Cache</strong>：SLA 内最佳并发达到 {cpu_kv['c']}，"
            f"QPM {fmt(cpu_kv['qpm'], 1)}，但平均耗时和 p99 尾延迟变重。"
        ),
        (
            f"<strong>MoE kernel 调优</strong>：最终 SLA QPM {fmt(final['qpm'], 1)}，"
            f"KV 命中率 {fmt(final['hit'] * 100, 1)}%，是当前最直接的上线收益来源。"
        ),
    ]

    return {
        "generatedAt": date.today().isoformat(),
        "slaTtft": SLA_TTFT_SECONDS,
        "series": [config.key for config in CONFIGS],
        "stageRows": stage_rows,
        "kpis": make_kpis(stage_rows),
        "matchedRows": make_matched_rows(data, stage_rows),
        "tpotRows": tpot_rows,
        "tpotIntro": (
            "当前报告主选点不是按 TPOT，而是按平均首字 SLA 选点。"
            f"在这个推荐点上，平均 TPOT 为 {fmt(final['avgTpotMs'], 1)}ms/token，"
            f"p99 TPOT 聚合估算为 {fmt(final['p99TpotMsEst'], 1)}ms/token。"
        ),
        "tpotFormula": (
            "计算口径：平均 TPOT = (平均耗时 - 平均首字) / (平均输出 token - 1) * 1000。"
            "p99 TPOT 估算 = (p99 耗时 - p99 首字) / (平均输出 token - 1) * 1000；"
            "由于 CSV 没有逐请求明细，这不是严格 p99 TPOT，只适合作为尾部趋势参考。"
        ),
        "summaryBullets": summary_bullets,
        "diagnosis": diagnosis,
        "tags": [
            f"上线建议：{final['c']} 并发",
            f"低延迟备选：{low_latency['c']} 并发 / QPM {fmt(low_latency['qpm'], 1)}",
            "SLA 标准：平均首字 <= 1.5s",
            "60 并发错误点仅作展示",
        ],
        "servingNote": (
            "当前建议以 MoE kernel 调优后的 SGLang 配置作为主线：FP8 KV、"
            "HiCache ratio 2、page_first、mem-fraction-static 0.92、max-running-requests 64；"
            f"在线流量侧建议从 {final['c']} 并发限流起步。"
        ),
        "slaNote": (
            f"SLA 内最佳点定义为：平均首字 <= {fmt(SLA_TTFT_SECONDS, 1)}s 且 QPM 最高。"
            "图表仍展示所有超过 SLA 的点，用于观察压力边界。"
        ),
        "dataNote": (
            "错误数按 CSV 原样展示；线程数 60 的错误点来自压测数据问题，"
            "不参与 SLA 最佳点排序和阶段收益结论。"
        ),
        "footerNote": (
            "数据来源：experiments/kv-cache-minimax-m25-agent/data 下各方案压测 CSV。"
            f"评判标准：平均首字 <= {fmt(SLA_TTFT_SECONDS, 1)}s；"
            "完整曲线保留非 SLA 点，收益表由 build_report.py 离线计算生成。"
        ),
        "nextSteps": [
            {
                "title": f"1. Profile MoE Opt @{final['c']}/@45",
                "body": (
                    "先抓一轮 torch profiler 或 Nsight，确认剩余时间主要卡在 MoE GEMM、"
                    f"attention decode、KV swap，还是调度等待。@{final['c']} 是上线点，@45 是越过 SLA 的临界区域。"
                ),
            },
            {
                "title": "2. 做 chunked prefill sweep",
                "body": "当前 32k 适合吞吐，但首字尾部仍重。建议扫 16k、24k、32k，目标是在 QPM 不明显回退的前提下降低 p99 首字。",
            },
            {
                "title": "3. 继续 MoE shape tuning",
                "body": "围绕 MiniMax-M2.5 当前 E=256、N=384、FP8 W8A8 的 up/down 配置继续调 block shape、num_warps、num_stages，用真实 Agent 请求分布验证。",
            },
            {
                "title": "4. 分离低延迟和高吞吐池",
                "body": (
                    f"低延迟池可参考 {low_latency['c']} 并发：QPM {fmt(low_latency['qpm'], 1)}、"
                    f"平均首字 {fmt(low_latency['ttft'], 2)}s；吞吐池参考 {final['c']} 并发："
                    f"QPM {fmt(final['qpm'], 1)}、平均首字 {fmt(final['ttft'], 2)}s。"
                ),
            },
            {
                "title": "5. DeepEP / TBO 暂缓",
                "body": "当前 DeepEP low_latency kernel 不支持 MiniMax-M2.5 hidden size，TBO 也缺模型策略注册。修好后值得复测，但不建议作为本轮上线依赖。",
            },
            {
                "title": "6. 观测排队和 KV 命中",
                "body": "上线压测要同时看 request queue、GPU KV free pages、HiCache hit/miss、prefill/decode token/s。首字劣化通常先从排队和 KV 换入暴露。",
            },
        ],
    }


def safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    data: dict[str, dict[str, Any]] = {}
    for config in CONFIGS:
        path = data_dir / config.filename
        if not path.exists():
            raise FileNotFoundError(f"Missing benchmark CSV: {path}")
        data[config.key] = {
            "label": config.label,
            "short": config.short,
            "color": config.color,
            "sourceFile": config.filename,
            "rows": read_rows(path),
        }

    report = build_report(data)
    html = (
        HTML_TEMPLATE
        .replace("__DATA_JSON__", safe_json(data))
        .replace("__REPORT_JSON__", safe_json(report))
    )

    out_path = report_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    final = report["stageRows"][-1]["best"]
    base = report["stageRows"][0]["best"]
    print(f"Wrote {out_path}")
    print(
        "SLA best: "
        f"{report['stageRows'][-1]['name']} @{final['c']} "
        f"QPM={final['qpm']:.3f}, TTFT={final['ttft']:.3f}s, "
        f"gain_vs_vllm_base={pct_increase(final['qpm'], base['qpm']):.1f}%"
    )


if __name__ == "__main__":
    main()
