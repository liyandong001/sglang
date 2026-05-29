# 生产环境请求追踪

SGLang 基于 OpenTelemetry Collector 导出请求 trace 数据。启动服务时添加 `--enable-trace` 即可开启 trace，并通过 `--otlp-traces-endpoint` 配置 OpenTelemetry Collector 的 endpoint。

可视化效果的示例截图可以参考 https://github.com/sgl-project/sglang/issues/8965。

## 配置指南

本节说明如何配置请求追踪，并导出 trace 数据。

1. 安装所需依赖和工具

    * 安装 Docker 和 Docker Compose
    * 安装依赖

    ```bash
    # 进入 SGLang 根目录
    pip install -e "python[tracing]"

    # 或者手动通过 pip 安装依赖
    pip install opentelemetry-sdk opentelemetry-api opentelemetry-exporter-otlp opentelemetry-exporter-otlp-proto-grpc
    ```

2. 启动 OpenTelemetry Collector 和 Jaeger

    ```bash
    docker compose -f examples/monitoring/tracing_compose.yaml up -d
    ```

3. 启动开启 trace 的 SGLang server

    ```bash
    # 设置环境变量
    export SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS=500
    export SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE=64
    # 启动 prefill 和 decode server
    python -m sglang.launch_server --enable-trace --otlp-traces-endpoint 0.0.0.0:4317 <other option>
    # 启动 model-gate-way
    python -m sglang_router.launch_router --enable-trace --otlp-traces-endpoint 0.0.0.0:4317 <other option>
    ```

    将 `0.0.0.0:4317` 替换为 OpenTelemetry Collector 的实际 endpoint。如果你使用 `tracing_compose.yaml` 启动 OpenTelemetry Collector，默认接收端口是 4317。

    如需使用 HTTP/protobuf span exporter，请设置下面的环境变量，并将 endpoint 指向 HTTP 地址，例如 `http://0.0.0.0:4318/v1/traces`。

    ```bash
    export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
    ```

4. 发起一些请求

5. 观察 trace 数据是否已经导出

    * 在浏览器中访问 Jaeger 的 16686 端口，查看请求 trace 的可视化结果。
    * OpenTelemetry Collector 也会以 JSON 格式将 trace 数据导出到 `/tmp/otel_trace.json`。后续补丁中会提供一个工具，将这些数据转换成 Perfetto 兼容格式，从而可以在 Perfetto UI 中可视化请求。

6. 动态调整 trace level

    trace level 支持从 `0` 到 `3` 的可配置取值。不同 trace level 的含义如下：

    ```text
    0: 关闭 tracing
    1: 追踪重要切片
    2: 追踪除嵌套切片外的所有切片
    3: 追踪所有切片
    ```

    trace level 可以通过 HTTP API 动态设置，例如：

    ```bash
    curl http://0.0.0.0:30000/set_trace_level?level=2
    ```

    将 `0.0.0.0:30000` 替换为实际 server 地址，并将 `level=2` 替换为你想设置的 level。

    **注意**：必须设置 `--enable-trace` 参数，否则无论怎样动态调整 trace level，trace 功能都不会启用。

## 如何为感兴趣的切片添加 tracing？（API 介绍）

SGLang 已经在 tokenizer 和 scheduler 主线程中插入了埋点。如果你希望追踪额外的请求执行片段，或者进行更细粒度的 tracing，请使用下面介绍的 tracing package API。

**下面提到的实现都位于 `python/sglang/srt/observability/req_time_stats.py`。如果你想添加新的切片，请在这里实现。**

1. 初始化

    初始化阶段中，所有参与 tracing 的进程都应该执行：

    ```python
    process_tracing_init(otlp_traces_endpoint, server_name)
    ```

    `otlp_traces_endpoint` 来自启动参数。`server_name` 可以自由设置，但应在所有进程中保持一致。

    初始化阶段中，所有参与 tracing 的线程都应该执行：

    ```python
    trace_set_thread_info("thread label", tp_rank, dp_rank)
    ```

    `"thread label"` 可以理解为线程名称，用于在可视化视图中区分不同线程。

2. 为请求创建 trace context

    每个请求都需要调用 `TraceReqContext()` 初始化请求上下文。这个上下文用于生成 slice spans，并记录请求阶段信息。你可以将它存储在请求对象中，也可以作为全局变量维护。

3. 标记请求的开始和结束

    ```text
    trace_ctx.trace_req_start().
    trace_ctx.trace_req_finish()
    ```

    `trace_req_start()` 和 `trace_req_finish()` 必须在同一个进程中调用，例如在 tokenizer 中调用。

4. 为切片添加 tracing

    * 常规地添加 slice tracing：

        ```python
        trace_ctx.trace_slice_start(RequestStage.TOKENIZER.stage_name)
        trace_ctx.trace_slice_end(RequestStage.TOKENIZER.stage_name)

        or
        trace_ctx.trace_slice(slice: TraceSliceContext)
        ```

    * 一个线程中最后一个 slice 的结束必须标记 `thread_finish_flag=True`，或者显式调用 `trace_ctx.abort()`；否则线程 span 将无法正确生成。

        ```python
        trace_ctx.slice_end(RequestStage.D.stage_name, thread_finish_flag = True)
        trace_ctx.abort()
        ```

5. 当请求执行流转移到另一个线程时，需要显式重建线程上下文。

    * receiver：通过 ZMQ 收到请求后，执行以下代码：

        ```python
        trace_ctx.rebuild_thread_context()
        ```

## 如何扩展 tracing 框架以支持复杂 tracing 场景

当前提供的 tracing package 仍有进一步发展的空间。如果你希望基于它构建更高级的能力，需要先理解它现有的设计原则。

tracing 框架实现的核心在于 span 结构和 trace context 的设计。为了聚合分散的切片，并支持同时追踪多个请求，SGLang 设计了三级 trace context 结构，也可以理解为三级 span 结构：`TraceReqContext`、`TraceThreadContext` 和 `TraceSliceContext`。它们的关系如下：

```text
TraceReqContext (req_id="req-123")
├── TraceThreadContext(thread_label="scheduler", tp_rank=0)
|     └── TraceSliceContext(slice_name="prefill")
|
└── TraceThreadContext(thread_label="scheduler", tp_rank=1)
      └── TraceSliceContext(slice_name="prefill")
```

每个被追踪的请求都会维护一个全局 `TraceReqContext`，并创建一个对应的 request span。对于每个处理该请求的线程，都会记录一个 `TraceThreadContext`，并创建一个 thread span。`TraceThreadContext` 嵌套在 `TraceReqContext` 内部；当前被追踪的每个代码切片（可能存在嵌套）都会存储在对应的 `TraceThreadContext` 中。

除上述层级关系外，每个 slice 还会通过 `Span.add_link()` 记录它的前一个 slice，这可用于追踪执行流。
