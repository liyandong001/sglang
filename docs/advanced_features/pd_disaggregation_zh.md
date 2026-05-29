# PD 分离

## 为什么需要 PD 分离？PD 分离是什么？

大语言模型（LLM）推理通常包含两个不同阶段：**Prefill** 和 **Decode**。Prefill 阶段是**计算密集型**的，需要处理完整输入序列；Decode 阶段则是**内存密集型**的，需要维护用于生成 token 的 Key-Value（KV）缓存。传统上，这两个阶段由统一引擎共同处理，而将 prefill 与 decode 批次混合调度会带来效率问题。为了解决这些问题，SGLang 引入了 **Prefill and Decoding（PD）分离**。

### 统一调度存在的问题

传统统一引擎会同时处理 prefill 和 decode 批次，这会带来两个显著问题：

1. **Prefill 打断 Decode**：新进入的 prefill 批次会频繁打断正在执行的 decode 批次，从而显著增加 token 生成延迟。
2. **DP Attention 负载不均衡**：在数据并行（DP）attention 场景下，某个 DP worker 可能正在处理 prefill 批次，而另一个 DP worker 同时处理 decode 批次，这会进一步拉高 decode 延迟。

PD 分离通过将这两个阶段拆分开来解决上述问题，使得每个阶段都可以采用更合适的优化策略。

设计细节请参考：[设计文档](https://docs.google.com/document/d/1rQXJwKd5b9b1aOzLh98mnyMhBMhlxXA5ATZTHoQrwvc/edit?tab=t.0)

当前支持使用 **Mooncake** 和 **NIXL** 作为传输引擎。

## PD 分离模式下的性能分析

如果你需要在 PD 分离模式下对 prefill 或 decode worker 进行 profiling，请参考 Benchmark and Profiling 指南中的 [Profile In PD Disaggregation Mode](https://docs.sglang.io/developer_guide/benchmark_and_profiling.html#profile-in-pd-disaggregation-mode) 一节。由于 torch profiler 的限制，prefill worker 和 decode worker 必须通过专用命令行参数分别进行分析。

## Router 集成

为了在大规模部署中为 PD 分离提供负载均衡和容错能力，SGLang 提供了 router。该 router 可以依据不同路由策略，在 prefill 实例与 decode 实例之间分发请求。关于如何为 PD 分离配置路由、可选配置项以及部署模式的详细说明，请参考 [SGLang Model Gateway（原 Router）](../advanced_features/sgl_model_gateway.md#prefill-decode-disaggregation)。

## Mooncake

### 环境要求

```bash
uv pip install mooncake-transfer-engine
```

### 使用方式

### Llama 单机部署

```bash
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill \
  --port 30000 \
  --disaggregation-ib-device mlx5_roce0
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode \
  --port 30001 \
  --base-gpu-id 1 \
  --disaggregation-ib-device mlx5_roce0
python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:30000 --decode http://127.0.0.1:30001 --host 0.0.0.0 --port 8000
```

### DeepSeek 多机部署

```bash
# prefill 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-ib-device ${device_name} \
  --disaggregation-mode prefill \
  --host ${local_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 0 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8
# prefill 1
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-ib-device ${device_name} \
  --disaggregation-mode prefill \
  --host ${local_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 1 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8
# decode 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-ib-device ${device_name} \
  --disaggregation-mode decode \
  --host ${local_ip} \
  --port 30001 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 0 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8 \
  --max-running-requests 128
# decode 1
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-ib-device ${device_name} \
  --disaggregation-mode decode \
  --host ${local_ip} \
  --port 30001 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 1 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8 \
  --max-running-requests 128
```

### 高级配置

基于 Mooncake 的 PD 分离支持以下环境变量，可用于更细粒度地控制系统行为。

#### NVLink 传输配置

如果你希望通过 mooncake 后端使用 NVLink 来传输 KV Cache（推荐用于 NVL72 部署），请设置以下环境变量。注意，辅助数据传输目前仍会继续使用 TCP，这只是临时方案。

```bash
export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
export MC_FORCE_MNNVL=True
```

`SGLANG_MOONCAKE_CUSTOM_MEM_POOL` 环境变量用于启用自定义内存池。支持的取值包括 `NVLINK`（或 `True`）、`BAREX` 和 `INTRA_NODE_NVLINK`。

#### Prefill Server 配置

| Variable | Description | Default |
|:--------:|:-----------:|:--------:|
| **`SGLANG_DISAGGREGATION_THREAD_POOL_SIZE`** | 控制每个 TP rank 上用于 KVCache 传输操作的 worker 线程总数 | 一个动态值，由 `int(0.75 * os.cpu_count()) // 8)` 计算得到，并限制在大于 4 且小于 12 的范围内，以保证效率并避免线程竞争 |
| **`SGLANG_DISAGGREGATION_QUEUE_SIZE`** | 设置并行传输队列数量。来自多个 decode 实例的 KVCache 传输请求会被分片到这些队列中，以便同时共享线程和传输带宽。如果设置为 `1`，则请求会按照 FCFS 策略逐个传输 | `4` |
| **`SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`** | 请求初始化期间，接收目标 KV 索引的超时时间（秒） | `300` |
| **`SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL`** | 清理 bootstrap 条目的时间间隔（秒） | `120` |

如果你可以接受更高的平均 TTFT，可以执行 `export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600`（10 分钟）来放宽超时限制。
请注意，这会导致当运行中的 decode 节点失去连接时，prefill 实例需要花费更长时间来清理相关内存资源。

#### Decode Server 配置

| Variable | Description | Default |
|:--------:|:-----------:|:--------:|
| **`SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL`** | 对 prefill bootstrap server 进行健康检查的时间间隔（秒） | `5.0` |
| **`SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE`** | 在将 prefill server 标记为离线之前，允许的连续心跳失败次数 | `2` |
| **`SGLANG_DISAGGREGATION_WAITING_TIMEOUT`** | 请求初始化后，接收 KV Cache 的超时时间（秒） | `300` |

如果你可以接受更高的平均 TTFT，可以执行 `export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600`（10 分钟）来放宽超时限制。

## 使用 GPU Staging Buffer 的异构 TP

当 prefill 和 decode 使用不同的张量并行（TP）规模时（例如 prefill 的 TP=4，而 decode 的 DP attention 使用 TP=1），两侧的 KV Cache 内存布局会不同。此时 **GPU staging buffer** 会在 prefill 侧先将 KV head 切片聚合到一个连续缓冲区中，再执行批量 RDMA 传输，随后在 decode 侧将数据分散写入正确的 KV cache 页中。在高并发场景下，这种方式相比默认的按 token 切片传输方式可带来 **2–5 倍吞吐提升**，并且相较于同构 TP 的基线性能只相差约 5%。

当 prefill 和 decode 使用 **不同 TP 大小**、并且传输后端为 **Mooncake** 时，建议开启 staging buffer。当两端 TP 大小相同时，即使开启了该功能，staging 也会被自动跳过。

> **注意：** staging buffer 面向非 MLA 模型（例如 GQA、MHA）设计。MLA 模型（例如 DeepSeek-V2/V3）**不应**启用该开关。

### 环境变量

| Variable | Description | Default |
|:---------|:------------|:-------:|
| **`SGLANG_DISAGG_STAGING_BUFFER`** | 为异构 TP 的 KV 传输启用 GPU staging buffer | `False` |
| **`SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB`** | Prefill 侧每个 worker 的 staging buffer 大小，单位 MB | `64` |
| **`SGLANG_DISAGG_STAGING_POOL_SIZE_MB`** | Decode 侧环形缓冲池总大小，单位 MB | `4096` |

### 使用示例

```bash
# 在 prefill 和 decode 两侧都设置 staging buffer 环境变量
export SGLANG_DISAGG_STAGING_BUFFER=1
export SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=64
export SGLANG_DISAGG_STAGING_POOL_SIZE_MB=4096

# Prefill with TP=4
python -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --disaggregation-mode prefill \
  --port 30000 \
  --tp 4 \
  --trust-remote-code \
  --disaggregation-ib-device mlx5_1,mlx5_2

# Decode with TP=1 (or DP attention with effective attention TP=1)
python -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --disaggregation-mode decode \
  --port 30001 \
  --tp 4 \
  --dp 4 \
  --enable-dp-attention \
  --trust-remote-code \
  --disaggregation-ib-device mlx5_3,mlx5_4

# Router
python -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://127.0.0.1:30000 \
  --decode http://127.0.0.1:30001 \
  --host 0.0.0.0 --port 8000
```

## NIXL

### 环境要求

通过 pip 安装。

```bash
pip install nixl
```

或者从源码构建。如果你已经安装了 UCX，这种方式可能是必须的。

```bash
git clone https://github.com/ai-dynamo/nixl.git
cd nixl
pip install . --config-settings=setup-args="-Ducx_path=/path/to/ucx"
```

### 使用方式

### Llama 单机部署

```bash
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill \
  --port 30000 \
  --disaggregation-transfer-backend nixl
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode \
  --port 30001 \
  --base-gpu-id 1 \
  --disaggregation-transfer-backend nixl
python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:30000 --decode http://127.0.0.1:30001 --host 0.0.0.0 --port 8000
```

### DeepSeek 多机部署

```bash
# prefill 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend nixl \
  --disaggregation-mode prefill \
  --host ${local_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 0 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8
# prefill 1
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend nixl \
  --disaggregation-mode prefill \
  --host ${local_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 1 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8
# decode 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend nixl \
  --disaggregation-mode decode \
  --host ${local_ip} \
  --port 30001 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 0 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8 \
  --max-running-requests 128
# decode 1
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend nixl \
  --disaggregation-mode decode \
  --host ${local_ip} \
  --port 30001 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 2 \
  --node-rank 1 \
  --tp-size 16 \
  --dp-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --mem-fraction-static 0.8 \
  --max-running-requests 128
```

### 高级配置

#### NIXL 后端选择

默认情况下，NIXL 使用 **UCX** 后端进行 KV Cache 传输。你也可以通过环境变量 `SGLANG_DISAGGREGATION_NIXL_BACKEND`，根据你的基础设施选择不同的 NIXL 插件后端。

示例：`export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC`

**可选后端：** UCX（默认）、LIBFABRIC，或任意已安装的 NIXL 插件。

示例用法：

```bash
export SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend nixl \
  --port 30000
```

## ASCEND

### 使用方式

将 ascend 后端与 [memfabric_hybrid](https://gitcode.com/Ascend/memfabric_hybrid) 配合使用，并设置 `ASCEND_MF_STORE_URL`

```bash
pip install memfabric-hybrid==1.0.0
export ASCEND_MF_STORE_URL="tcp://xxx.xx.xxx.xxx:xxxx"
```

也可以使用 mooncake 后端，更多细节请参考 Mooncake 章节。

```bash
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
```

需要在容器环境中设置 `ASCEND_NPU_PHY_ID`

```bash
export ASCEND_NPU_PHY_ID=xxx
```

### Llama 单机部署

```bash
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill \
  --port 30000 \
  --disaggregation-transfer-backend ascend
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode \
  --port 30001 \
  --base-gpu-id 1 \
  --disaggregation-transfer-backend ascend
python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:30000 --decode http://127.0.0.1:30001 --host 0.0.0.0 --port 8000
```

### DeepSeek 多机部署

```bash
# prefill 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend ascend \
  --disaggregation-mode prefill \
  --host ${local_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 16
# decode 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3-0324 \
  --disaggregation-transfer-backend ascend \
  --disaggregation-mode decode \
  --host ${local_ip} \
  --port 30001 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 16
```