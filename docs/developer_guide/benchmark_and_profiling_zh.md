# Benchmark 与 Profiling

## Benchmark

SGLang 提供了四个不同层级的 benchmark 工具。它们的主要区别如下：

| Tool                       | HTTP Server                                   | Scheduler                               | Use Case                                                                   |
| -------------------------- | --------------------------------------------- | --------------------------------------- | -------------------------------------------------------------------------- |
| `bench_serving`            | Yes（异步 HTTP client，请求运行中的 server）   | Yes（通过 server 间接使用）              | 更接近线上服务的 benchmark，包含 TTFT、TPOT、ITL 等延迟指标                 |
| `bench_one_batch_server`   | Yes（向运行中的 server 发送 HTTP 请求）        | Yes（通过 server 间接使用）              | 单个 batch 的端到端延迟，包含 HTTP 和 scheduler 开销                        |
| `bench_offline_throughput` | No                                            | Yes（进程内直接使用 `Engine`）           | 不包含 HTTP 开销的最大吞吐测量                                             |
| `bench_one_batch`          | No                                            | No（直接调用 `ModelRunner`）             | 单个静态 batch 的 kernel 级延迟 profiling                                  |

默认优先使用 `bench_serving`，除非你有更具体的需求。

**`bench_serving`** 是一个异步 HTTP 压测 client，会以可控速率和可配置并发向运行中的 server 发送请求。它测量更贴近线上服务的指标，包括 time-to-first-token（TTFT）、time-per-output-token（TPOT）、inter-token latency（ITL）和吞吐。为了测量稳态性能，建议设置 `num-prompts >= 5 * max-concurrency`。使用前需要先启动 `sglang.launch_server`。

```bash
python3 -m sglang.bench_serving --backend sglang --max-concurrency 16 --num-prompts 80 --random-input-len 256 --random-output-len 32 --dataset-name random
```

**`bench_one_batch_server`** 会向运行中的 server 发送一个单 batch 请求。因为只有一个 batch，server 不会进入稳态，所以指标会有偏差。使用前需要先启动 `sglang.launch_server`。

```bash
python3 -m sglang.bench_one_batch_server --base-url http://127.0.0.1:30000 --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --batch-size 32 --input-len 256 --output-len 32
```

**`bench_offline_throughput`** 会在进程内直接实例化 `Engine`，不经过 HTTP server，并通过 `engine.generate()` 一次性提交所有请求。batching 和执行由 engine 的 scheduler 处理。这个工具用于测量不含网络开销时的最大可达吞吐。

```bash
python3 -m sglang.bench_offline_throughput --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --num-prompts 10
```

**`bench_one_batch`** 是最低层级的工具。它直接实例化 `ModelRunner`，并在固定静态 batch 上调用 `extend()` / `decode()`，完全绕过 scheduler。prefill 和 decode 阶段会分开运行，便于 profiling，但指标不代表真实线上性能。由于没有动态 batching，它可能在真实 server 能处理的 batch size 下 OOM，因为真实 server 会把 prefill 切成更小的 chunk。这个工具最适合用于分析单个 kernel 的性能。

```bash
python3 -m sglang.bench_one_batch --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --batch-size 32 --input-len 256 --output-len 32
```

## 使用 PyTorch Profiler 进行 Profiling

[PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) 是一个方便的基础工具，可用于查看 kernel 执行时间、调用栈、kernel overlap 和 occupancy。

### 使用 `sglang.bench_serving` profile server

```bash
# 设置 trace 输出路径
export SGLANG_TORCH_PROFILER_DIR=/root/sglang/profile_log

# 启动 server
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct

# 从 client 发送 profiling 请求
python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 10 --sharegpt-output-len 100 --profile
```

对于 `bench_serving --profile`，输出目录会在 client 侧由 `--profile-output-dir` 或 `SGLANG_TORCH_PROFILER_DIR` 决定，默认回退到 `/tmp`，然后通过 `/start_profile` 请求发送给 server。
如果你直接调用 `/start_profile` 且不提供 `output_dir`，server 会使用自己进程中的 `SGLANG_TORCH_PROFILER_DIR`，默认回退到 `/tmp`。

仍然建议在 server 和 client 两侧都设置 `SGLANG_TORCH_PROFILER_DIR`，避免混淆 trace 到底写到了哪里。

更多细节见 [Bench Serving Guide](./bench_serving.md)。

### Profile PD Disaggregation 模式

在 PD disaggregation 模式下，由于 torch profiler 的限制，prefill worker 和 decode worker **必须分开 profile**。`bench_serving` 提供了专门的选项。

#### Profile Prefill Workers

```bash
# 设置 trace 输出路径
export SGLANG_TORCH_PROFILER_DIR=/root/sglang/profile_log

# 启动 prefill 和 decode server（具体 setup 见 PD disaggregation 文档）
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --disaggregation-mode prefill
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --disaggregation-mode decode --port 30001 --base-gpu-id 1

# 启动 router
python -m sglang_router.launch_router --pd-disaggregation --prefill http://127.0.0.1:30000 --decode http://127.0.0.1:30001 --host 0.0.0.0 --port 8000

# 发送 profiling 请求，目标为 prefill workers
python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 10 --sharegpt-output-len 100 --profile --pd-separated --profile-prefill-url http://127.0.0.1:30000
```

#### Profile Decode Workers

```bash
# 发送 profiling 请求，目标为 decode workers
python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 10 --sharegpt-output-len 100 --profile --pd-separated --profile-decode-url http://127.0.0.1:30001
```

#### 重要说明

- `--profile-prefill-url` 和 `--profile-decode-url` **互斥**，不能同时 profile prefill 和 decode。
- 两个选项都支持多个 worker URL，适用于多实例场景：

  ```bash
  # Profile 多个 prefill workers
  python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 10 --profile --pd-separated --profile-prefill-url http://127.0.0.1:30000 http://127.0.0.1:30002

  # Profile 多个 decode workers
  python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 10 --profile --pd-separated --profile-decode-url http://127.0.0.1:30001 http://127.0.0.1:30003
  ```

- 启动所有 worker node 之前，确保都设置了 `SGLANG_TORCH_PROFILER_DIR`。
- PD disaggregation 的 setup 细节见 [PD Disaggregation Guide](../advanced_features/pd_disaggregation.md)。

### 使用 `sglang.bench_offline_throughput` profile server

```bash
export SGLANG_TORCH_PROFILER_DIR=/root/sglang/profile_log

# 使用 bench_one_batch.py profile 一个 batch
# batch size 可通过 --batch 控制
python3 -m sglang.bench_one_batch --model-path meta-llama/Llama-3.1-8B-Instruct --batch 32 --input-len 1024 --output-len 10 --profile

# 使用 bench_offline_throughput.py profile 多个 batch
python -m sglang.bench_offline_throughput --model-path meta-llama/Llama-3.1-8B-Instruct --dataset-name random --num-prompts 10 --profile --mem-frac=0.8
```

### 使用 `sglang.profiler` profile server

当 server 正在运行时，例如正在处理 decoding 请求时，你可以通过向 server 发送 profile 请求来立即启动 live profiling。

可以运行 `python3 -m sglang.profiler`。例如：

```bash
# Terminal 1: 发送 generation 请求
python3 -m sglang.test.send_one

# Terminal 2: 在上面的请求结束前，快速在另一个终端执行下面命令。
# 它会对该请求的若干 decoding batch 生成 profile。
python3 -m sglang.profiler
```

也可以把上述操作合并为一条命令：

```bash
python3 -m sglang.test.send_one --profile
```

### 使用 HTTP API endpoints profile server

SGLang 提供 HTTP API endpoints，用于控制运行中 server 的 profiling。这样可以用程序化方式启动和停止 profiling，适合捕获特定 workload pattern。

#### 使用 `/start_profile` endpoint

`/start_profile` endpoint 会在 server 上启动 profiling。你可以通过以下参数控制 profiling 何时开始，以及持续多久。

**基础用法：**

```bash
# 立即开始 profiling，持续 10 steps
curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "num_steps": 10
  }'
```

**参数：**

- `output_dir`（可选）：profile trace 保存目录。如果不指定，则使用 `SGLANG_TORCH_PROFILER_DIR` 环境变量，默认回退到 `/tmp`。
- `num_steps`（可选）：要 profile 的 step 数。如果不指定，profiling 会一直持续，直到手动调用 `/stop_profile`。
- `start_step`（可选）：从哪个 step 开始 profiling，包含该 step。适合跳过 warmup iterations。
- `activities`（可选）：要 profile 的 activity 列表，例如 `["CPU", "GPU"]`。默认是 `["CPU", "GPU"]`。
- `merge_profiles`（可选）：是否合并分布式 trace。默认是 `false`。

**关于 step range：** profiling 会从 `start_step` 开始，包含该 step，并持续 `num_steps` 次迭代。例如 `start_step=3` 且 `num_steps=10` 时，会捕获 step 3、4、5、6、7、8、9、10、11、12，共 10 个 steps。

**使用 `start_step` 的高级用法：**

```bash
# 等待 5 steps（warmup），然后 profile 10 steps
curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "output_dir": "/tmp/profiles",
    "start_step": 5,
    "num_steps": 10,
    "activities": ["CPU", "GPU"]
  }'
```

**持续 profiling（手动停止）：**

```bash
# 不指定 num_steps，开始持续 profiling；之后必须手动调用 /stop_profile
curl -X POST http://127.0.0.1:30000/start_profile
```

#### 使用 `/stop_profile` endpoint

`/stop_profile` endpoint 会停止正在进行的 profiling session，并保存 trace 文件。

```bash
# 停止 profiling 并保存 traces
curl -X POST http://127.0.0.1:30000/stop_profile
```

只有在启动 profiling 时没有指定 `num_steps` 的情况下才需要手动调用它。如果指定了 `num_steps`，profiling 会在达到对应 step 数后自动停止。

#### 示例 workflow

```bash
# Terminal 1: 启动 server
export SGLANG_TORCH_PROFILER_DIR=/tmp/profiles
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct

# Terminal 2: 启动持续 profiling
curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "start_step": 3
  }'

# Terminal 3: 发送请求产生负载
python -m sglang.bench_serving --backend sglang --num-prompts 100

# Terminal 2: 结束后停止 profiling
curl -X POST http://127.0.0.1:30000/stop_profile
```

### 分布式 Trace 的 Profiler Trace Merger

SGLang 现在支持在多种并行方式（TP、DP、PP、EP）的分布式设置中自动合并 profiling traces。这个功能对分析分布式运行中的跨 rank 性能很有用。

#### 多节点 Profiling 与共享存储注意事项

单节点 profiler 输出合并是完全支持的。当 profiling 跨多个节点的分布式环境时，输出目录应位于所有节点都能访问的共享存储上，例如 NFS 或 Lustre，这样才能合并 trace 文件。

如果多节点之间没有可访问的共享存储，目前 profiling 期间不直接支持自动合并 trace 文件。

#### HTTP API 用法

```bash
# 启动 profiling，并启用自动 trace 合并
curl -X POST <BASE_URL>/start_profile \
  -H "Content-Type: application/json" \
  -d '{
    "output_dir": "/tmp/profiles", # profile traces 的存储目录
    "num_steps": 10,
    "activities": ["CPU", "GPU"],
    "merge_profiles": true # 可选参数，是否合并 profile traces，默认 False
  }'
```

#### 命令行用法

```bash
# 启动 profiling 并开启 merge
python -m sglang.profiler \
  --num-steps 10 \
  --cpu \
  --gpu \
  --output-dir /tmp/profiles \
  --merge-profiles # 可选参数，是否合并 profile traces，默认 False
```

#### 输出文件

profile merger 会生成：

- 单个 rank 的 trace 文件：`{profile_id}-TP-{tp}-DP-{dp}-PP-{pp}-EP-{ep}.trace.json.gz`
- 合并后的 trace 文件：`merged-{profile_id}.trace.json.gz`

### 可能遇到的 PyTorch bug

如果你遇到下面的错误，例如使用 qwen 2.5 VL 时：

```bash
RuntimeError: !stack.empty() INTERNAL ASSERT FAILED at "/pytorch/torch/csrc/autograd/profiler_python.cpp":983, please report a bug to PyTorch. Python replay stack is empty.
```

这大概率是 PyTorch bug，相关问题见 [Bug: vLLM Profiler](https://github.com/vllm-project/vllm/issues/18240) 和 [Bug: torch.profiler.profile](https://github.com/pytorch/pytorch/issues/101632)。一种 workaround 是通过环境变量关闭 `with_stack`：

```bash
export SGLANG_PROFILE_WITH_STACK=False
python -m sglang.bench_offline_throughput --model-path meta-llama/Llama-3.1-8B-Instruct --dataset-name random --num-prompts 10 --profile --mem-frac=0.8
```

### 查看 traces

Trace 文件可以通过以下方式加载和可视化：

1. [Perfetto UI](https://ui.perfetto.dev/)（任意浏览器）
2. `chrome://tracing`（仅 Chrome 浏览器）

如果 trace 文件太大导致浏览器打不开，可以通过控制 prompt 数量和输出长度，在 client 侧生成较小的 trace 文件（小于 100MB）。例如，在 profile server 时：

```bash
python -m sglang.bench_serving --backend sglang --model meta-llama/Llama-3.1-8B-Instruct --num-prompts 2 --sharegpt-output-len 100 --profile
```

这个命令用 `--num-prompts` 把 prompt 数量设为 2，并用 `--sharegpt-output-len` 把输出序列长度限制为 100，从而生成较小的 trace 文件，方便浏览器打开。

另外，如果你想在 Trace 中从 CUDA kernel 定位到 SGLang Python 源码，需要在启动服务时关闭 CUDA Graph。可以在启动服务命令中加上 `--disable-cuda-graph`。

## 使用 Nsight 进行 Profiling

[Nsight Systems](https://docs.nvidia.com/nsight-systems/) 是更高级的 profiling 工具，可以暴露更多细节，例如 register 和 shared memory 使用情况、带注解的代码区域，以及底层 CUDA API 和事件。

1. 前置条件：

   使用 apt 安装，或者在 [NVIDIA Docker container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch/tags) 或 [SGLang Docker container](https://github.com/sgl-project/sglang/tree/main/docker) 中运行。

   ```bash
   # 安装 nsys
   # https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html
   apt update
   apt install -y --no-install-recommends gnupg
   echo "deb http://developer.download.nvidia.com/devtools/repos/ubuntu$(source /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture) /" | tee /etc/apt/sources.list.d/nvidia-devtools.list
   apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub
   apt update
   apt install nsight-systems-cli
   ```

2. Profile 单个 batch：

   ```bash
   nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node python3 -m sglang.bench_one_batch --model meta-llama/Meta-Llama-3-8B --batch-size 64 --input-len 512
   ```

3. Profile server，例如：

   ```bash
   # 启动 server，根据需要设置 delay 和 duration
   # duration 用完后，server 会被 nsys kill

   nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node -o sglang.out --delay 60 --duration 70 python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --disable-radix-cache

   # client
   python3 -m sglang.bench_serving --backend sglang --num-prompts 1000 --dataset-name random --random-input 1024 --random-output 512
   ```

   实践中建议把 `--duration` 设置得大一些。当你想停止 profiling 时，先运行：

   ```bash
   nsys sessions list
   ```

   获取形如 `profile-XXXXX` 的 session id，然后运行：

   ```bash
   nsys stop --session=profile-XXXXX
   ```

   这样可以手动停止 profiler，并立即生成 `nsys-rep` 文件。

4. 使用 NVTX 标注代码区域，例如查看某段代码的执行时间。

   ```bash
   # 安装 nvtx
   pip install nvtx
   ```

   ```python
   # code snippets
   import nvtx
   with nvtx.annotate("description", color="color"):
       # some critical code
   ```

### 使用 Nsight Systems 做 Layer-wise NVTX Profiling

SGLang 内置了 layer-wise NVTX annotations，可以和 CUDA Profiler 结合，在 Nsight Systems 中做更细粒度的逐层 profiling。这对定位 layer 级瓶颈特别有用。

#### 将 `--enable-layerwise-nvtx-marker` 与 Nsight Systems 和 `/start_profile` 一起使用

`--enable-layerwise-nvtx-marker` 会自动给模型的每一层添加 NVTX marker。和 Nsight Systems profiling 结合时，可以看到更详细的逐层性能信息。

**方法 1：通过 `/start_profile` 使用 CUDA_PROFILER（适合程序化控制）**

这个方法允许你在 Nsight Systems 运行时，通过 HTTP API 精确控制 profiling 的开始和结束。

1. 在 Nsight Systems 下启动 server，并开启 layer-wise NVTX：

   ```bash
   # Terminal 1: 使用 nsys 启动 server，并设置 capture-range
   nsys profile --trace-fork-before-exec=true \
     --cuda-graph-trace=node \
     --capture-range=cudaProfilerApi \
     --capture-range-end=stop \
     -o layerwise_profile \
     python -m sglang.launch_server \
       --model-path meta-llama/Llama-3.1-8B-Instruct \
       --enable-layerwise-nvtx-marker \
       --disable-cuda-graph
   ```

   注意：对于被 CUDA graph 捕获的 kernel launch，不会发出 NVTX marker。使用 `--disable-cuda-graph` 可以确保所有 layer-wise NVTX markers 都出现在 trace 中。

2. 在另一个终端中，通过 `/start_profile` 和 `CUDA_PROFILER` activity 控制 profiling：

   ```bash
   # Terminal 2: 等 server ready 后，启动 CUDA profiling
   # warmup 3 steps 后，profile 10 steps
   curl -X POST http://127.0.0.1:30000/start_profile \
     -H "Content-Type: application/json" \
     -d '{
       "start_step": 3,
       "num_steps": 10,
       "activities": ["CUDA_PROFILER"]
     }'
   ```

3. 发送请求产生负载：

   ```bash
   # Terminal 3: 生成 workload
   python -m sglang.bench_serving --backend sglang --num-prompts 100
   ```

4. 由于指定了 `num_steps: 10`，profiling 会在 10 steps 后自动停止。如果没有指定 `num_steps`，需要手动停止：

   ```bash
   # Terminal 2: 仅在未指定 num_steps 时需要
   curl -X POST http://127.0.0.1:30000/stop_profile
   ```

`--capture-range=cudaProfilerApi` 会告诉 Nsight Systems 只捕获 `cudaProfilerStart()` 和 `cudaProfilerStop()` 之间的数据。这两个调用由 `/start_profile` 和 `/stop_profile` 触发，可以减少 overhead 和文件大小。`start_step` 参数用于跳过前 3 个 steps，避免捕获 warmup 开销。

**方法 2：不使用 `/start_profile` API 的简单方式**

如果你不需要精细控制 profiling 的开始和结束，可以用更简单的方式，让 Nsight Systems 捕获整个 workload：

```bash
# Terminal 1: 启动带 layer-wise NVTX 的 server
# 注意：--disable-cuda-graph 确保所有 NVTX markers 都会发出
python -m sglang.launch_server \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --enable-layerwise-nvtx-marker \
  --disable-cuda-graph

# Terminal 2: profile benchmarking client
nsys profile --trace-fork-before-exec=true \
  --cuda-graph-trace=node \
  -o layerwise_profile \
  python -m sglang.bench_serving --backend sglang --num-prompts 10
```

这个方式会 profile 整个 client 执行过程，包括所有 server 交互。layer-wise NVTX markers 会出现在 Nsight Systems timeline 中。

**查看 profiling 结果：**

用 Nsight Systems 打开生成的 `.qdrep` 文件：

```bash
nsys-ui layerwise_profile.qdrep
```

在 Nsight Systems GUI 中，你会看到：

- **NVTX ranges**：每一层都会显示为 timeline 上的一个带标签 range，marker metadata 中有详细信息。
- **CUDA kernels**：所有 GPU kernels 会和 layer annotations 一起显示。
- **Layer hierarchy**：完整 module path，例如 `meta-llama/Meta-Llama-3.1-8B-Instruct.model.layers.0.self_attn.qkv_proj`，用于定位具体 layer。前缀使用 `--model-path` 的完整 model path。
- **Tensor shapes**：NVTX marker data 中包含 input/output 维度和 parameter shape。

**Layer-wise NVTX profiling 的好处：**

- **细粒度可见性**：明确看到哪些 layer 最耗时。
- **内存跟踪**：定位大内存分配的 layer。
- **瓶颈识别**：快速找到低效操作。
- **通信开销**：在多 GPU 设置中，观察逐层通信成本。
- **开发调试**：验证模型结构改动是否带来预期性能影响。

## 其他 Tips

1. 你可以只提供 `config.json`，使用 dummy weights benchmark 一个模型。这适合在没有训练权重的情况下快速测试模型变体。做法是在上述命令中加入 `--load-format dummy`，然后 checkpoint 目录下只需要有正确的 `config.json`。
2. 可以通过 `--json-model-override-args` 使用修改后的 config 做 benchmark，例如减少 layer 数。下面这个例子 benchmark 一个只有 2 层和 2 个 KV heads 的模型：

   ```bash
   python -m sglang.bench_one_batch --model-path meta-llama/Meta-Llama-3.1-8B-Instruct --batch 32 --input-len 256 --output-len 32 --load-format dummy --json-model-override-args '{"num_hidden_layers": 1, "num_key_value_heads": 1}'
   ```

3. 可以使用 `--python-backtrace=cuda` 查看所有 CUDA kernels 的 Python call stack，类似 PyTorch Profiler。（注意：这可能导致基于 CUDA event 的 kernel runtime 计时不准确。）
4. 更多参数见 [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。
