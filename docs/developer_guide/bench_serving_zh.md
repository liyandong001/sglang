# Bench Serving 指南（中文解读版）

这份文档是对 `python -m sglang.bench_serving` 的中文说明和通俗解释。

如果你刚开始接触 SGLang 的压测，可以先记住一句话：

- `bench_serving` 就是一个**压测客户端**
- 你的模型服务先启动起来
- 然后用它持续往服务发请求
- 最后统计吞吐、延迟、TTFT、ITL 等指标

它非常适合做：

- 在线服务压测
- 不同部署方案对比
- 参数调优前后的效果验证
- `PD 分离` 和普通一体化部署的性能对比

---

## 它到底是干什么的

`bench_serving` 会自动帮你做下面这些事：

- 生成请求，或者读取数据集来构造请求
- 按照你指定的速率和并发，把请求发给服务
- 统计每个请求的耗时和 token 生成速度
- 输出整体吞吐、延迟分位数和其他指标
- 可选把结果写成 `jsonl` 文件，方便后续分析

你可以把它理解成：

> “一个专门给大模型在线服务做压测的客户端工具。”

---

## 它压测的是谁

它压测的是**已经启动好的推理服务**，不是直接在本地调用模型。

也就是说，正确的使用顺序是：

1. 先启动 SGLang 服务
2. 确认服务可访问
3. 再运行 `bench_serving` 发压

例如，先启动服务：

```bash
python3 -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct
```

再开始压测：

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --num-prompts 1000 \
  --model meta-llama/Llama-3.1-8B-Instruct
```

---

## 支持哪些后端

它支持多种接口形式，不只是 SGLang 自己。

### 常见后端类型

- `sglang` / `sglang-native`
  - 请求走 `POST /generate`
  - 适合 SGLang 原生接口

- `sglang-oai`
- `vllm`
- `lmdeploy`
  - 请求走 `POST /v1/completions`
  - 适合 OpenAI 兼容的 completions 接口

- `sglang-oai-chat`
- `vllm-chat`
- `lmdeploy-chat`
  - 请求走 `POST /v1/chat/completions`
  - 适合 OpenAI 兼容的 chat 接口

- `trt`
  - TensorRT-LLM 的流式接口

简单理解：

- 如果你压的是 **SGLang 原生 `/generate`**，优先用 `--backend sglang`
- 如果你压的是 **OpenAI 风格接口**，就选对应的 `*-chat` 或普通 completions backend

---

## 最常见的几个参数，先学这几个就够用了

如果你先只想上手，最需要理解的是下面这些参数。

### 1. `--backend`
表示你要用什么协议去访问服务。

例如：

```bash
--backend sglang
```

意思是：把目标当成 SGLang 原生服务来压。

### 2. `--host` / `--port`
表示压测目标地址。

例如：

```bash
--host 127.0.0.1 --port 30000
```

### 3. `--base-url`
如果你的服务本来就是完整 URL，而不是简单的 host + port，可以直接传这个。

例如：

```bash
--base-url http://127.0.0.1:8000
```

通常：

- 原生 SGLang 常见写法是 `--host` + `--port`
- OpenAI 兼容接口常见写法是 `--base-url`

### 4. `--model`
告诉压测工具当前服务对应的模型名。

有些 OpenAI 兼容后端能自动从 `/v1/models` 里查到模型 ID，这种情况下可以不写；但为了稳妥，**建议显式写上**。

### 5. `--num-prompts`
要发多少个请求。

例如：

```bash
--num-prompts 1000
```

意思是：一共压 1000 个请求。

### 6. `--request-rate`
每秒发多少个请求。

例如：

```bash
--request-rate 16
```

意思是：平均每秒发 16 个请求。

特殊值：

- `inf`：一次性尽快全发出去，属于“猛灌型”压测

### 7. `--max-concurrency`
最大并发数，也就是同时允许多少个请求在飞。

例如：

```bash
--max-concurrency 64
```

意思是：最多同时挂 64 个请求。

这个参数非常重要，因为它直接影响：

- 服务是否进入稳定高负载状态
- 吞吐能不能打满
- 延迟是否变差

### 8. `--dataset-name`
决定请求数据怎么构造。

最常用：

- `sharegpt`
- `random`
- `generated-shared-prefix`

### 9. `--random-input-len` / `--random-output-len`
当你使用 `random` 数据集时，这两个参数非常关键：

- `--random-input-len`：输入 token 长度
- `--random-output-len`：输出 token 长度

例如：

```bash
--random-input-len 4096 --random-output-len 256
```

表示：

- 每个请求大约 4096 输入 token
- 生成大约 256 输出 token

这两个参数直接决定你测的是：

- 短输入短输出
- 长输入短输出
- 长输入长输出

而这恰恰决定了不同部署方案的性能特点。

---

## 什么是“数据集”

这里的“数据集”不一定是你真的拿了一份训练数据。

它更像是：

> “压测请求长什么样”

### `sharegpt`
默认数据集。

特点：

- 更接近真实对话请求
- 有上下文、有问答结构
- 更适合模拟聊天类服务

如果不指定本地文件，它会自动下载和缓存对应数据。

常见附加参数：

- `--sharegpt-context-len`
- `--sharegpt-output-len`
- `--dataset-path`

### `random`
随机长度、随机内容的文本请求。

特点：

- 最适合做“可控的基准测试”
- 输入输出长度容易控制
- 非常适合做部署方案对比

如果你的目标是：

- 比较一体化部署 vs PD 分离
- 比较不同并发
- 比较不同资源配比

我通常会建议**优先从 `random` 开始**。

### `generated-shared-prefix`
这类数据会构造很多“共享长前缀”的请求。

适合看：

- 前缀共享场景
- cache 利用情况
- 一些特定调度策略的表现

### `image` / `mmmu`
多模态场景用。

如果你当前目标只是压 LLM 文本服务，可以先忽略。

---

## 压测时最重要的三个概念

很多人第一次压测时容易把这几个概念混在一起。

### 1. 吞吐（Throughput）
吞吐就是单位时间处理了多少请求、多少 token。

常见指标：

- Request throughput：每秒处理多少请求
- Output token throughput：每秒生成多少输出 token
- Total token throughput：每秒处理多少总 token

### 2. 延迟（Latency）
延迟就是用户等了多久。

常见指标：

- End-to-End Latency：整个请求总耗时
- TTFT：第一个 token 出来的时间
- ITL：后续 token 之间的间隔

### 3. 并发（Concurrency）
并发不是“每秒多少请求”，而是**同一时刻同时在处理多少请求**。

很多时候：

- `request-rate` 决定你“灌流量有多快”
- `max-concurrency` 决定你“同时压住服务多少请求”

这两个参数要配合起来理解。

---

## 这些指标是什么意思

压测输出里你最该看的是下面这些。

### Request throughput
每秒完成多少个请求。

如果你做服务容量评估，这个值非常直观。

### Input token throughput
每秒处理多少输入 token。

输入很长时，这个值比较有参考价值。

### Output token throughput
每秒生成多少输出 token。

如果你关心生成能力，这个值很关键。

### End-to-End Latency
单个请求从发出到结束的总耗时。

这个最接近用户体感。

### TTFT
Time To First Token，首 token 延迟。

这通常是聊天产品里非常重要的指标。

如果 TTFT 很高，用户会感觉“模型反应慢”。

### ITL
Inter-Token Latency，token 与 token 之间的间隔。

这个指标越低，说明流式生成越顺滑。

### TPOT
首 token 之后，平均每个 token 的处理时间。

它可以帮助你看 decode 阶段的效率。

---

## 为什么做 PD 分离时要特别关注 TTFT 和 ITL

如果你在研究 `PD 分离`，建议重点盯住：

- `TTFT`
- `ITL`
- `TPOT`
- `p99 latency`
- `output throughput`

原因很简单：

- `Prefill` 更偏重输入处理
- `Decode` 更偏重持续生成
- PD 分离就是把这两部分拆开，让它们彼此少干扰

所以在一些场景下，你会看到：

- **TTFT 更稳**
- **Decode 更流畅**
- **高并发下尾延迟更好**

但也不是所有场景都会提升。

例如：

- 输入很短
- 请求量不高
- 网络和转发额外开销明显

这些情况下，PD 不一定占优。

---

## 最适合新手上手的几个命令

## 场景 1：最基础的 SGLang 原生压测

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 256 \
  --num-prompts 500
```

适合：

- 先验证压测链路通不通
- 先确认服务是不是正常

## 场景 2：更像正式测试的并发压测

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 256 \
  --num-prompts 1000 \
  --max-concurrency 64 \
  --output-file results_4k_256.jsonl
```

适合：

- 比较不同部署方式
- 比较不同参数配置

## 场景 3：限制请求速率

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 256 \
  --num-prompts 1000 \
  --request-rate 16 \
  --max-concurrency 64
```

适合：

- 模拟“平均每秒来多少请求”的线上流量风格

---

## `request-rate` 和 `max-concurrency` 怎么理解

这是最容易困惑的地方，我用更直白的话解释一下。

### 只设 `request-rate`
表示“我平均每秒发多少请求”。

但如果服务处理不过来，请求会堆起来。

### 只设 `max-concurrency`
表示“我最多同时压多少请求”。

如果你不限制 `request-rate`，可能会一下子把请求全部灌进去。

### 两个一起设
这是最常见的正式压测方式。

例如：

```bash
--request-rate 32 --max-concurrency 128
```

意思是：

- 平均每秒来 32 个请求
- 但同时在飞的请求最多不超过 128 个

你可以把它理解成：

- `request-rate` 决定“来客速度”
- `max-concurrency` 决定“店里最多同时塞多少人”

---

## `output-file` 有什么用

压测结果除了打印到终端，还可以保存下来。

例如：

```bash
--output-file result.jsonl
```

这样每跑一次，就会往文件里追加一条 JSON 记录。

这对下面这些场景很有用：

- 对比不同配置
- 后处理做表格
- 画图
- 留档复盘

如果再加上：

```bash
--output-details
```

还会额外保存：

- 每个请求的 TTFT
- 每个请求的 ITL
- 输入输出长度
- 生成文本
- 错误信息

如果你后面想认真分析 `PD`，这个参数很值得开。

---

## `--disable-stream` 是什么

默认很多场景会按流式来测，也就是 token 一边生成一边返回。

如果你加上：

```bash
--disable-stream
```

表示改成非流式。

这时：

- TTFT 的意义会弱很多
- 更像“整个请求完成之后一次性拿结果”

如果你要研究聊天产品体验，**一般更建议保留流式**。

---

## `--warmup-requests` 为什么重要

首次请求往往会受到这些因素影响：

- 模型刚加载后的初始化
- CUDA graph / cache 预热
- 某些运行时初始化开销

所以正式压测前，一般会先做热身。

例如：

```bash
--warmup-requests 5
```

表示先跑 5 个热身请求，再开始正式统计。

这个做法会让结果更稳定。

---

## 如果我要对比一体化部署和 PD 分离，应该怎么压

如果你的目标是：

> “看 PD 分离是不是比普通部署更快、更稳。”

建议你这样做。

### 第一步：先保证两边尽量公平

要尽量保持一致：

- 同一个模型
- 同样的量化方式
- 同样总 GPU 数
- 同样输入输出长度
- 同样 `num-prompts`
- 同样 `request-rate`
- 同样 `max-concurrency`
- 同样采样参数

不然最后很难判断收益到底来自哪里。

### 第二步：优先测这些场景

我建议先测：

- 长输入、短输出：如 `4096 / 128`
- 长输入、中输出：如 `4096 / 512`
- 超长输入、短输出：如 `8192 / 128`

因为 PD 分离的价值，通常更容易在**长输入场景**里体现。

### 第三步：重点看这些指标

- `TTFT mean / p99`
- `End-to-End Latency mean / p99`
- `ITL`
- `TPOT`
- `Output token throughput`
- 错误率

### 第四步：至少做两类压力方式

- 提升并发：`1, 4, 8, 16, 32, 64, 128`
- 提升速率：`1, 2, 4, 8, 16, 32`

这样你才能看出：

- 哪一边更早进入瓶颈
- 哪一边高压下退化更严重
- 哪一边尾延迟更稳定

---

## 一个适合 PD 对比的例子

### 普通一体化服务

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model your-model \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 256 \
  --num-prompts 1000 \
  --max-concurrency 64 \
  --output-file baseline_4k_256.jsonl \
  --output-details
```

### PD router 服务

如果你的 PD 对外地址是 router，比如 `http://127.0.0.1:8000`，就把目标切到 router，用同样的压测参数再跑一遍。

核心原则只有一句：

> **除了部署形态不同，其他参数尽量一致。**

---

## Fake Prefill 是干什么的

文档里还有一个对 PD 很有意思的功能：`--fake-prefill`。

它适合做：

- 只研究 decode 侧性能
- 暂时绕过真实 prefill / KV 传输
- 看 decode 自身的极限能力

大致流程是：

1. 把 decode 服务启动成 fake transfer backend
2. 压测时加 `--fake-prefill`
3. 让 decode 侧自己伪造前置数据

这样你就能回答一个问题：

> “现在慢，到底是 decode 本身慢，还是 prefill / 传输链路拖了后腿？”

这是做定位时很有用的技巧。

---

## 常见问题，给你说人话版

### 1. 为什么全失败了
优先检查：

- `--backend` 选对没
- 地址和端口对不对
- 模型名对不对
- 服务到底有没有起来
- 鉴权是不是没配

### 2. 为什么吞吐这么低
常见原因：

- `request-rate` 太低
- `max-concurrency` 太小
- 服务端批处理能力没打开
- 输入输出长度跟你想的不一样
- 你在测非流式，但期待流式表现

### 3. 为什么 token 数看着不对
随机文本和 tokenizer 的组合有时会显得不太自然，尤其是 gibberish 内容。

如果你想更贴近真实效果：

- 用 instruct/chat 模型
- 尽量带 chat template
- 或直接用更真实的数据集

---

## 新手建议：先这样学

如果你是第一次上手，我建议按照这个顺序学习：

### 第 1 步：先跑通
先用一个最简单的 `random` 压测，把命令跑通。

### 第 2 步：理解 4 个核心参数
重点理解：

- `--dataset-name`
- `--random-input-len`
- `--random-output-len`
- `--max-concurrency`

### 第 3 步：开始保存结果
加上：

```bash
--output-file xxx.jsonl --output-details
```

### 第 4 步：再做部署方案对比
比如：

- baseline
- PD 分离
- 不同 TP/DP 配比
- 不同 batch / 调度参数

---

## 一句话总结

如果你只想先记住最核心的内容，可以记下面这几句：

- `bench_serving` 是 **SGLang 的在线压测工具**
- 它压的是**已经启动的服务**
- `random + 可控长度 + 并发/速率控制` 最适合做基准对比
- 做 `PD 分离` 对比时，重点看 **TTFT、ITL、TPOT、尾延迟、吞吐**
- 正式测试时，最好保存 `jsonl` 结果，方便后续复盘

---

## 一个你可以直接照抄的入门命令

```bash
python3 -m sglang.bench_serving \
  --backend sglang \
  --host 127.0.0.1 --port 30000 \
  --model your-model \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 256 \
  --num-prompts 1000 \
  --max-concurrency 64 \
  --warmup-requests 5 \
  --output-file bench_result.jsonl \
  --output-details
```

如果这个命令你已经能读懂、能跑通，那你就已经可以开始做第一轮正式压测了。

---

## 相关阅读

原始英文文档：

- [bench_serving.md](./bench_serving.md)

如果你接下来要研究 `PD 分离`，建议再继续看：

- `docs/advanced_features/pd_disaggregation.md`
- `docs/developer_guide/benchmark_and_profiling.md`
