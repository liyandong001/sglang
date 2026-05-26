# 企微推理平台方案

日期: 2026-05-08

适用范围: H20 / P800；SGLang / vLLM；Regular、PD 分离；太极 GPU 容器 + WWKE CPU 容器；Prometheus 监控与前端 Profile。

## 1. 目标与边界

企微需要建设一套内部推理平台，统一承载 H20/P800 上的 SGLang 和 vLLM 服务，对业务方提供稳定的 OpenAI-compatible 访问入口。当前难点是 GPU 资源只能通过太极创建容器，无法直接使用完整 K8s 能力；同时 PD 分离需要串联 prefill、decode、router、监控和 Profile 多个组件。

本方案把太极作为 GPU 容器运行时，把 WWKE 作为 CPU 常驻服务和域名入口运行时。平台控制器负责创建资源、发现 endpoint、写入 Endpoint Store、注册 SMG Router，并把 Regular、PD 分离、监控、Profile 和扩缩容流程统一到同一套平台模型里。

目标是先打通 H20/P800 Regular 推理闭环，在 H20 上打通 SGLang PD 分离，并让所有业务流量统一走平台级域名和 Router。推理服务部署不是单纯把模型拉起来，而是一个覆盖部署形态、cache 命中、算子效率、调度策略、硬件利用率和请求延迟的全链路优化过程；因此平台需要内置 Prometheus 监控和 Profile 能力，用来持续发现瓶颈、验证优化效果，并把 trace 统一落到 WWFS 后通过 Profile API 下载分析。

## 2. 总体架构

![基于太极 Task API 的推理平台总体架构](assets/taiji_overall_architecture_v3.jpg)

核心思想:

- 一个部署由一组太极 GPU Task 和 WWKE CPU 容器组成。
- 普通推理通常是一个 `regular` Task。
- PD 分离通常是两个太极 GPU Task 加一个 WWKE CPU 容器: `prefill`、`decode`、`router`。
- 每个 Task 内部如果是多机，就由容器入口流程基于 `NODE_IP_LIST` 和免密 SSH 拉起每台机器上的 SGLang rank。
- 平台控制器保存 deployment 期望状态，创建太极/WWKE 资源，发现 worker endpoint，写入 Endpoint Store，并把 ready/draining/offline worker 注册或摘除到 SMG 多副本；独立 Prometheus Service 主要抓 SMG metrics，Profile API 从 Endpoint Store 找到目标并把 trace 写入和索引到 WWFS。
- 业务方只访问 WWKE 侧域名，不访问 Router IP 或太极 worker IP；域名后面挂 Router 多副本。

## 3. 资源与引擎适配

### 3.1 资源类型

| 资源 | 创建入口 | 用途 | 说明 |
| --- | --- | --- | --- |
| H20 GPU 容器 | 太极 `TASK_CREATE` / 扩缩容接口 | SGLang、vLLM、SGLang PD 的 prefill/decode | 使用我们可控的 SGLang/vLLM 镜像，优先承载 PD 和多机多卡。 |
| P800 GPU 容器 | 太极 `TASK_CREATE` / 扩缩容接口 | SGLang/vLLM 普通推理 | P800 暂用百度提供镜像，先支持 regular worker，通过 Router 对外服务，PD 分离暂不作为首期目标。 |
| CPU 常驻容器 | WWKE 接口 | SMG/Router、平台控制器、Endpoint Store、Prometheus Service、Profile API、前端 | 这些组件不需要 GPU，应该从太极 GPU 资源里拆出来，避免浪费卡。 |
| 域名入口 | WWKE K8s Service/Ingress/域名映射 | 对业务方暴露稳定 OpenAI-compatible base URL | 域名后端挂 Router 多副本，Router IP 不直接暴露给业务方。 |

### 3.2 引擎与部署形态

| 引擎 | H20 regular | H20 PD | P800 regular | P800 PD |
| --- | --- | --- | --- | --- |
| SGLang | 支持 | 首期重点支持 | 支持，依赖百度镜像适配 | 暂不承诺，等镜像和 RDMA/传输能力验证。 |
| vLLM | 支持 | 后续实验 | 支持，依赖百度镜像适配 | 暂不承诺。 |

## 4. 访问模式

SGLang 和 vLLM 对业务方统一使用 Router 接入。外部调用方拿到的是一个稳定域名，并在 OpenAI 请求的 `model` 字段里填写平台约定的模型名称，不感知 Router IP、worker IP、太极 Task IP。

### 4.1 统一域名入口

WWKE CPU 侧有 K8s 权限，可以为 Router 服务创建 Service/Ingress/域名映射。推荐所有模型都按下面链路暴露:

```text
业务方 / OpenAI Client
  -> https://llm-infer.ww.com/v1
  -> WWKE 域名入口 / Service / Ingress
  -> Router 多副本
  -> SGLang 或 vLLM worker
```

域名只做平台级入口。业务方只拿这一条稳定 base URL:

```text
https://llm-infer.ww.com/v1
```

业务方不直接访问 Router IP、worker IP 或太极 Task IP。平台级域名下，Router 支持多模型路由。业务请求里的 OpenAI `model` 字段不直接等于某个 worker 地址，而是先映射到平台维护的 `model 名称 -> deployment` 路由表，再由 Router 按该 deployment 的 worker pool 转发请求。这样同一个 Router Service 可以同时承载 H20 regular、H20 PD、P800 regular、SGLang 和 vLLM 服务；统一域名也便于集中做鉴权、限流和审计。

业务方调用示例:

```bash
curl -X POST "https://llm-infer.ww.com/v1/chat/completions" \
  -H "Authorization: Bearer ${LLM_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen35b-h20-pd",
    "messages": [
      {"role": "user", "content": "解释一下 PD 分离推理的收益"}
    ],
    "temperature": 0.2,
    "max_tokens": 512
  }'
```

| 请求中的 `model` | deployment | 运行时 | 路由模式 | worker pool |
| --- | --- | --- | --- | --- |
| `qwen35b-h20` | `qwen35b-h20-regular-001` | SGLang / H20 | regular | regular workers |
| `qwen35b-h20-pd` | `qwen35b-h20-pd-001` | SGLang / H20 | PD | prefill workers + decode workers |
| `qwen7b-p800` | `qwen7b-p800-regular-001` | vLLM 或 SGLang / P800 | regular | regular workers |

### 4.2 Router 接入

Router 运行在 WWKE CPU 容器里，推荐以多副本方式挂在同一个 WWKE Service/Ingress 后面。每个 Router 副本都是在线接流副本，外部请求由 WWKE Service/Ingress 做健康检查和负载均衡；平台控制器把同一组 ready worker 注册到每个 Router 副本，保证任意副本都能独立完成 `model` 名称路由和请求转发。所有 regular 和 PD 流量都经过 Router:

![Router 接入与多模型路由](assets/taiji_router_access.jpg)

- SGLang regular DP: 默认走 SGLang Model Gateway，简称 SMG。
- vLLM regular DP: 对业务方同样走 Router；首期优先把 vLLM OpenAI-compatible endpoint 作为 SMG regular backend 接入，如果 P800 百度镜像或 vLLM 版本存在协议/指标差异，再由平台兼容 Router adapter 适配。
- SGLang PD: 默认走 SMG 的 PD routing 能力，负责串联 prefill 和 decode endpoint。
- 多模型路由: Router 根据 OpenAI `model` 字段选择对应 deployment 和 worker pool。

Regular 链路:

```text
Client -> WWKE Domain -> Router Service -> Router Pod -> SGLang/vLLM Workers on Taiji
```

PD 链路:

```text
Client -> WWKE Domain -> Router Service -> PD Router Pod -> Prefill Task + Decode Task on Taiji
```

Router 多副本时，域名入口负责 Router 副本健康检查和负载均衡。对于会话型或 prefix-cache 命中收益明显的流量，入口可以按 `model + tenant + session_id` 做 sticky/hash，让同一会话尽量落到同一个 Router 副本。

### 4.3 SMG 能力说明

SMG 是 SGLang 官方的模型网关能力，原来更偏 DP Router，现在已经覆盖 regular routing、PD routing、worker 管理和观测。平台在 SGLang 场景下不自研路由器，直接使用 SMG。SMG 深度适配 SGLang worker，同时也可以转发 OpenAI-compatible backend，因此 vLLM regular 服务也可以优先挂到 SMG 后面统一暴露。

SMG 在本方案中承担:

- OpenAI-compatible 请求转发。
- 多模型 `model` 字段路由，一个 Router Service 可以承载多个 deployment。
- regular worker、prefill worker、decode worker 的管理。
- `/workers` 注册、查询、更新和删除。
- worker health check、readiness、load tracking。
- cache-aware、power-of-two、round-robin 等路由策略。
- PD prefill/decode 路由。
- `/metrics`、`/engine_metrics`、`/get_loads`、`/server_info` 等观测接口。

需要注意的是，SMG 多副本之间的 worker registry 不是天然共享的。平台控制器需要读取 Endpoint Store 中的 ready/draining/offline endpoint，并调用每个 SMG 副本的 `/workers` API 完成注册或摘除。

这里要把三个概念分清:

| 概念 | 责任 | 是否决定流量 |
| --- | --- | --- |
| Endpoint Store | 平台事实表，记录由平台控制器发现并校验过的 endpoint、状态、metrics/profile 地址。 | 否。 |
| 平台控制器 / Endpoint Sync | 创建太极/WWKE 资源，发现 worker endpoint，写入 Endpoint Store，并调用每个 SMG 副本的 `/workers` API 注册或摘除 worker。 | 间接决定。 |
| SMG worker registry | SMG 内部运行时视图，保存已经进入路由池的 worker、健康状态和负载。 | 是。 |

开源 SMG 支持 co-launch、静态 `--worker-urls`、动态 `/workers` 注册，也有 K8s service discovery 能力。但这里的 GPU worker 是太极创建的容器，不在 WWKE 的 K8s service/label 体系里，所以不能依赖 SMG 自动发现。平台统一采用“平台控制器发现 endpoint -> 写 Endpoint Store -> 调 SMG `/workers` 注册”的方式。

### 4.4 内部直连

worker 直连只保留给平台内部使用:

- 平台控制器健康检查。
- Prometheus 通过 SMG `/engine_metrics` 间接获取 worker engine metrics；排障时可以临时直连 worker `/metrics`。
- Profile API 触发 profile。
- 压测排障时临时访问单 worker。

业务方不直接拿 worker endpoint。

## 5. Regular 推理

Regular 是非 PD 分离的标准推理形态。无论底层是单机多卡还是多机多卡，对平台来说都抽象成一个 `regular` worker pool: 太极负责创建 GPU Task，worker 对外暴露一个 OpenAI-compatible endpoint，平台控制器发现 endpoint 后写入 Endpoint Store，并注册到每个 SMG Router 副本。

Regular 前端页面如下:

![Regular 前端页面](assets/frontend_regular_page.png)

| 形态 | 适用场景 | 太极资源形态 | 平台关注点 |
| --- | --- | --- | --- |
| 单机多卡 Regular | 模型能放进一台 H20/P800；TP 只在单机内完成。 | `host_num=1`，`host_gpu_num=4/8`。 | 发现 worker HTTP endpoint，标记为 `regular`，注册到 SMG。 |
| 多机多卡 Regular | 模型超过单机显存；需要跨机 TP 或多机推理。 | `host_num>1`，每机若干 GPU。 | 只把对外服务的 head/rank0 endpoint 注册到 SMG，其它 rank 作为同一个 Task 内部成员管理。 |

提交后，平台控制器把这次 Regular 部署作为一个 `regular` worker pool 管理。如果实例数为 N，就创建 N 个 regular worker endpoint，并全部注册到同一个 SMG 模型路由池。

Regular 部署流程:

1. 前端或运营系统提交部署名、GPU 类型、引擎、模型路径、资源规格和 `model` 名称。
2. 平台控制器调用太极创建一个 regular GPU Task。
3. 平台控制器查询太极任务详情，拿到 worker IP 和端口。
4. 平台控制器探测 `/health`、`/server_info`、`/metrics`，确认 engine ready。
5. Endpoint Store 记录该 worker 的 `deployment`、`role=regular`、`engine`、`hardware`、metrics/profile URL 和状态。
6. 平台控制器把 ready worker 注册到每个 SMG Router 副本。
7. 业务方通过平台级域名访问，Router 根据 OpenAI `model` 字段路由到对应 regular worker pool。

SGLang regular 和 vLLM regular 都走这条路径。差异只体现在镜像、容器入口和 engine metrics 兼容性上，不在平台方案里展开具体启动命令。

## 6. PD 分离方案

### 6.1 角色拆分

PD 分离用三个角色串联:

![PD 分离角色串联](assets/taiji_pd_topology.jpg)

推荐 GPU 角色走太极，CPU 角色走 WWKE:

| Role | 是否用 GPU | 说明 |
| --- | --- | --- |
| `prefill` | 是，太极 H20 Task | 计算 prefill，产生 KV cache。 |
| `decode` | 是，太极 H20 Task | 拉取 KV cache 并持续 decode。 |
| `router` | 否，WWKE CPU 容器 | 使用 SMG PD routing；平台控制器把 P/D endpoint 注册到 SMG。 |

P800 暂不作为 PD 首期目标。原因不是平台模型不支持，而是 P800 当前依赖百度镜像，传输后端、RDMA、SGLang PD 版本和镜像能力都需要先验证。

PD 前端建议按一个部署对象下的两个角色页组织: `Prefill` 和 `Decode`。用户看到的是两个服务页，后端保存的是同一个 PD deployment 下的两个 role spec。

![Prefill 前端页面](assets/frontend_prefill_page.png)

Decode 前端页面如下，Prefill 页面也需要具备相同字段:

![Decode 前端页面](assets/frontend_decode_page.png)

PD 提交时，前端不应该分别创建两个孤立任务，而是提交一个 PD deployment。平台控制器负责拆成 prefill Task、decode Task 和 WWKE SMG Router 服务，并把这些资源用同一个部署 ID 关联起来。

### 6.2 PD 创建顺序

![PD 分离创建顺序](assets/taiji_pd_launch_sequence.jpg)

不需要复杂状态机，只需要按依赖关系编排: Prefill 和 Decode 可以并行创建，只有 SMG 注册和域名接入需要等待两边 ready。

1. 前端提交一个 PD deployment，里面包含公共信息、Prefill role spec、Decode role spec 和 Router 接入策略。
2. 平台控制器校验资源和角色关系: PD 首期只允许 H20；Prefill/Decode 的模型路径、镜像版本、端口、WWFS 挂载和 RDMA 选择要兼容。
3. 平台控制器并行创建 prefill GPU Task 和 decode GPU Task。实例数为 N 时，同一角色会创建 N 个 worker 实例；开启分布式推理时，一个实例可以对应多机 Task。
4. 平台控制器发现每个 ready Task 的 head/rank0 endpoint，并确认健康检查通过后写入 Endpoint Store。
5. 平台控制器通过 WWKE 创建或更新 SMG Router CPU 多副本服务，把 ready 的 P/D endpoint 注册到每个 SMG 副本。
6. WWKE 创建或更新 Router Service/Ingress/平台级域名映射，SMG 根据 OpenAI 请求里的 `model` 字段路由到对应 PD deployment。

### 6.3 PD worker 注册与路由

Prefill/Decode 的启动细节由镜像和运行时配置负责，平台方案只约定角色、endpoint 和注册关系:

| 角色 | endpoint 来源 | 注册到 SMG 的 worker 类型 | 主要消费方 |
| --- | --- | --- | --- |
| Prefill worker | prefill Task 的 head/rank0 HTTP endpoint | `prefill` | SMG PD routing、Profile API、Prometheus engine metrics |
| Decode worker | decode Task 的 head/rank0 HTTP endpoint | `decode` | SMG PD routing、Profile API、Prometheus engine metrics |
| Router | WWKE CPU Service/Ingress 后端 | 不作为 GPU worker 注册 | 业务方 OpenAI 请求入口 |

平台控制器只做三件事:

1. 从太极任务详情发现 P/D worker endpoint。
2. 把 ready 的 P/D endpoint 写入 Endpoint Store。
3. 调每个 SMG Router 副本的 `/workers` API，把 prefill 和 decode worker 加入同一个 deployment 的 PD routing 视图。

Router 的具体策略参数进入 Runtime Profile。平台只需要保证 Endpoint Store 中的 ready worker 被平台控制器注册到每个 SMG 副本，并把 SMG 自身 endpoint 写入 Endpoint Store，供 WWKE Service/Ingress 和监控链路使用。

后续热增删 P/D worker 时，不让 Router 自己拉取 Endpoint Store，而是由平台控制器调 SMG `/workers` API 做增删改，保证多副本 SMG 的 worker 视图一致。

## 7. 平台控制器、Endpoint Store 与 SMG 注册

SMG 要转发流量，必须知道 worker 的 IP 和端口；Profile API 和故障诊断也需要知道 worker 的 profile/metrics URL。这部分统一放到平台控制器和 Endpoint Store，不单独拆注册服务。

![Endpoint 获取、登记与注册](assets/taiji_endpoint_registration.jpg)

平台控制器接收前端/运营系统请求，创建太极 GPU Task 和 WWKE CPU 服务，查询太极任务详情拿 worker IP，健康检查通过后写 Endpoint Store，再同步到每个 SMG Router 副本。Endpoint Store 只保存实时状态，不做调度；SMG 负责运行时请求转发、负载均衡、worker health/load、PD routing 和 metrics。

Endpoint Store 使用 MySQL 存储，便于做持久化、并发控制、审计和后续状态查询。

### 7.1 Endpoint 获取流程

1. 平台控制器调用太极创建 GPU Task，记录 task id、role、端口约定和模型配置。
2. 平台控制器轮询太极任务详情接口，拿到容器 IP、节点 IP、节点列表或 master 地址。
3. 平台控制器按端口约定探测 worker `/health`、`/server_info`、`/metrics`，确认 engine ready。
4. 平台控制器把可用 endpoint 写入 Endpoint Store，状态置为 `ready`。
5. 平台控制器读取 ready endpoint，调用每个 SMG 副本的 `/workers` API 注册。

太极任务详情接口需要稳定返回容器 IP、节点 IP、节点列表或 master 地址。平台控制器只基于太极返回的信息登记 endpoint。

### 7.2 Endpoint Store 内容

每个 Task rank0 启动成功后，由平台控制器发现并校验 endpoint，然后写入 Endpoint Store:

```json
{
  "deployment": "qwen35b-pd-h20-001",
  "role": "prefill",
  "replica": "p0",
  "engine": "sglang",
  "model": "Qwen3.5-35B-A3B-Memstream-SFT",
  "head_ip": "29.119.97.111",
  "http_port": 5001,
  "http_url": "http://29.119.97.111:5001",
  "metrics_url": "http://29.119.97.111:5001/metrics",
  "loads_url": "http://29.119.97.111:5001/v1/loads?include=disagg&format=prometheus",
  "profile_url": "http://29.119.97.111:5001",
  "bootstrap_port": 8000,
  "host_num": 1,
  "host_gpu_num": 8,
  "gpu_type": "H20",
  "status": "ready"
}
```

Endpoint Store 保存的是平台实时状态，不直接决定流量。流量是否进入某个 worker，由平台控制器注册到 SMG 后再由 SMG 控制。

### 7.3 SMG 注册流程

SMG 注册逻辑内嵌在平台控制器里，不单独拆注册服务。平台控制器定期或基于事件读取 Endpoint Store 中的 endpoint，并调用每个 SMG 副本的 `/workers` API。worker 进程、监控组件和前端都不直接调用 SMG `/workers`，避免多副本状态漂移。

注册规则:

| Endpoint Store 状态 | 平台控制器行为 | SMG 结果 |
| --- | --- | --- |
| `ready` | 调每个 SMG 副本 `POST /workers`。 | worker 进入 SMG worker registry，可以接流。 |
| `draining` | 调每个 SMG 副本删除或更新 worker。 | worker 不再接新流量。 |
| `offline` | 确保每个 SMG 副本删除该 worker。 | worker 从路由池消失。 |

平台控制器需要维护 `endpoint_id -> smg_worker_id` 映射。因为 SMG 的 `/workers` 返回 worker id，后续删除、更新和注册检查都要用这个 id。

注册检查逻辑:

1. 拉取 Endpoint Store 中某 deployment 的 expected workers。
2. 分别请求每个 SMG 副本的 `GET /workers`。
3. 找出缺失、重复、状态不一致的 worker。
4. 对缺失 worker 执行 `POST /workers`。
5. 对不该存在的 worker 执行 `DELETE /workers/{worker_id}`。
6. 对同步失败的 SMG 副本记录告警，但不直接影响其他健康副本。

这样可以处理 Router 多副本、SMG 重启、平台控制器重启和 worker 扩缩容造成的状态漂移。

### 7.4 最小健康检查

不需要复杂状态机，但至少要做:

- HTTP 端口可连接。
- `/health` 返回成功。
- `/server_info` 返回成功。
- `/metrics` 可抓取。
- PD 场景下 `/v1/loads?include=disagg&format=prometheus` 可选抓取。

如果健康检查失败，平台控制器直接判定本次部署失败，人工重新创建 Task。

## 8. WWKE CPU 容器与域名入口

SMG/Router、平台控制器、Endpoint Store、Prometheus Service、Profile API 和前端都不需要 GPU，不应该占太极 GPU 任务。平台通过 WWKE 创建这些 CPU 常驻容器，并利用 WWKE 侧 K8s 权限为 Router 服务创建 Service/Ingress/域名映射。WWFS 是独立共享存储，不属于 WWKE CPU 容器本身，但 WWKE 里的 Profile API 需要能访问 WWFS 中的 profile trace，以便提供 trace 下载。

推荐拆分:

| 组件 | 运行位置 | 说明 |
| --- | --- | --- |
| 域名入口 | WWKE Service/Ingress/域名映射 | 对业务方暴露稳定 base URL，后端挂 Router 多副本。 |
| SMG/Router | WWKE CPU 容器，多副本 | SGLang 场景使用 SMG；vLLM regular 优先作为 OpenAI-compatible backend 挂到 SMG，必要时用兼容 Router adapter；支持按 `model` 路由多个 deployment，对业务方是唯一正式入口。 |
| 平台控制器 | WWKE CPU 容器 | 创建太极/WWKE 资源，查询/探测 worker endpoint，写入 Endpoint Store，并调用 SMG `/workers` 注册或摘除 worker。 |
| Endpoint Store | WWKE CPU 容器或托管 DB | 保存 endpoint 实时状态、SMG worker id、metrics/profile URL 和健康状态。 |
| Prometheus Service | WWKE CPU 容器，独立部署 | 主路径抓 SMG metrics port 的 `/metrics`，并抓 SMG 主端口的 `/engine_metrics` 获取 worker engine 指标；保留 Prometheus TSDB、HTTP API 和真实监控面板。 |
| Profile API | WWKE CPU 容器 | 根据 Endpoint Store 找到 worker，触发 `/start_profile` / `/stop_profile`，整理 WWFS trace 索引，并提供 trace 文件下载。 |
| 前端 | WWKE CPU 容器 | 展示部署；监控页分为 Prometheus 面板和 Profile 面板；Profile 面板展示 session、trace 文件和下载入口。 |

平台控制器负责把 WWKE 侧 CPU 服务 endpoint 和太极侧 GPU worker endpoint 写入 Endpoint Store。SMG 不直接查询太极，它只接收平台控制器注册进来的 worker；Prometheus Service 直接抓 SMG `/metrics` 和 `/engine_metrics`；前端的 Prometheus 面板访问 Prometheus Service，Profile 面板访问 Profile API 下载 trace。GPU worker 通过 WWFS 读取模型权重并写入 torch profiler trace；域名入口不直接引用太极 worker，只引用 Router Service。

## 9. 监控方案

### 9.1 指标来源

![Prometheus 监控架构](assets/taiji_monitoring_architecture.jpg)

SMG 有两类 metrics 入口，口径不同:

| 入口 | 端口 | 内容 | Prometheus 采集方式 |
| --- | --- | --- | --- |
| `/metrics` | `--prometheus-port`，默认 `29000` | SMG 自身指标，前缀主要是 `smg_*`，覆盖 HTTP、router、inference、worker registry health/load、circuit breaker、retry、discovery 等。 | 每个 SMG 副本都要抓，用于看网关层和路由层。 |
| `/engine_metrics` | SMG 主服务端口 | SMG fan-out 到已注册 worker 的 `/metrics`，聚合 Prometheus text，并追加 `worker_addr` 标签。适合看 SGLang/vLLM worker engine 指标。 | 每个 deployment 抓一次即可，避免多副本重复采集同一组 worker。 |
| `/get_loads` / `/v1/loads` | SMG 主服务端口 | SMG fan-out 到 HTTP worker 的 `/v1/loads?include=core`，返回 JSON load 信息。 | 更适合前端/API 查询，不作为 Prometheus 主 scrape 入口。 |

重点指标:

| 类别 | 推荐来源 |
| --- | --- |
| 吞吐 | SMG `/metrics` 看路由层 requests/s、tokens/s；SMG `/engine_metrics` 看 worker engine tokens/s。 |
| 延迟 | SMG `/metrics` 看 TTFT、TPOT/ITL、router upstream latency；SMG `/engine_metrics` 看 engine 原生 latency。 |
| 队列/负载 | SMG `/metrics`、`/get_loads`、`/engine_metrics`。 |
| KV/缓存 | SMG `/engine_metrics` 优先；缺口由 SGLang worker metrics 或 load API 补充。 |
| GPU | GPU exporter 或公司现有 GPU 监控，按 deployment/worker 标签关联。 |
| 可靠性 | SMG worker health、circuit breaker、retry、router error、stream 中断。 |

真实 SGLang Grafana Dashboard 示例:

![真实 SGLang Dashboard](assets/sglang_dashboard_real.png)

上面的真实看板可以作为前端 Prometheus 面板的参考，重点保留 Token Usage、Cache Hit Rate、E2E Request Latency、Running/Waiting Requests、Generation Throughput、Decode Time、Prompt Tokens 和 Generated Tokens 等核心指标。

## 10. Profile 方案

![Profile + Perfetto 架构](assets/taiji_profile_architecture.jpg)

Profile 指令不要求通过 SMG 下发。Profile API 根据 Endpoint Store 找到目标 worker，直接调用 worker 的 `/start_profile` / `/stop_profile`；worker 把 torch profiler trace 写到 WWFS；Profile API 记录 session 和 trace 文件索引。前端 Profile 面板展示 session，并提供 trace 文件下载；用户下载到本地后，用 [ui.perfetto.dev](https://ui.perfetto.dev/) 打开本地 trace 文件。

第一版 Profile 面板只做:

- 选择部署。
- 选择角色: `regular`、`prefill`、`decode`。
- 选择 endpoint。
- 配置 `num_steps`、CPU/GPU/MEM、是否 `profile_by_stage`。
- 触发 profile。
- trace 落到 WWFS 的标准目录。
- 前端展示 trace 文件列表，并通过 Profile API 下载 trace 到本地。

推荐 trace 目录:

```text
/mnt/wwfs_deamon/inference_profiles/
  {deployment_id}/
    {role}/
      {worker_id}/
        {profile_session_id}/
          *.trace.json.gz
          metadata.json
          bench_result.json
```

Profile API 从 WWFS 读取 trace 并提供下载，用户下载后在 `ui.perfetto.dev` 里选择本地文件打开。

示例返回:

```json
{
  "profile_session_id": "session-001",
  "wwfs_path": "/mnt/wwfs_deamon/inference_profiles/qwen35b-pd-h20-001/decode/d0/session-001/decode.trace.json.gz",
  "download_url": "/api/profile/sessions/session-001/traces/decode.trace.json.gz"
}
```

## 11. 扩缩容设计

太极应该有 GPU Task 扩缩容接口，WWKE 也应该有 CPU 服务扩缩容接口。平台不需要自己调度机器，但需要把扩缩容动作拆成“资源变化”和“流量变化”两段，避免新容器未 ready 就进流量，或者旧容器还在服务时被直接缩掉。

![扩缩容闭环](assets/taiji_scaling_flow.jpg)

### 11.1 Regular 扩缩容

Regular 对业务方统一走 Router，因此扩缩容只改 Router 后面的 worker 池，不改变业务方访问域名。

| 对象 | 扩容方式 | 缩容方式 |
| --- | --- | --- |
| GPU worker | 调太极扩 GPU worker，平台控制器发现并健康检查通过后写入 Endpoint Store，再注册到 SMG。 | 平台控制器先从 SMG 摘除 worker，等待请求归零，再调太极缩容或停止。 |
| Router | 调 WWKE 扩 Router 副本，Service/Ingress 健康检查通过后接流。 | Service/Ingress 先摘除 Router 副本，等待连接结束，再调 WWKE 缩容。 |

扩容流程:

1. 平台控制器调太极扩缩容接口，增加 worker 容器或增加 Task 副本。
2. 新 worker 启动后，平台控制器发现 endpoint 并执行健康检查。
3. 健康检查通过后，平台控制器写入 Endpoint Store 并标记 `ready`。
4. 平台控制器调每个 SMG 副本 `/workers`，加入新 backend。
5. SMG `/metrics` 和 `/engine_metrics` 自动反映新 worker。

缩容流程:

1. 平台把目标 worker 标记为 `draining`。
2. 平台控制器从每个 SMG 副本摘除该 worker，SMG 停止分配新请求。
3. 等待 worker running requests 归零，或到达最大等待时间。
4. 调太极缩容/停止接口释放 GPU。
5. Endpoint Store 标记 `offline`，SMG `/engine_metrics` 不再包含该 worker。

### 11.2 PD 扩缩容

PD 可以分别扩 prefill 和 decode:

- Prefill 压力高: TTFT 高、prefill queue 高、长输入请求多时，扩 prefill。
- Decode 压力高: TPOT 高、decode queue 高、长输出请求多时，扩 decode。
- Router CPU 压力高: WWKE 扩 Router 副本，Service/Ingress 按 L4/L7 负载均衡分发。

PD 扩容顺序:

1. 调太极扩对应角色 GPU Task。
2. 平台控制器发现新 P/D worker，健康检查通过后写入 Endpoint Store。
3. 平台控制器注册 P/D worker 到每个 SMG 副本。
4. SMG `/engine_metrics` 开始包含新 P/D worker。

PD 缩容顺序:

1. 平台控制器先从每个 SMG 副本摘除目标 P/D worker。
2. 等待请求完成，尤其 decode streaming 请求。
3. 调太极缩容/停止接口。
4. Endpoint Store 标记 worker offline，SMG 聚合视角同步消失。

### 11.3 CPU 组件扩缩容

CPU 组件走 WWKE:

| 组件 | 扩缩容策略 |
| --- | --- |
| Router | 可以多副本同时接流，WWKE Service/Ingress 做健康检查和负载均衡；平台控制器需要把 worker 注册同步到每个 Router 副本。注意 cache-aware 状态可能不共享，首期可接受。 |
| Prometheus Service | 独立部署，抓每个 SMG pod 的 `/metrics`；每个 deployment 选择一个 SMG 副本抓 `/engine_metrics`；保留 TSDB 和查询/UI 地址。 |
| Profile API | 低频服务，通常 1 到 2 个副本即可。 |
| Trace 下载 API | 低频只读能力，可以内置在 Profile API 中；需要挂载 WWFS 并向前端提供 trace 文件下载。 |
| 前端 | 普通无状态 Web 服务，按访问量扩缩。 |
| Endpoint Store | 建议有持久化存储，至少主备或托管 DB，不能只靠单容器内存。 |
| 平台控制器 | 可以主备或单主多备，避免多个实例同时重复写 SMG；需要周期性检查 SMG 注册状态。 |

## 12. 落地步骤

### 12.1 控制面基础

1. 定义 deployment、role、worker、endpoint、router、profile session 的基础表结构，Endpoint Store 使用 MySQL。
2. 平台控制器接入太极任务创建和查询接口，能创建 H20/P800 GPU Task 并拿到 task id。
3. 平台控制器接入 WWKE CPU 容器接口，能创建 SMG Router、Prometheus Service、Profile API 和前端。
4. 平台控制器接入 WWKE Service/Ingress/域名能力，把平台级域名指向 Router 多副本。
5. 平台控制器实现 endpoint 发现: 从太极任务详情拿容器 IP、节点 IP、节点列表或 master 地址。
6. 平台控制器实现最小健康检查: 端口、`/health`、`/server_info`、`/metrics`。
7. Endpoint Store 保存 endpoint 实时状态，支持 `pending`、`probing`、`ready`、`registered`、`draining`、`offline`。

### 12.2 Router 与 SMG 注册

1. 部署 SMG Router 到 WWKE CPU 容器，并以多副本方式挂在同一个 Service/Ingress 后面。
2. 平台控制器把 ready worker 注册到每个 SMG 副本的 `/workers`。
3. 平台控制器保存 `endpoint_id -> smg_worker_id` 映射，支持后续更新和删除。
4. 平台控制器周期性读取每个 SMG 副本的 `/workers`，修正缺失、重复和状态漂移。
5. 统一平台级 base URL，只通过 OpenAI 请求里的 `model` 字段路由到不同 deployment。

### 12.3 Regular 闭环

1. 打通 H20 Regular 单机多卡部署，完成创建、endpoint 发现、健康检查、注册 SMG 和域名访问。
2. 打通 H20 Regular 多机多卡部署，只把对外服务的 head/rank0 endpoint 注册到 SMG。
3. 打通 P800 Regular 部署，使用百度镜像，通过同一个 Router 和平台级域名访问。
4. 验证 `/v1/models`、OpenAI chat/completions、SMG `/workers`、Router `/metrics` 和 worker `/metrics`。
5. 验证同一个 Router Service 下多个 `model` 字段能路由到不同 regular deployment。

### 12.4 PD 分离闭环

1. 前端提交一个 PD deployment，平台控制器拆成 prefill role 和 decode role。
2. 并行创建 H20 prefill Task 和 H20 decode Task。
3. 等待 P/D 两侧 endpoint ready，并分别写入 Endpoint Store。
4. 平台控制器把 prefill/decode worker 注册到每个 SMG 副本。
5. 通过统一域名完成一次 PD 请求，确认请求能经过 SMG 进入 PD routing。
6. 验证 1P1D 后，再验证多 prefill、多 decode，以及单角色多机的场景。
7. 验证 RDMA、跨 Task 网络、免密 SSH 和 P/D 之间的数据传输稳定性。

### 12.5 监控与 Profile

1. 独立部署 Prometheus Service，抓每个 SMG 副本的 `/metrics`。
2. 为每个 deployment 选择一个 SMG 副本抓 `/engine_metrics`，避免 worker engine 指标重复。
3. 接入公司已有 GPU/host 监控或 exporter，并按 deployment、worker、硬件类型关联。
4. 前端展示真实 Prometheus/Grafana 风格看板，覆盖吞吐、延迟、队列、缓存、GPU 和可靠性指标。
5. Profile API 根据 Endpoint Store 找到 worker，触发 `/start_profile` / `/stop_profile`。
6. Worker 把 trace 写入 WWFS，Profile API 维护 trace 索引并提供下载。
7. 前端展示 profile session 和 trace 文件列表，用户下载后用 Perfetto 本地打开。

### 12.6 扩缩容与运维

1. 接入太极 GPU Task 扩缩容接口，支持 regular、prefill、decode 按角色扩缩。
2. 接入 WWKE CPU 容器扩缩容接口，支持 Router、Prometheus、Profile API 和前端扩缩。
3. 扩容时先创建资源，健康检查通过后写 Endpoint Store，再注册到每个 SMG 副本。
4. 缩容时先把 worker 标记为 `draining`，从每个 SMG 副本摘流，等待请求归零后再释放资源。
5. Router 新增副本后，平台控制器把当前 ready worker 全量同步到新增 SMG 副本。
6. 平台保留任务失败、endpoint 不可达、SMG 注册失败、Prometheus 抓取失败、Profile 失败和缩容超时的错误信息。
7. 太极 token、镜像凭据和 WWFS 访问凭据只走密钥或环境变量，不写入代码仓库。
