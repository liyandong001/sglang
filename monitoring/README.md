# 基于 HTTP SD 的 Prometheus 动态采集方案

本文档说明如何搭建一套中心化 Prometheus，用来动态采集推理平台里的 SMG/Router、SGLang worker，以及可选的机器/GPU exporter metrics。

目标不是给每个 worker 单独部署 Prometheus，而是部署一个中心 Prometheus，让它通过平台控制器或 Endpoint Store 动态发现所有可采集节点。

项目内参考文档:

- [SGLang Production Metrics](../docs/references/production_metrics.md)
- [SGLang Monitoring Example](../examples/monitoring/README.md)
- [SGLang Model Gateway Prometheus Metrics](../docs/advanced_features/sgl_model_gateway.md#prometheus-metrics)

说明: `examples/monitoring` 是官方单机 quickstart，适合快速验证一个 SGLang server 的 metrics；本方案沿用其中比较成熟的 latency heatmap / 核心 PromQL 思路，但扩展为 HTTP SD 动态发现、多实例聚合和全量 SGLang 指标大盘。

## 0. 先明确这套方案要解决什么

我们的推理平台里会有多类实例:

- SMG/Router 多副本，运行在 WWKE CPU 容器里。
- SGLang regular worker，运行在太极 GPU 容器里。
- SGLang PD prefill worker，运行在太极 GPU 容器里。
- SGLang PD decode worker，运行在太极 GPU 容器里。
- 可选 node-exporter / DCGM exporter，用来采集机器和 GPU 指标。

Prometheus 是 pull 模型，它不会自动知道新 worker 在哪里。所谓“动态采集”，本质是:

```text
平台控制器发现新实例
  -> 写入 Endpoint Store
  -> Endpoint Store 暴露 Prometheus HTTP SD API
  -> Prometheus 周期性拉取 target 列表
  -> Prometheus 对每个 target 发起 /metrics scrape
```

所以这套系统里要做三件事:

1. 每个被采集实例必须暴露 `/metrics`。
2. Endpoint Store 必须能返回 Prometheus HTTP SD 格式的 target 列表。
3. Prometheus 使用 `http_sd_configs` 动态发现 target。

## 1. Prometheus 镜像怎么理解

SGLang 仓库里的示例监控使用的是官方 Prometheus 镜像，它可以直接拉取:

```text
docker.io/prom/prometheus:<prometheus_version>
```

```bash
docker pull docker.io/prom/prometheus:<prometheus_version>
```

如果只是本地快速验证，也可以使用:

```bash
docker pull docker.io/prom/prometheus:latest
```

但是官方镜像比较精简，不适合 SSH 登录进去做排障。因此本方案的最终镜像不直接基于 `docker.io/prom/prometheus`，而是:

- 基于 Grafana 官方 Ubuntu 镜像 `docker.io/grafana/grafana:13.0.1-ubuntu`。
- 通过 `apt-get install prometheus` 直接安装 Prometheus。
- 同时安装 SSH 和常用排障工具。
- 把平台的 `prometheus.yml`、Grafana 配置和 `start.sh` 打进镜像。

## 2. 第一步: 让每类实例暴露 metrics

### 2.1 SGLang HTTP worker

Regular worker 或 HTTP 模式的 prefill/decode worker，启动时加:

```bash
python -m sglang.launch_server \
  --model-path <model_path> \
  --served-model-name <model_name> \
  --host 0.0.0.0 \
  --port 30000 \
  --enable-metrics \
  --enable-mfu-metrics
```

Prometheus 采集地址:

```text
http://<worker_private_ip>:30000/metrics
```

这里的 `30000` 是 SGLang 服务端口。实际平台里要以容器启动参数为准。

### 2.2 SMG / Router

SMG/Router 暴露自己的 Prometheus metrics。独立 router 启动时:

```bash
python -m sglang_router.launch_router \
  <其他 router 参数> \
  --host 0.0.0.0 \
  --port 8080 \
  --prometheus-host 0.0.0.0 \
  --prometheus-port 29000
```

Prometheus 采集地址:

```text
http://<smg_private_ip>:29000/metrics
```

## 3. 第二步: Endpoint Store 保存哪些信息

平台控制器在发现实例后，需要把实例写入 Endpoint Store。建议 Endpoint Store 内部至少保存下面这些字段。

### 3.1 Worker endpoint 记录

```json
{
  "cluster": "wwke-prod",
  "deployment": "qwen35b-h20-pd-001",
  "model_name": "qwen35b",
  "engine": "sglang",
  "runtime_role": "prefill",
  "gpu_type": "H20",
  "worker_id": "prefill-h20-0",
  "task_id": "taiji-task-123",
  "node_ip": "10.10.3.31",
  "service_url": "http://10.10.3.31:30000",
  "metrics_url": "http://10.10.3.31:30000/metrics",
  "state": "ready"
}
```

其中 `runtime_role` 推荐固定为:

```text
regular | prefill | decode
```

### 3.2 SMG endpoint 记录

```json
{
  "cluster": "wwke-prod",
  "deployment": "qwen35b-h20-pd-001",
  "smg_group": "qwen35b-router",
  "smg_id": "smg-qwen35b-0",
  "node_ip": "10.10.1.11",
  "service_url": "http://10.10.1.11:8080",
  "metrics_url": "http://10.10.1.11:29000/metrics",
  "state": "ready"
}
```

注意:

- `service_url` 是业务或管理接口地址。
- `metrics_url` 是 Prometheus 要采集的地址。
- Prometheus 只关心 `metrics_url`。

## 4. 第三步: 暴露 HTTP SD API

Prometheus HTTP SD 的返回格式是 Prometheus 官方要求的 target group 数组，也就是一个 JSON 数组，每个元素包含 `targets` 和可选的 `labels`:

```json
[
  {
    "targets": ["10.10.3.31:30000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-pd-001",
      "model_name": "qwen35b",
      "runtime_role": "prefill",
      "gpu_type": "H20",
      "worker_id": "prefill-h20-0"
    }
  }
]
```

`targets` 里填的是 Prometheus 能访问的 `host:port`，不要填 `http://`，也不要填业务 LB 地址。

HTTP SD 接口还需要满足这些要求:

- 返回 HTTP 200。
- Header 设置为 `Content-Type: application/json`。
- Body 是 UTF-8 JSON。
- 如果当前没有任何 target，返回空数组 `[]`，不要返回 404 或空字符串。
- 每次请求都返回完整 target 列表，不支持只返回增量变更。
- Prometheus 会按 `refresh_interval` 周期性请求这个接口。

推荐 Endpoint Store 提供三个接口:

```text
GET /prometheus/smg-targets
GET /prometheus/worker-targets
GET /prometheus/system-exporter-targets
```

前两个是必需的，第三个用于 node-exporter/DCGM exporter，可后续再接。

### 4.1 worker target 返回示例

```json
[
  {
    "targets": ["10.10.2.21:30000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-regular-001",
      "model_name": "qwen35b",
      "engine": "sglang",
      "runtime_role": "regular",
      "gpu_type": "H20",
      "worker_id": "regular-h20-0",
      "task_id": "taiji-regular-0",
      "node_ip": "10.10.2.21",
      "state": "ready"
    }
  },
  {
    "targets": ["10.10.3.31:30000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-pd-001",
      "model_name": "qwen35b",
      "engine": "sglang",
      "runtime_role": "prefill",
      "gpu_type": "H20",
      "worker_id": "prefill-h20-0",
      "task_id": "taiji-prefill-0",
      "node_ip": "10.10.3.31",
      "state": "ready"
    }
  },
  {
    "targets": ["10.10.3.41:30000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-pd-001",
      "model_name": "qwen35b",
      "engine": "sglang",
      "runtime_role": "decode",
      "gpu_type": "H20",
      "worker_id": "decode-h20-0",
      "task_id": "taiji-decode-0",
      "node_ip": "10.10.3.41",
      "state": "ready"
    }
  }
]
```

### 4.2 SMG target 返回示例

```json
[
  {
    "targets": ["10.10.1.11:29000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-pd-001",
      "smg_group": "qwen35b-router",
      "smg_id": "smg-qwen35b-0",
      "node_ip": "10.10.1.11",
      "state": "ready"
    }
  },
  {
    "targets": ["10.10.1.12:29000"],
    "labels": {
      "cluster": "wwke-prod",
      "deployment": "qwen35b-h20-pd-001",
      "smg_group": "qwen35b-router",
      "smg_id": "smg-qwen35b-1",
      "node_ip": "10.10.1.12",
      "state": "ready"
    }
  }
]
```

### 4.3 动态发现的关键规则

Endpoint Store 返回 target 时建议遵守:

- 只返回 `ready` 或 `draining` 的实例。
- `creating`、`failed`、`offline`、已经销毁的实例不要返回。
- worker 刚创建出来后，平台控制器要先探测 `/health` 和 `/metrics`，通过后再放进 target list。
- worker 下线时，可以先标记 `draining` 并继续返回一段时间；彻底销毁后从 target list 移除。
- label 要低基数，不要把 request id、session id、用户 id 放进去。

## 5. 第四步: 编写 Prometheus 配置

本目录已经提供了一个可直接打进镜像的 [prometheus.yml](prometheus.yml)。默认假设 Endpoint Store 在容器网络里可以通过 `endpoint-store:8080` 访问:

```yaml
global:
  scrape_interval: 5s
  scrape_timeout: 3s
  evaluation_interval: 15s
  external_labels:
    monitor: sglang
    platform: ww-infer-platform

scrape_configs:
  - job_name: smg
    metrics_path: /metrics
    http_sd_configs:
      - url: http://endpoint-store:8080/prometheus/smg-targets
        refresh_interval: 10s

  - job_name: sglang-worker
    metrics_path: /metrics
    http_sd_configs:
      - url: http://endpoint-store:8080/prometheus/worker-targets
        refresh_interval: 10s
```

如果后续接 node-exporter / DCGM exporter，可以再加:

```yaml
  - job_name: system-exporter
    metrics_path: /metrics
    scrape_interval: 10s
    http_sd_configs:
      - url: http://<endpoint-store-host>:8080/prometheus/system-exporter-targets
        refresh_interval: 30s
```

这里的 `refresh_interval` 控制 Prometheus 多久重新拉一次动态 target 列表。新 worker 上线后，不需要 reload Prometheus，最多等一个 refresh 周期就会被发现。

## 6. 第五步: 准备 Prometheus + Grafana 启动脚本

测试和上线时，建议由平台启动监控容器，并在容器里执行一个固定启动脚本。脚本命名为 `start.sh`，镜像内路径是 `/usr/local/bin/start.sh`。这个脚本会启动两类服务:

- Grafana 后台启动，默认监听 `0.0.0.0:3000`。
- Prometheus 前台启动，默认监听 `0.0.0.0:9090`。

```bash
#!/bin/sh
set -eu

PROMETHEUS_BIN="${PROMETHEUS_BIN:-/usr/bin/prometheus}"
PROMETHEUS_CONFIG_FILE="${PROMETHEUS_CONFIG_FILE:-/prometheus/prometheus.yml}"
SHARED_STORAGE_ROOT="${SHARED_STORAGE_ROOT:-/mnt/wwfs_deamon/ml_platform}"
PROMETHEUS_DATA_DIR="${PROMETHEUS_DATA_DIR:-${SHARED_STORAGE_ROOT}/prometheus}"
PROMETHEUS_RETENTION_TIME="${PROMETHEUS_RETENTION_TIME:-15d}"
PROMETHEUS_WEB_LISTEN_ADDRESS="${PROMETHEUS_WEB_LISTEN_ADDRESS:-0.0.0.0:9090}"
PROMETHEUS_CONSOLE_LIBRARIES="${PROMETHEUS_CONSOLE_LIBRARIES:-/usr/share/prometheus/console_libraries}"
PROMETHEUS_CONSOLE_TEMPLATES="${PROMETHEUS_CONSOLE_TEMPLATES:-/usr/share/prometheus/consoles}"
GRAFANA_BIN="${GRAFANA_BIN:-/usr/share/grafana/bin/grafana}"
GRAFANA_HOME_PATH="${GRAFANA_HOME_PATH:-/usr/share/grafana}"
GRAFANA_CONFIG_FILE="${GRAFANA_CONFIG_FILE:-/grafana/grafana.ini}"
GRAFANA_DATA_DIR="${GRAFANA_DATA_DIR:-/grafana/data}"
GRAFANA_LOG_DIR="${GRAFANA_LOG_DIR:-/grafana/log}"
GRAFANA_PLUGINS_DIR="${GRAFANA_PLUGINS_DIR:-/grafana/plugins}"
GRAFANA_PROVISIONING_DIR="${GRAFANA_PROVISIONING_DIR:-/grafana/provisioning}"
GRAFANA_HTTP_ADDR="${GRAFANA_HTTP_ADDR:-0.0.0.0}"
GRAFANA_HTTP_PORT="${GRAFANA_HTTP_PORT:-3000}"

mkdir -p "${PROMETHEUS_DATA_DIR}" \
  "${GRAFANA_DATA_DIR}" \
  "${GRAFANA_LOG_DIR}" \
  "${GRAFANA_PLUGINS_DIR}"

"${GRAFANA_BIN}" server \
  --homepath="${GRAFANA_HOME_PATH}" \
  --config="${GRAFANA_CONFIG_FILE}" \
  --packaging=docker \
  cfg:server.http_addr="${GRAFANA_HTTP_ADDR}" \
  cfg:server.http_port="${GRAFANA_HTTP_PORT}" \
  cfg:paths.data="${GRAFANA_DATA_DIR}" \
  cfg:paths.logs="${GRAFANA_LOG_DIR}" \
  cfg:paths.plugins="${GRAFANA_PLUGINS_DIR}" \
  cfg:paths.provisioning="${GRAFANA_PROVISIONING_DIR}" &

exec "${PROMETHEUS_BIN}" \
  --config.file="${PROMETHEUS_CONFIG_FILE}" \
  --storage.tsdb.path="${PROMETHEUS_DATA_DIR}" \
  --storage.tsdb.retention.time="${PROMETHEUS_RETENTION_TIME}" \
  --web.listen-address="${PROMETHEUS_WEB_LISTEN_ADDRESS}" \
  --web.console.libraries="${PROMETHEUS_CONSOLE_LIBRARIES}" \
  --web.console.templates="${PROMETHEUS_CONSOLE_TEMPLATES}" \
  --web.enable-lifecycle \
  --web.enable-admin-api \
  "$@"
```

平台启动容器时至少需要保证:

- `prometheus.yml` 放在 `/prometheus/prometheus.yml`，或者通过 `PROMETHEUS_CONFIG_FILE` 指定实际路径。
- `start.sh` 放在 `/usr/local/bin/start.sh`，作为容器入口脚本。
- Prometheus 的持久化数据默认写到 `/mnt/wwfs_deamon/ml_platform/prometheus`，也可以通过 `PROMETHEUS_DATA_DIR` 指定实际路径。
- Grafana 的配置、provisioning、dashboard、plugins 和本地 SQLite 数据默认都放在 `/grafana` 下。不要默认把 Grafana data 放到 `/mnt/wwfs_deamon/...` 这类共享盘上，SQLite 在部分共享文件系统上会出现 `disk I/O error` 或锁问题。
- 容器网络能访问 Endpoint Store、SMG metrics 端口和 worker metrics 端口。
- Grafana 默认账号密码是 `admin / admin`，上线时建议由平台通过配置或环境变量改掉。
- Grafana 默认会自动加载 `/grafana/provisioning` 下的数据源和 dashboard。
- `grafana.ini` 里已经关闭插件更新检查和默认插件预安装，避免离线环境启动时访问 `grafana.com`。
- 如果需要 SSH 登录，平台需要暴露或映射容器的 22 端口，并注入可登录用户、密码或公钥。
- 容器启动命令执行 `/usr/local/bin/start.sh`。

### Grafana 插件处理

当前 SGLang 监控面板只使用 Grafana 内置面板和内置 Prometheus 数据源，不依赖 `grafana-metricsdrilldown-app`、`grafana-lokiexplore-app`、`grafana-pyroscope-app` 这类推荐插件。因此默认不安装这些插件，并且在 `grafana.ini` 里关闭了启动时自动预安装，避免线上离线服务器访问外网失败。

如果后续确实需要推荐插件，可以在有外网的构建机上把插件打进镜像，不要在容器启动时安装。例如:

```dockerfile
RUN grafana cli --pluginsDir /grafana/plugins plugins install grafana-metricsdrilldown-app && \
    grafana cli --pluginsDir /grafana/plugins plugins install grafana-lokiexplore-app && \
    grafana cli --pluginsDir /grafana/plugins plugins install grafana-pyroscope-app && \
    grafana cli --pluginsDir /grafana/plugins plugins install grafana-exploretraces-app
```

如果构建机也不能访问外网，就先在能访问外网的机器下载插件 zip，再 `COPY` 进镜像并解压到 `/grafana/plugins`。不要把插件装到 `/mnt/wwfs_deamon/...`，这个路径是运行时共享盘。

### Grafana SQLite 报 disk I/O error

如果启动时看到类似:

```text
migration failed (id = add unique index user.login): disk I/O error (778)
```

这是 Grafana 在初始化自己的 SQLite 数据库，不是 Prometheus 采集失败。最常见原因是 `GRAFANA_DATA_DIR` 指到了共享文件系统，例如 `/mnt/wwfs_deamon/ml_platform/grafana/data`，SQLite 在该文件系统上创建索引、落盘或加锁失败。默认配置已经把 `GRAFANA_DATA_DIR` 放到 `/grafana/data`，不要覆盖成共享盘路径。

如果必须持久化 Grafana 里的用户、手工编辑的 dashboard、告警配置，建议后续给 Grafana 配 MySQL/PostgreSQL；不要把 SQLite 数据库直接放共享盘。当前方案的 dashboard 和 datasource 都走 provisioning，重启后会从镜像内 `/grafana/provisioning` 自动加载。

### Mock HTTP SD 服务

本目录提供 [mock_http_sd.py](mock_http_sd.py)，用于在没有 Endpoint Store 时测试 Prometheus HTTP SD 链路。它使用 Flask 编写，方便直接改返回的 JSON body。

如果只是本地测试且还没有 Endpoint Store，可以手动启动 mock:

```bash
python3 /prometheus/mock_http_sd.py --host 0.0.0.0 --port 8080
```

它提供:

```text
GET /health
GET /prometheus/smg-targets
GET /prometheus/worker-targets
```

默认返回的 target 是:

```text
smg: 127.0.0.1:29000
worker: 127.0.0.1:30000
```

返回格式就是 Prometheus HTTP SD 要求的 JSON:

```json
[
  {
    "targets": ["127.0.0.1:30000"],
    "labels": {
      "cluster": "local-test",
      "deployment": "mock-worker",
      "model_name": "mock-model",
      "engine": "sglang",
      "runtime_role": "regular",
      "gpu_type": "mock",
      "worker_id": "mock-worker-0",
      "state": "ready"
    }
  }
]
```

手动测试:

```bash
python3 /prometheus/mock_http_sd.py \
  --worker-target 10.0.0.21:30000 \
  --smg-target 10.0.0.11:29000
```

然后验证:

```bash
curl http://127.0.0.1:8080/prometheus/worker-targets
curl http://127.0.0.1:8080/prometheus/smg-targets
```

### Prometheus 数据存放位置和形式

上面的启动脚本里有两处和数据存储有关:

```bash
SHARED_STORAGE_ROOT="${SHARED_STORAGE_ROOT:-/mnt/wwfs_deamon/ml_platform}"
PROMETHEUS_DATA_DIR="${PROMETHEUS_DATA_DIR:-${SHARED_STORAGE_ROOT}/prometheus}"
--storage.tsdb.path="${PROMETHEUS_DATA_DIR}"
```

含义是:

- 默认情况下，Prometheus 容器内的数据目录是 `/mnt/wwfs_deamon/ml_platform/prometheus`。
- 平台需要保证 `/mnt/wwfs_deamon/ml_platform/prometheus` 是共享存储目录，不建议直接挂载到 `/prometheus`，否则会覆盖镜像里自带的 `prometheus.yml`。
- Grafana 相关文件统一在 `/grafana` 下，和 Prometheus 目录分开。
- Prometheus 采集到的数据会写入这个目录。
- 容器重启后数据是否还在，取决于 `/mnt/wwfs_deamon/ml_platform` 是否是可持久化共享存储。

Prometheus 存储格式不是 MySQL/JSON/CSV，而是 Prometheus 自己的本地 TSDB。它会在 `/mnt/wwfs_deamon/ml_platform/prometheus` 下面写入 WAL 和按时间切分的 block 文件。

从数据模型上看，每条数据是一个 time series sample:

```text
metric_name{label1="value1", label2="value2"} value timestamp
```

例如:

```text
sglang_num_running_reqs{job="sglang-worker", deployment="qwen35b-h20-pd-001", runtime_role="prefill", worker_id="prefill-h20-0"} 12 1710000000000
```

也就是说，Prometheus 存的是“指标名 + labels + 时间戳 + 数值”。Grafana 或 Prometheus UI 查询时，是通过 PromQL 从这个 TSDB 里读时间序列。

这些落盘文件可以拉到本地查看，但不能直接当普通文本打开。推荐方式是把 TSDB 数据目录复制到本地，然后用本地 Prometheus 指向这个目录启动，再通过 Prometheus UI 或 Grafana 查询。

最稳妥的方式是在 Prometheus 停止写入后复制整个数据目录:

```text
/mnt/wwfs_deamon/ml_platform/prometheus
```

复制到本地后，可以本地启动 Prometheus，指定:

```bash
prometheus \
  --config.file=/path/to/prometheus.yml \
  --storage.tsdb.path=/path/to/copied-prometheus-data \
  --web.listen-address=127.0.0.1:9090
```

然后打开:

```text
http://127.0.0.1:9090
```

如果 Prometheus 还在运行，不建议直接拷贝正在写入的 `/mnt/wwfs_deamon/ml_platform/prometheus` 目录，可能拿到不一致的 WAL/block。当前启动脚本已经打开 `--web.enable-admin-api`，可以用 Prometheus snapshot 能力在线导出。这个能力只建议在内网受控环境使用。

创建 snapshot:

```bash
curl -XPOST http://127.0.0.1:9090/api/v1/admin/tsdb/snapshot
```

返回里的 `data.name` 对应目录:

```text
/mnt/wwfs_deamon/ml_platform/prometheus/snapshots/<name>
```

打包这个目录即可离线拉走:

```bash
cd /mnt/wwfs_deamon/ml_platform/prometheus/snapshots
tar czf /tmp/prometheus-snapshot.tgz <name>
```

当前启动脚本里默认保留时间是:

```bash
PROMETHEUS_RETENTION_TIME="${PROMETHEUS_RETENTION_TIME:-15d}"
```

表示本地最多保留 15 天。超过保留时间后，旧 block 会被 Prometheus 自动清理。

说明:

- `<prometheus_version>` 建议固定成你们内部验证过的版本，不建议生产长期用 `latest`。
- 如果需要调整保留时间，由平台传入 `PROMETHEUS_RETENTION_TIME`。
- 如果需要调整监听地址，由平台传入 `PROMETHEUS_WEB_LISTEN_ADDRESS`。

验证 Prometheus 是否启动:

```bash
curl http://127.0.0.1:9090/-/ready
```

验证 Grafana 是否启动:

```bash
curl http://127.0.0.1:3000/api/health
```

验证 HTTP SD 接口是否能访问:

```bash
curl http://<endpoint-store-host>:8080/prometheus/worker-targets
curl http://<endpoint-store-host>:8080/prometheus/smg-targets
```

查看 Prometheus 已发现 target:

```bash
curl http://127.0.0.1:9090/api/v1/targets
```

或者打开:

```text
http://<prometheus_host>:9090/targets
```

Grafana 面板地址:

```text
http://<prometheus_host>:3000
```

内置两份 SGLang 性能分析 dashboard:

```text
http://<prometheus_host>:3000/d/sglang-worker-metrics/sglang-worker-metrics
http://<prometheus_host>:3000/d/sglang-gateway-metrics/sglang-gateway-metrics
```

`sglang worker metrics` 默认看最近 12 小时，按延迟、latency heatmap、吞吐、队列、KV/cache、PD disaggregation、MFU/带宽、HTTP、grammar/spec/retract、routing key 等维度组织 worker/engine 面板。dashboard 尽量把不同量纲拆到不同面板里，例如 HTTP active requests 不和 req/s 混画，KV transfer speed/size 分开，spec accept rate/length 分开，grammar latency/size 分开，storage pages/bandwidth 分开。最后的 `All SGLang Metrics Browser` 会列出当前时间窗口里实际采到的所有 `sglang_*` metric 名、series 数和选中指标的最新 sample，适合确认本地数据里到底有哪些指标。离线 TSDB 或拷贝下来的历史数据尤其要注意时间窗口，窗口太短会显示 `No data`。

`sglang gateway metrics` 按 `sgl-model-gateway` 代码里的 HTTP、Router、Worker、Worker Resilience、Discovery、MCP 分区组织 gateway 面板，主要使用 `smg_*` 指标。

MFU 面板是由 `sglang_estimated_flops_per_gpu_total` 派生出来的:

```text
Estimated MFU = measured TFLOP/s per GPU / selected GPU theoretical peak TFLOP/s
```

dashboard 顶部提供 `gpu peak TFLOP/s` 变量，默认是 `H20 BF16/FP16 dense = 148`。如果后续换 GPU 或想按 FP8/INT8 峰值估算，可以在 Grafana 顶部变量里切换。

注意: `/api/v1/targets?state=active` 只代表当前 Prometheus 正在采集的 target。如果你加载的是本地历史 TSDB，或者现在 HTTP SD 没有返回 target，`activeTargets` 可能是空的，但历史指标仍然可以通过 PromQL 查到。

注意: `sglang_utilization` 不是 DCGM/NVML 的 GPU 硬件利用率，而是 SGLang 原始上报的调度压力指标。当前代码只有在 `max_running_requests_under_SLO` 存在且大于 0 时才会更新它，否则会保持默认 `0`；因此 dashboard 同时展示 `derived token pressure = sglang_token_usage / 0.9`，用来在该字段缺失时观察 KV cache 压力。`sglang_fwd_occupancy` 也不是硬件 profiler 里的 SM occupancy，而是 SGLang device timer 统计的 forward pass GPU 活跃时间占 wall time 的比例，需要 `SGLANG_ENABLE_METRICS_DEVICE_TIMER=true` 才会有有效样本。真正的 GPU 利用率、显存、功耗、带宽等硬件指标应该接 DCGM exporter 或节点侧 GPU exporter。

## 7. 第六步: 打 Prometheus 配置镜像

调试通过后，再把配置打进镜像。

本目录已经提供了镜像构建所需文件:

```text
bootstrap/monitoring/
  Dockerfile
  prometheus.yml
  grafana.ini
  grafana/provisioning/datasources/prometheus.yml
  grafana/provisioning/dashboards/sglang.yml
  grafana/dashboards/sglang-worker-metrics.json
  grafana/dashboards/sglang-gateway-metrics.json
  start.sh
  mock_http_sd.py
  README.md
```

`Dockerfile`:

这里直接基于 Grafana 官方 Ubuntu 镜像 `docker.io/grafana/grafana:13.0.1-ubuntu`，镜像里已经带 Grafana。我们只需要通过 `apt-get install prometheus` 安装 Prometheus，再安装 SSH 和常用排障工具，方便上线后登录容器排查问题。

```dockerfile
FROM docker.io/grafana/grafana:13.0.1-ubuntu

USER root

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    LESSCHARSET=utf-8 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ca-certificates \
    prometheus \
    python3 \
    python3-flask \
    wget curl git cmake lrzsz vim \
    openssh-server \
    tmux \
    htop \
    bwm-ng \
    sysstat \
    sshpass \
    ranger \
    cron \
    tree \
    zsh \
    sudo \
    iproute2 \
    iputils-ping \
    unzip \
    build-essential \
    bc \
    iftop \
    pciutils \
    iotop \
    strace \
    net-tools \
    psmisc && \
    mkdir -p /run/sshd && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /prometheus \
    /grafana/provisioning/datasources \
    /grafana/provisioning/dashboards \
    /grafana/dashboards \
    /grafana/data \
    /grafana/log \
    /grafana/plugins

COPY prometheus.yml /prometheus/prometheus.yml
COPY grafana.ini /grafana/grafana.ini
COPY grafana/provisioning /grafana/provisioning
COPY grafana/dashboards /grafana/dashboards
COPY start.sh /usr/local/bin/start.sh
COPY mock_http_sd.py /prometheus/mock_http_sd.py

RUN chmod +x /usr/local/bin/start.sh /prometheus/mock_http_sd.py

ENTRYPOINT ["/usr/local/bin/start.sh"]
```

构建:

```bash
cd /Users/liyandong/workspace/sglang/experiments/monitoring
docker build -f Dockerfile -t mirrors.tencent.com/yardenli/prometheus:test2 .
```

推送:

```bash
docker push mirrors.tencent.com/yardenli/prometheus:test2
```

上线时由平台使用 `mirrors.tencent.com/yardenli/prometheus:test2` 创建容器，并执行镜像内置的 `/usr/local/bin/start.sh`。平台需要保证 `/mnt/wwfs_deamon/ml_platform/prometheus` 是共享存储目录。Grafana 默认使用镜像内 `/grafana/data`，因为 Grafana 默认 SQLite 数据库不适合直接放在部分共享文件系统上。可按需传入:

```text
PROMETHEUS_CONFIG_FILE=/prometheus/prometheus.yml
SHARED_STORAGE_ROOT=/mnt/wwfs_deamon/ml_platform
PROMETHEUS_DATA_DIR=/mnt/wwfs_deamon/ml_platform/prometheus
PROMETHEUS_RETENTION_TIME=15d
PROMETHEUS_WEB_LISTEN_ADDRESS=0.0.0.0:9090
GRAFANA_DATA_DIR=/grafana/data
GRAFANA_HTTP_PORT=3000
```

如果只是改了 `prometheus.yml` 或启动脚本，也可以重新 build/push 镜像后让平台重启 Prometheus 容器。
