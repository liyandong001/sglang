# WW Platform Docker

这个目录保存企微平台自定义镜像相关文件。

上游开源自带的镜像构建文件仍放在 `docker/`，这里专门放我们平台自己的 Dockerfile、构建命令和运维备忘，避免后续合并上游分支时反复冲突。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `Dockerfile.dev` | 开发/验证镜像。基于平台 runtime base 镜像，安装常用调试工具，并把当前仓库代码 `COPY` 到镜像内，用于“改了代码后快速覆盖代码”的测试场景。 |

## 版本号

查看当前仓库版本 tag:

```bash
python3 python/tools/get_version_tag.py --tag-only
```

镜像 tag 建议包含 SGLang 版本、commit 描述、CUDA 版本和用途:

```text
mirrors.tencent.com/yardenli/sglang:<sglang-version>-runtime-cu129-base
mirrors.tencent.com/yardenli/sglang:<sglang-version>-runtime-cu129-dev
mirrors.tencent.com/yardenli/sglang:<sglang-version>-runtime-cu129-test<N>
```

## Base 镜像

Base 镜像仍使用上游 `docker/Dockerfile` 构建，只把构建命令记录在这里。

```bash
docker build --no-cache \
  -f docker/Dockerfile \
  --build-arg BRANCH_TYPE=local \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-base \
  .
```

进入镜像检查:

```bash
docker run -it \
  --security-opt seccomp=unconfined \
  --network=host \
  --entrypoint /bin/bash \
  mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-base
```

推送镜像:

```bash
docker push mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-base
```

历史参考:

```bash
docker build --no-cache \
  -f docker/Dockerfile \
  --build-arg BRANCH_TYPE=local \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu129-base \
  .
```

## Dev 镜像

`Dockerfile.dev` 用于从 base 镜像派生开发镜像。它会安装常用调试工具，并把当前工作区代码拷进 `/sgl-workspace/sglang`。

构建:

```bash
docker build \
  --network=host \
  -f docker-ww-platform/Dockerfile.dev \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-test3 \
  .
```

进入镜像检查:

```bash
docker run -it \
  --security-opt seccomp=unconfined \
  --network=host \
  --entrypoint /bin/bash \
  mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-test3
```

推送:

```bash
docker push mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-test3
```

历史参考:

```bash
docker build \
  --network=host \
  -f docker-ww-platform/Dockerfile.dev \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu12.9-test3 \
  .
```

## 常用维护命令

停止并删除本机所有容器:

```bash
docker ps -aq | xargs -r docker stop
docker ps -aq | xargs -r docker rm -f
```

进入太极参考镜像:

```bash
docker run -it \
  --security-opt seccomp=unconfined \
  --network=host \
  --entrypoint /bin/bash \
  mirrors.tencent.com/taiji/taiji_serving_sglang_v0.5.9:20260224_cuda12.9_ubuntu24.04
```

## 数据和模型备忘

下载数据集和模型:

```bash
huggingface-cli download \
  --repo-type dataset \
  weqweasdas/preference_dataset_mixture2_and_safe_pku \
  --local-dir /data1/yardenli/model_download/preference_dataset_mixture2_and_safe_pku

huggingface-cli download \
  --repo-type model \
  Qwen/Qwen3.5-27B \
  --local-dir /data1/yardenli/model_download/Qwen3.5-27B
```

拷贝模型:

```bash
python /mnt/wwfs_deamon/workspace/multithread_copy.py \
  /mnt/wwfs_deamon/ww-ai-platform/experiments/Qwen3.5-35B-A3B-Memstream-SFT-V2_2_0416/hf_checkpoints/global_step_1713 \
  Qwen3.5-35B-A3B-Memstream-SFT
```

## 维护约定

- 不在上游 `docker/` 里新增平台私有 Dockerfile。
- 新增平台镜像时优先放到 `docker-ww-platform/`，并在本 README 记录用途、构建命令和推送 tag。
- 不提交 registry token、账号密码、模型权重、构建缓存和临时日志。
- 命令里的 tag 如果只是历史留档，标到“历史参考”，避免误用成当前推荐镜像。

