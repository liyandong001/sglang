## 查看版本
```
python3 python/tools/get_version_tag.py --tag-only

```

## base镜像构建
```

docker build --no-cache \
  -f docker/Dockerfile \
  --build-arg BRANCH_TYPE=local \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-base .
  
========================================================================================
  

docker build --no-cache \
  -f docker/Dockerfile \
  --build-arg BRANCH_TYPE=local \
  -t mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu129-base .

docker run -it --security-opt seccomp=unconfined --network=host --entrypoint /bin/bash  \
    mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu129-base
    
docker push mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu12.9


docker build --no-cache -f docker/Dockerfile \
    -t mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu129-base .
    
```


## 开发镜像构建
```
docker build \
    --network=host -t mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu12.9-test3 -f docker/dev.dockerfile .

docker run -it --security-opt seccomp=unconfined --network=host --entrypoint /bin/bash \
    mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu12.9-test0
docker push mirrors.tencent.com/yardenli/automodel:v0408-test



docker build \
    --network=host -t mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-test3 -f docker/dev.dockerfile .
```


## 下载数据集 go wwaigpuwansvr
```
huggingface-cli download --repo-type dataset weqweasdas/preference_dataset_mixture2_and_safe_pku --local-dir /data1/yardenli/model_download/preference_dataset_mixture2_and_safe_pku

huggingface-cli download --repo-type model Qwen/Qwen3.5-27B --local-dir /data1/yardenli/model_download/Qwen3.5-27B
```


## 停止并且删除所有的docker container
```
docker ps -aq | xargs -r docker stop && docker ps -aq | xargs -r docker rm -f

pkill -9 -f "nemo_automodel.cli.app train_config/Gemma4-26B-A4B-SFT.yaml"


docker run -it --security-opt seccomp=unconfined --network=host --entrypoint /bin/bash \
    mirrors.tencent.com/taiji/taiji_serving_sglang_v0.5.9:20260224_cuda12.9_ubuntu24.04

```

## 拷贝模型
```
python /mnt/wwfs_deamon/workspace/multithread_copy.py \
 /mnt/wwfs_deamon/ww-ai-platform/experiments/Qwen3.5-35B-A3B-Memstream-SFT-V2_2_0416/hf_checkpoints/global_step_1713 \
 Qwen3.5-35B-A3B-Memstream-SFT
```
