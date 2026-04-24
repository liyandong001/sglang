
## 拷贝模型
```
python /mnt/wwfs_deamon/workspace/multithread_copy.py \
 /mnt/wwfs_deamon/ww-ai-platform/experiments/Qwen3.5-35B-A3B-Memstream-SFT-V2_2_0416/hf_checkpoints/global_step_1713 \
 Qwen3.5-35B-A3B-Memstream-SFT


python /data1/yardenli/model_copy/multithread_copy.py /data1/yardenli/model_download/Qwen3.5-35B-A3B Qwen3.5-35B-A3B-Memstream-SFT

python /mnt/wwfs_deamon/workspace/multithread_copy.py \
 /mnt/wwfs_deamon/ww-ai-platform/experiments/Qwen3.5-35B-A3B-Memstream-SFT-V2_2_0416/hf_checkpoints/global_step_1713 \
 Qwen3.5-35B-A3B-Memstream-SFT

```

## router 服务
```
docker run -itd --security-opt seccomp=unconfined --gpus all --name sglang-yardenli --shm-size=128g \
    --network=host -v /data1:/data1 --entrypoint /bin/bash  \
     mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu12.9-test1

```

## 监控
```
curl http://127.0.0.1:5001/metrics
curl http://127.0.0.1:5002/metrics

while true; do date '+%F %T'; curl -s "http://127.0.0.1:5001/v1/loads?include=disagg&format=prometheus" | egrep 'sglang_disagg_(kv_transfer_speed_gb_s|kv_transfer_latency_ms|prefill_prealloc_queue_reqs|prefill_inflight_queue_reqs)'; echo; sleep 2; done
```