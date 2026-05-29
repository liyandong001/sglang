

export SGLANG_TORCH_PROFILER_DIR=/mnt/wwfs_deamon/ml_platform/profile

# 启动
export SGLANG_TORCH_PROFILER_DIR=/mnt/wwfs_deamon/ml_platform/profile && \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --max-prefill-tokens 32768 \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 256 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5001 \
  --mem-fraction-static 0.88 \
  --watchdog-timeout 300 \
  --reasoning-parser qwen3 \
  --chunked-prefill-size 32768 \
  --disable-radix-cache \
  --enable-metrics \
  --enable-mfu-metrics \
  --disable-cuda-graph \
  --disable-piecewise-cuda-graph


export SGLANG_PROFILE_WITH_STACK=true
export SGLANG_PROFILE_RECORD_SHAPES=true

# 发压 （记得预热多次再采集，不然不准）
# 还有更多参数，并发记得确认好
export SGLANG_TORCH_PROFILER_DIR=/mnt/wwfs_deamon/ml_platform/profile && \
python3 -m sglang.bench_serving \
    --backend sglang-oai-chat \
    --base-url http://29.119.97.111:5001 \
    --model Qwen3.5-35B-A3B-Memstream-SFT \
    --tokenizer /data1/kangninghu/pd-test/Qwen3.5-35B-A3B-Memstream-SFT \
    --dataset-name random-ids \
    --num-prompts 10 \
    --random-input-len 16384 \
    --random-output-len 2048 \
    --random-range-ratio 1 \
    --request-rate inf \
    --max-concurrency 50 \
    --warmup-requests 2 \
    --extra-request-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --output-file /root/bench_reports/20260428_074528/sweep.jsonl \
    --output-details \
    --profile \
    --profile-by-stage \
    --profile-steps 5



# profile prefill节点
export SGLANG_TORCH_PROFILER_DIR=/mnt/wwfs_deamon/ml_platform/profile && \
python3 -m sglang.bench_serving \
    --backend sglang-oai-chat \
    --base-url http://29.119.97.111:3000 \
    --model Qwen3.5-35B-A3B-Memstream-SFT \
    --tokenizer /data1/kangninghu/pd-test/Qwen3.5-35B-A3B-Memstream-SFT \
    --dataset-name random-ids \
    --num-prompts 50 \
    --random-input-len 16384 \
    --random-output-len 2048 \
    --random-range-ratio 1 \
    --request-rate inf \
    --max-concurrency 10 \
    --warmup-requests 2 \
    --extra-request-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --output-file ./sweep.jsonl \
    --output-details \
    --profile \
    --profile-by-stage \
    --profile-stages prefill \
    --profile-steps 2 \
    --pd-separated \
    --profile-prefill-url http://29.119.97.111:5001


# profile decode 节点
export SGLANG_TORCH_PROFILER_DIR=/mnt/wwfs_deamon/ml_platform/profile && \
python3 -m sglang.bench_serving \
    --backend sglang-oai-chat \
    --base-url http://29.119.97.111:3000 \
    --model Qwen3.5-35B-A3B-Memstream-SFT \
    --tokenizer /data1/kangninghu/pd-test/Qwen3.5-35B-A3B-Memstream-SFT \
    --dataset-name random-ids \
    --num-prompts 50 \
    --random-input-len 16384 \
    --random-output-len 2048 \
    --random-range-ratio 1 \
    --request-rate inf \
    --max-concurrency 10 \
    --warmup-requests 2 \
    --extra-request-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
    --output-file ./sweep.jsonl \
    --output-details \
    --profile \
    --profile-by-stage \
    --profile-stages decode \
    --profile-steps 2 \
    --pd-separated \
    --profile-prefill-url http://29.119.97.104:5002



##  可以用更加精细的api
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

