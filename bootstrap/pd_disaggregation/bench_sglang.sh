#!/bin/bash

# 说明：
# 1. 关闭 prefix cache 需要在服务启动命令里加 --disable-radix-cache，bench_serving 本身没有这个开关。
# 2. 只压 D 节点时，decode 服务要把 --disaggregation-transfer-backend 改成 fake，然后 bench 命令加 --fake-prefill。
# 3. `random` 会去采样 ShareGPT，离线环境请使用 `random-ids`，避免联网下载数据集。

# 一体化 sglang 启动命令（先单独执行，服务起来后再执行下面的 bench）
python3 -m sglang.launch_server \
 --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
 --nnodes 1 \
 --node-rank 0 \
 --trust-remote-code \
 --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
 --max-prefill-tokens 65536 \
 --context-length 98304 \
 --tensor-parallel-size 4 \
 --max-running-requests 256 \
 --dtype bfloat16 \
 --host 0.0.0.0 \
 --port 30000 \
 --mem-fraction-static 0.7 \
 --watchdog-timeout 100 \
 --reasoning-parser qwen3 \
 --disable-radix-cache \
 --enable-metrics \
 --chunked-prefill-size 16384


# 512
# --log-requests


# 为了尽量打满 GPU：
# 1. `--request-rate inf` 直接 burst 发压，避免 16 req/s 成为瓶颈。
# 2. `--max-concurrency` 尽量对齐服务端 `--max-running-requests`。
# 3. 既然要走 chat message 形式，就使用 `--backend sglang-oai-chat`，不要再带 `--tokenize-prompt`。
# 4. `--random-range-ratio 1` 让 `--random-input-len` / `--random-output-len` 固定为目标长度，而不是在区间内随机。

# PD 不分离（chat message 格式）
python3 -m sglang.bench_serving \
  --backend sglang-oai-chat \
  --host 29.119.97.114 \
  --port 30000 \
  --model /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dataset-name random-ids \
  --random-input-len 4800 \
  --random-output-len 128 \
  --random-range-ratio 1 \
  --num-prompts 2000 \
  --request-rate inf \
  --max-concurrency 512 \
  --warmup-requests 5 \
  --apply-chat-template \
  --extra-request-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  --output-file bench_non_pd_chat_random_4800_128.jsonl \
  --output-details



python3 -m sglang.bench_serving \
  --backend sglang-oai-chat \
  --host 29.119.97.114 \
  --port 30000 \
  --model Qwen3.5-35B-A3B-Memstream-SFT \
  --tokenizer /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dataset-name random-ids \
  --random-input-len 8192 \
  --random-output-len 128 \
  --random-range-ratio 1 \
  --num-prompts 2000 \
  --request-rate inf \
  --max-concurrency 1024 \
  --warmup-requests 5 \
  --apply-chat-template \
  --extra-request-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  --output-file bench_non_pd_chat_random_4800_128.jsonl \
  --output-details



# 启动命令
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.114:20001 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1 \
  --base-gpu-id 0 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 3000 \
  --mem-fraction-static 0.7 \
  --watchdog-timeout 100 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.95 \
  --disable-radix-cache \
  --enable-metrics


# 只压 D 节点（chat message 格式）
python3 -m sglang.bench_serving \
  --backend sglang-oai-chat \
  --host 29.119.97.114 \
  --port 3000 \
  --model /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --dataset-name random-ids \
  --random-input-len 4800 \
  --random-output-len 128 \
  --random-range-ratio 1 \
  --num-prompts 5000 \
  --request-rate inf \
  --max-concurrency 50 \
  --warmup-requests 5 \
  --fake-prefill \
  --apply-chat-template \
  --extra-request-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
  --output-file bench_decode_only_chat_random_4800_128.jsonl \
  --output-details