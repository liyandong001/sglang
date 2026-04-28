
# P 启动命令
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.114:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --max-prefill-tokens 65536 \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 256 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5001 \
  --mem-fraction-static 0.90 \
  --watchdog-timeout 100 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --chunked-prefill-size 65536 \
  --disable-radix-cache \
  --enable-metrics

# decode 0
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20001 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --base-gpu-id 0 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --watchdog-timeout 100 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --enable-metrics \
  --mem-fraction-static 0.85 \
  --mamba-full-memory-ratio 0.5 \
  --max-running-requests 512 \
  --num-reserved-decode-tokens 64

#  --mamba-full-memory-ratio 0.85 \
#  --mem-fraction-static 0.7 \
#  --max-running-requests 1024

  
# decode 1
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20002 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --base-gpu-id 4 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5003 \
  --watchdog-timeout 100 \
  --watchdog-timeout 100 \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --enable-metrics \
  --mem-fraction-static 0.85 \
  --mamba-full-memory-ratio 0.5 \
  --max-running-requests 512 \
  --num-reserved-decode-tokens 64


# router
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host 0.0.0.0 \
  --port 3000 \
  --prefill http://29.119.97.114:5001 \
  --decode http://29.119.97.111:5002 \
  --decode http://29.119.97.111:5003