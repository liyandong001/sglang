# Qwen3.5-35B-A3B PD 分离 H20 调优记录
#
# 命名规则：
#   用“实验一/实验二”做排序，名字只保留场景和关键变量，最多 31 个字符。
#   例：p_only_base_c32_ctx98_mr256
#
# 记录方式：
#   1. 启动命令放在 start_commands 下面，保持可直接复制/执行。
#   2. 压测数据放在 press_data_16k_2k/ 文件夹下，不在这个脚本里维护 press_data_16k_2k 块。


# =========================
# start_commands
# =========================

# 实验一：PD 不分离基线性能
# 名字：pd_joint_base_c32_ctx98_mr256
# 目的：压测未做 PD 分离时的整体基线性能，作为后续 P-only/D-only 对照。
# 关键参数：chunked-prefill-size=32768, context-length=98304, TP=4,
#          max-running-requests=256, mem-fraction-static=0.88, disable-radix-cache。
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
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
  --enable-metrics


# 实验二：P-only 基线性能
# 名字：p_only_base_c32_ctx98_mr256
# 目的：只压测 prefill，看 P 节点基线性能。
# 关键参数：chunked-prefill-size=32768, context-length=98304, TP=4,
#          max-running-requests=256, mem-fraction-static=0.88, disable-radix-cache。
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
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
  --enable-metrics


# 实验三：D-only 基线性能
# 名字：d_only_base_ctx98_tp4dp4_mr1024
# 目的：只压测 decode，看 D 节点基线性能。
# 关键参数：disaggregation-mode=decode, transfer-backend=mooncake,
#          context-length=98304, TP=4, DP=4, max-running-requests=1024,
#          mem-fraction-static=0.85, mamba-full-memory-ratio=0.5, disable-radix-cache。
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验四：D-only 4卡 CUDA graph 调优
# 名字：d_cg256_ctx98_tp4dp4_mr1024
# 目的：保持 4 卡 D-only 基线形态，只降低 cuda-graph-max-bs，观察 decode 吞吐和尾延迟变化。
# 关键参数：cuda-graph-max-bs=256, context-length=98304, TP=4, DP=4,
#          max-running-requests=1024, mem-fraction-static=0.85,
#          mamba-full-memory-ratio=0.5, disable-radix-cache。
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --cuda-graph-max-bs 256 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验五：1P1D 联合压测基线
# 名字：pd_1p1d_c32_p192_d1024
# 目的：基于当前 P-only/D-only 最优主线做 1P1D 联合压测，优先验证 180/200/220 并发稳定区间。
# 说明：D 侧沿用 D-only 基线，不使用 cg256；P 侧保持 chunk32k，但把 max-running-requests 收到 192 降低突刺。
#      如果 200/220 稳定，再把 P 侧 max-running-requests 依次扫到 224/256。
#      如果 H20 上 staging Triton 路径遇到 illegal instruction，可临时加 SGLANG_STAGING_USE_TORCH=1 回退。
# 关键参数：P chunked-prefill-size=32768, P max-running-requests=192,
#          D TP=4, D DP=4, D max-running-requests=1024, staging-buffer=on。

# 实验五 / P 节点：staging prefill
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=4096 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --max-prefill-tokens 32768 \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 192 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5001 \
  --mem-fraction-static 0.88 \
  --watchdog-timeout 300 \
  --reasoning-parser qwen3 \
  --chunked-prefill-size 32768 \
  --disable-radix-cache \
  --enable-metrics


# 实验五 / D 节点：DPA decode
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=4096 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics

# 实验六：1P1D P224 + staging 8G
# 名字：pd_1p1d_c32_p224_stg8g
# 目的：部署成本较高时不做逐项微调，组合验证 200/220 并发断崖能否被修复。
# 说明：P 侧 max-running-requests 从 192 提到 224，同时 P/D 两侧 staging pool 从 4096MB 提到 8192MB。
#      如果 200/220 恢复，再回头拆分 P224 和 staging8G 的单独贡献。
#      如果仍然断崖，说明瓶颈更可能在 transfer 接收侧、router 排队或 D 侧 admission，而不是 P 算力。
# 关键参数：P chunked-prefill-size=32768, P max-running-requests=224,
#          D TP=4, D DP=4, D max-running-requests=1024, staging-pool=8192MB。

# 实验六 / P 节点：staging prefill，放宽 P admission 和 staging pool
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --max-prefill-tokens 32768 \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 224 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5001 \
  --mem-fraction-static 0.88 \
  --watchdog-timeout 300 \
  --reasoning-parser qwen3 \
  --chunked-prefill-size 32768 \
  --disable-radix-cache \
  --enable-metrics


# 实验六 / D 节点：沿用实验五 DPA decode，放宽 staging pool
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics



# 实验七：1P1D P256 + staging 8G
# 名字：pd_1p1d_c32_p256_stg8g
# 目的：作为 1P1D 最后一轮组合实验，在实验六稳定 220 的基础上继续放宽 P 侧 admission，寻找 240/256 并发是否还有收益。
# 说明：P 侧 max-running-requests 从 224 提到 256，P/D 两侧 staging pool 保持 8192MB，D 侧保持 DPA decode 不变。
#      建议压测 220/240/256/280；如果 256 QPS 不涨且 P99 首字变差，实验六就是当前更均衡点。
#      如果 256 稳定但 280 断崖，可以把 256 作为 1P1D 当前推荐上限。
# 关键参数：P chunked-prefill-size=32768, P max-running-requests=256,
#          D TP=4, D DP=4, D max-running-requests=1024, staging-pool=8192MB。

# 实验七 / P 节点：staging prefill，P admission 开到 256
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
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
  --enable-metrics


# 实验七 / D 节点：沿用实验六 DPA decode
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics



# 实验八：1P2D P256 + staging 8G
# 名字：pd_1p2d_c32_p256_stg8g
# 目的：验证 P 侧富余算力能否同时喂住两个 4 卡 D，确认 PD 分离在 P 可复用成本模型下的真实收益。
# 说明：P 侧沿用实验七的 P256 + staging8G；D 节点是一台 8 卡机器，拆成两个 4 卡 decode server。
#      D0 使用 GPU 0-3，D1 使用 GPU 4-7；两个 D 使用不同 dist-init-addr 和端口。
#      注意：dist-init 端口会继续占用后续内部端口，两个 decode server 的端口段要拉开，不能用 20001/20002 紧挨着。
#      建议先跑 32/50/80/100/140/180/220，再按 P99 TTFT 卡口和总 QPS 判断是否优于 1P1D/NO PD。
# 关键参数：1P, 2D, P max-running-requests=256,
#          D0 dist-init=20001 port=5002, D1 dist-init=21001 port=5003, staging-pool=8192MB。

# 实验八 / P 节点：1P2D 共享 prefill
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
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
  --enable-metrics


# 实验八 / D0 节点：decode 0，使用 GPU 0-3
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验八 / D1 节点：decode 1，使用 GPU 4-7
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=8192 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:21001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5003 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验八 / router：1P2D
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host 0.0.0.0 \
  --port 3000 \
  --prefill http://29.119.97.111:5001 8000 \
  --decode http://29.119.97.104:5002 \
  --decode http://29.119.97.104:5003 \
  --decode-policy power_of_two



# 实验九：1P2D 稳定排查版
# 名字：pd_1p2d_c32_p128_stg12g
# 目的：实验八在 180 并发出现 WaitingForInput 超时和 router 熔断后，先降低 P 侧同时在途请求并放大 D 侧 staging 池，验证 1P2D 能否稳定跑起来。
# 说明：P max-running-requests 从 256 收到 128，避免 P 同时堆太多 prefill/KV transfer。
#      D0/D1 staging pool 从 8192MB 提到 12288MB，降低 D 侧 staging ring buffer 反压概率。
#      router 改成 round_robin，避免 power_of_two 在异常状态下偏向某个 D；关闭 circuit breaker，避免一个失败点污染后续 sweep。
#      建议先跑 50/80/100/120/140/160；如果 160 稳定，再单独跑 180。
# 关键参数：1P, 2D, P max-running-requests=128,
#          D0 base-gpu-id=0 port=5002, D1 base-gpu-id=4 port=5003, staging-pool=12288MB。

# 实验九 / P 节点：降低 P admission，先保稳定
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6 \
  --served-model-name Qwen3.5-35B-A3B-Memstream-SFT \
  --max-prefill-tokens 32768 \
  --context-length 98304 \
  --tensor-parallel-size 4 \
  --max-running-requests 128 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5001 \
  --mem-fraction-static 0.88 \
  --watchdog-timeout 300 \
  --reasoning-parser qwen3 \
  --chunked-prefill-size 32768 \
  --disable-radix-cache \
  --enable-metrics


# 实验九 / D0 节点：decode 0，staging pool 12G
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验九 / D1 节点：decode 1，staging pool 12G
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:21001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5003 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验九 / router：1P2D 稳定排查
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host 0.0.0.0 \
  --port 3000 \
  --prefill http://29.119.97.111:5001 8000 \
  --decode http://29.119.97.104:5002 \
  --decode http://29.119.97.104:5003 \
  --decode-policy round_robin \
  --disable-circuit-breaker



# 实验十：1P2D P224 + staging 12G
# 名字：pd_1p2d_c32_p256_stg12g
# 目的：P192 在 140 健康但 160 会卡住；本组继续放宽 P admission，验证 P 的有效上限还能不能右移。
# 说明：P max-running-requests 从 192 提到 224，chunk 保持 32768 不变。
#      D0/D1 staging pool 保持 12288MB；16384MB 在当前 D mem-fraction-static=0.85 下会 OOM。
#      router 继续 round_robin，并关闭 circuit breaker，保持每个并发档结果相对独立。
#      建议先跑 150；如果 150 稳定且 QPS 继续上升，再单独补 160。
# 关键参数：1P, 2D, P chunked-prefill-size=32768, P max-running-requests=256,
#          D0 base-gpu-id=0 port=5002, D1 base-gpu-id=4 port=5003, staging-pool=12288MB。

# 实验十 / P 节点：P admission 中间档
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 29.119.97.111:20000 \
  --nnodes 1 \
  --node-rank 0 \
  --trust-remote-code \
  --disaggregation-mode prefill \
  --disaggregation-bootstrap-port 8000 \
  --disaggregation-transfer-backend mooncake \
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
  --enable-metrics


# 实验十 / D0 节点：decode 0，staging pool 12G
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:20001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5002 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验十 / D1 节点：decode 1，staging pool 12G
SGLANG_DISAGG_STAGING_BUFFER=1 \
SGLANG_DISAGG_STAGING_BUFFER_SIZE_MB=256 \
SGLANG_DISAGG_STAGING_POOL_SIZE_MB=12288 \
python3 -m sglang.launch_server \
  --model-path /sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
  --dist-init-addr 127.0.0.1:21001 \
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
  --data-parallel-size 4 \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --load-balance-method round_robin \
  --max-running-requests 1024 \
  --dtype bfloat16 \
  --host 0.0.0.0 \
  --port 5003 \
  --mem-fraction-static 0.85 \
  --watchdog-timeout 100 \
  --reasoning-parser qwen3 \
  --mamba-full-memory-ratio 0.5 \
  --disable-radix-cache \
  --enable-metrics


# 实验十 / router：1P2D P224
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host 0.0.0.0 \
  --port 3000 \
  --prefill http://29.119.97.111:5001 8000 \
  --decode http://29.119.97.104:5002 \
  --decode http://29.119.97.104:5003 \
  --decode-policy round_robin \
  --disable-circuit-breaker



# router：默认版
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host 0.0.0.0 \
  --port 3000 \
  --prefill http://29.119.97.111:5001 \
  --decode http://29.119.97.104:5002


###############################################################################
# 汇报摘要：PD 分离成本与性能收益（IN16K / OUT2K）
#
# 口径：
# - NO PD：4 卡单实例；1P1D：P 4 卡 + D 4 卡，均为 H20 TP4。
# - 对比点：NO PD 取 256 并发；1P1D 取当前稳定最好点 220 并发。
# - P-only 用于估算 P 节点富余，不直接等同线上可复用上限。
#
# 性能收益：
# - NO PD：1.1847 QPS，2426 output tok/s，TPOT 69.54ms，P99 TTFT 77.27s。
# - 1P1D：2.2594 QPS，4627 output tok/s，TPOT 27.33ms，P99 TTFT 69.74s。
# - 结论：总吞吐约 1.91x（+91%），输出吞吐约 1.91x，TPOT 降低约 61%。
#
# 成本口径：
# - 按全量物理卡计：NO PD = 0.296 QPS/卡；1P1D = 0.282 QPS/卡，基本打平。
# - P-only 上限约 53.9K input tok/s；1P1D 消耗约 37.0K input tok/s。
# - P-only 理论口径下，1P1D 的 P 使用率约 68.7%，但这个会高估实际可复用空间。
# - 1P2D 探针实测可到约 44.1K input tok/s，说明真实 PD 链路下 P 有效上限约为 P-only 的 81.8%。
# - 因此按真实 PD 链路估算，1P1D 的 P 使用率约 37.0K / 44.1K = 84%，可复用富余约 16%。
# - 若按 1P2D 探针口径计等效成本：4D + 4P * 84% = 7.36 卡。
# - 按等效成本计：1P1D = 2.2594 / 7.36 = 0.307 QPS/卡，比 NO PD 约 +4%。
#
# 汇报结论：
# - PD 分离能把该场景总吞吐接近翻倍，并显著改善流式 decode 速度。
# - 单纯按 8 张物理卡独占计成本，性价比基本打平；按真实 PD 探针口径，成本效率小幅提升。
# - P 节点确实有富余，但不是 P-only 口径的 31%；更保守可汇报为约 16% 可复用空间。
# - 后续应按 xP/yD 实测配比继续评估 P 共享收益，避免按 P-only 上限线性外推。
###############################################################################
