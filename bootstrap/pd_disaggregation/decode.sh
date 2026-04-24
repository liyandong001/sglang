#!/bin/bash

set -x

unset http_proxy
unset https_proxy
export TORCHINDUCTOR_CACHE_DIR=/data/taurus/cache_release

# 公共环境变量
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# nccl环境变量
export NCCL_TIMEOUT=2400
export NCCL_SOCKET_IFNAME=bond1
export GLOO_SOCKET_IFNAME=bond1
export NCCL_IB_GID_INDEX=3
export NCCL_IB_SL=3
export NCCL_CHECK_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=0
export NCCL_LL_THRESHOLD=16384
export NCCL_IB_CUDA_SUPPORT=1
export UCX_NET_DEVICES=bond1
export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
export NCCL_COLLNET_ENABLE=0
export SHARP_COLL_ENABLE_SAT=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_IB_TC=160
export NCCL_PXN_DISABLE=0

export SGLANG_MOONCAKE_CUSTOM_MEM_POOL=NVLINK
export MC_FORCE_MNNVL=True
#export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=12
#export SGLANG_DISAGGREGATION_QUEUE_SIZE=4


HEAD_NODE_ADDRESS=${LOCAL_IP}
echo HEAD_NODE_ADDRESS:${HEAD_NODE_ADDRESS}
MODEL_PATH=/sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT
HOST_NUM=1
NODE_INDEX=0
MODEL_NAME=Qwen3.5-35B-A3B-Memstream-SFT
MAX_INPUT_TOKEN_LEN=65536
MAX_OUTPUT_TOKEN_LEN=32768
MAX_MODEL_LEN=`expr $MAX_INPUT_TOKEN_LEN + $MAX_OUTPUT_TOKEN_LEN`
INFERENCE_TP_SIZE=4
MAX_BATCH_SIZE=1024
dtype=bfloat16
HOST=0.0.0.0
PORT=5002
MEM_FRACTION_STATIC=0.9
WATCH_DOG_TIMEOUT=100
BASE_GPU_ID=4
EXTRA_PARAM="--trust-remote-code --reasoning-parser qwen3 --mamba-full-memory-ratio 0.95 "
DISAGGREGATION_BOOTSTRAP_PORT=8000  # 要和prefill保持一致
DISAGGREGATION_TRANSFER_BACKEND=mooncake
DISAGGREGATION_IB_DEVICE=${NCCL_IB_HCA}

function build_cuda_graph_bs_list {
    local max_batch_size=$1
    local cuda_graph_bs_list=""

    if [ -z "${max_batch_size}" ] || [ "${max_batch_size}" -lt 1 ]; then
        return
    fi

    for (( bs=1; bs<=max_batch_size; bs++ ))
    do
        cuda_graph_bs_list+=" ${bs}"
    done

    echo "${cuda_graph_bs_list# }"
}

#if [[ " ${EXTRA_PARAM} " != *" --cuda-graph-bs "* ]]; then
#    CUDA_GRAPH_BS=$(build_cuda_graph_bs_list "${MAX_BATCH_SIZE}")
#    if [ -n "${CUDA_GRAPH_BS}" ]; then
#        EXTRA_PARAM="${EXTRA_PARAM} --cuda-graph-bs ${CUDA_GRAPH_BS}"
#    fi
#fi

python3 -m sglang.launch_server \
  --model-path ${MODEL_PATH} \
  --dist-init-addr ${HEAD_NODE_ADDRESS}:20001 \
  --nnodes ${HOST_NUM} \
  --node-rank ${NODE_INDEX} \
  --trust-remote-code \
  --disaggregation-mode decode \
  --disaggregation-bootstrap-port ${DISAGGREGATION_BOOTSTRAP_PORT} \
  --disaggregation-transfer-backend ${DISAGGREGATION_TRANSFER_BACKEND} \
  --disaggregation-ib-device ${DISAGGREGATION_IB_DEVICE} \
  --base-gpu-id ${BASE_GPU_ID} \
  --served-model-name ${MODEL_NAME} \
  --context-length ${MAX_MODEL_LEN} \
  --tensor-parallel-size ${INFERENCE_TP_SIZE} \
  --max-running-requests ${MAX_BATCH_SIZE} \
  --dtype ${dtype} \
  --host ${HOST} \
  --port ${PORT} \
  --mem-fraction-static ${MEM_FRACTION_STATIC} \
  --watchdog-timeout ${WATCH_DOG_TIMEOUT} \
  ${EXTRA_PARAM} \
  --enable-metrics
# --log-requests