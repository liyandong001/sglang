#!/bin/bash
# 必须保留
set -x

# 读取节点IP列表
IFS=',' read -r -a IP_LISTS <<< "${NODE_IP_LIST}"
array_length=${#IP_LISTS[@]}

for (( i=0; i<${array_length}; i++ ))
do
    addr=${IP_LISTS[$i]}
    IP_LISTS[$i]=${addr%%:*}
done

echo "IP_LISTS:${IP_LISTS[*]}"

HEAD_NODE_ADDRESS=${LOCAL_IP}
echo HEAD_NODE_ADDRESS:${HEAD_NODE_ADDRESS}

MAX_MODEL_LEN=`expr $MAX_INPUT_TOKEN_LEN + $MAX_OUTPUT_TOKEN_LEN`
dtype="bfloat16"
if [ $INFERENCE_DATA_TYPE"X" == "fp16X" ]
then
    dtype="float16"
elif [ $INFERENCE_DATA_TYPE"X" == "fp32X" ]
then
    dtype="float32"
fi

if [ -z "${MEM_FRACTION_STATIC}" ]; then
    MEM_FRACTION_STATIC=0.9
fi

if [ -z "${WATCH_DOG_TIMEOUT}" ]; then
    WATCH_DOG_TIMEOUT=100
fi

if [ -z "${NCCL_TIMEOUT}" ]; then
    NCCL_TIMEOUT=2400
fi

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

function kill_old_process {
    pkill -9 -f "sglang"
}

function run_server {
    ################# 公共环境变量 ######################
    export CUDA_HOME=/usr/local/cuda
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    ###################################################

    HEAD_NODE_ADDRESS=$1
    NODE_INDEX=$2
    MODEL_NAME=$3
    MAX_MODEL_LEN=$4
    INFERENCE_TP_SIZE=$5
    MAX_BATCH_SIZE=$6
    dtype=$7
    PORT=$8
    MODEL_PATH=${9}
    MEM_FRACTION_STATIC=${10}
    MAX_INPUT_TOKEN_LEN=${11}
    WATCH_DOG_TIMEOUT=${12}
    NCCL_TIMEOUT=${13}
    HOST_NUM=${14}
    array_length=${15}
    EXTRA_PARAM=$(echo "${16}" | base64 -d)
    SPEC_V2=${17}
    export HOST=0.0.0.0
    export MAX_INPUT_TOKEN_LEN=${MAX_INPUT_TOKEN_LEN}
    unset http_proxy
    unset https_proxy
    export TORCHINDUCTOR_CACHE_DIR=/data/taurus/cache_release
    if [ -n "${SPEC_V2}" ]; then
        export SGLANG_ENABLE_SPEC_V2=${SPEC_V2}
    fi
    # 创建日志目录
    mkdir -p /sgl-workspace/sglang/

    if [ ${array_length} -eq 1 ]; then
      START_CMD="nohup python3 -m sglang.launch_server --model-path ${MODEL_PATH} --nnodes ${HOST_NUM} --node-rank ${NODE_INDEX} --trust-remote-code --served-model-name ${MODEL_NAME} --max-prefill-tokens ${MAX_INPUT_TOKEN_LEN} --context-length ${MAX_MODEL_LEN} --tensor-parallel-size ${INFERENCE_TP_SIZE} --max-running-requests ${MAX_BATCH_SIZE} --dtype ${dtype} --host ${HOST} --port ${PORT} --mem-fraction-static ${MEM_FRACTION_STATIC} --watchdog-timeout ${WATCH_DOG_TIMEOUT} ${EXTRA_PARAM} --enable-metrics --log-requests > /sgl-workspace/sglang/run.log 2>&1 &"
    else
      export NCCL_TIMEOUT=${NCCL_TIMEOUT}
      export NCCL_SOCKET_IFNAME=bond1
      export GLOO_SOCKET_IFNAME=bond1
      export NCCL_IB_GID_INDEX=3
      export NCCL_IB_SL=3
      export NCCL_CHECK_DISABLE=1
      export NCCL_P2P_DISABLE=0
      export NCCL_IB_DISABLE=0
      export NCCL_LL_THRESHOLD=16384
      export NCCL_IB_CUDA_SUPPORT=1
      export NCCL_SOCKET_IFNAME=bond1
      export UCX_NET_DEVICES=bond1
      export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
      export NCCL_COLLNET_ENABLE=0
      export SHARP_COLL_ENABLE_SAT=0
      export NCCL_NET_GDR_LEVEL=2
      export NCCL_IB_QPS_PER_CONNECTION=4
      export NCCL_IB_TC=160
      export NCCL_PXN_DISABLE=0
      START_CMD="nohup python3 -m sglang.launch_server --model-path ${MODEL_PATH} --dist-init-addr ${HEAD_NODE_ADDRESS}:20000 --nnodes ${HOST_NUM} --node-rank ${NODE_INDEX} --trust-remote-code --served-model-name ${MODEL_NAME} --max-prefill-tokens ${MAX_INPUT_TOKEN_LEN} --context-length ${MAX_MODEL_LEN} --tensor-parallel-size ${INFERENCE_TP_SIZE} --max-running-requests ${MAX_BATCH_SIZE} --dtype ${dtype} --host ${HOST} --port ${PORT} --mem-fraction-static ${MEM_FRACTION_STATIC} --watchdog-timeout ${WATCH_DOG_TIMEOUT} ${EXTRA_PARAM} --enable-metrics --log-requests > /sgl-workspace/sglang/run.log 2>&1 &"
    fi
    echo ${START_CMD}
    eval ${START_CMD}
}

# 杀死上一实例残余 sglang 进程
for (( i=0; i<${array_length}; i++ ))
do
    addr=${IP_LISTS[$i]}
    ssh ${addr} "$(typeset -f kill_old_process); kill_old_process"
done

sleep 10

# 兼容 EXTRA_PARAM 和 EXTRA_PARAMS 两种变量名
if [ -n "${EXTRA_PARAMS}" ]; then
    EXTRA_PARAM="${EXTRA_PARAMS}"
fi

if [[ " ${EXTRA_PARAM} " != *" --cuda-graph-bs "* ]]; then
    CUDA_GRAPH_BS=$(build_cuda_graph_bs_list "${MAX_BATCH_SIZE}")
    if [ -n "${CUDA_GRAPH_BS}" ]; then
        EXTRA_PARAM="${EXTRA_PARAM} --cuda-graph-bs ${CUDA_GRAPH_BS}"
    fi
fi

# 额外参数EXTRA_PARAM 用base64编码
EXTRA_PARAM_B64=$(echo -n "$EXTRA_PARAM" | base64)

# 启动服务
for (( i=0; i<${array_length}; i++ ))
do
    addr=${IP_LISTS[$i]}
    ssh ${addr} "$(typeset -f run_server); run_server ${HEAD_NODE_ADDRESS} ${i} ${MODEL_NAME} ${MAX_MODEL_LEN} ${INFERENCE_TP_SIZE} ${MAX_BATCH_SIZE} ${dtype} ${PORT} ${MODEL_PATH} ${MEM_FRACTION_STATIC} ${MAX_INPUT_TOKEN_LEN} ${WATCH_DOG_TIMEOUT} ${NCCL_TIMEOUT} ${HOST_NUM} ${array_length} '${EXTRA_PARAM_B64}' '${SGLANG_ENABLE_SPEC_V2}'"
done

while [ 1 == 1 ]
do
    sleep 600000
done



: <<'EOF'
使用示例：单机启动 sglang

NODE_IP_LIST=127.0.0.1 \
LOCAL_IP=127.0.0.1 \
MODEL_NAME=Qwen3.5-35B-A3B-Memstream-SFT \
MODEL_PATH=/sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT \
HOST_NUM=1 \
INFERENCE_TP_SIZE=4 \
MAX_BATCH_SIZE=512 \
MAX_INPUT_TOKEN_LEN=65536 \
MAX_OUTPUT_TOKEN_LEN=32768 \
INFERENCE_DATA_TYPE=bf16 \
MEM_FRACTION_STATIC=0.7 \
PORT=30000 \
EXTRA_PARAM="--trust-remote-code --reasoning-parser qwen3" \
bash bootstrap/start.sh

EOF