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

echo IP_LISTS:${IP_LISTS[@]}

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

SGLANG_ENABLE_UNIFIED_RADIX_TREE=${SGLANG_ENABLE_UNIFIED_RADIX_TREE:-0}
export SGLANG_ENABLE_UNIFIED_RADIX_TREE

function kill_old_process {
    pkill -9 -f "sglang"
}

function run_report {
  # 启动智研agent
  export ZHIYAN_LOG_NAME=triton_server_virtual
  export POD_NAME=$LOCAL_HOSTNAME
  export NODE_IP=$CHIEF_IP
  cd /usr/local/zhiyan-log-agent && bash ./install.sh && cd bin && bash ./restart.sh

  REPORT_CMD="nohup python3 /taiji_serving/metrics_report.py > /dev/null 2>&1 &"
  echo ${REPORT_CMD}
  eval ${REPORT_CMD}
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
    ENABLE_HOST=${17:-0}
    UNIFIED_RADIX_TREE=${18:-0}
    export HOST=0.0.0.0
    export MAX_INPUT_TOKEN_LEN=${MAX_INPUT_TOKEN_LEN}
    export SGLANG_ENABLE_UNIFIED_RADIX_TREE=${UNIFIED_RADIX_TREE}
    unset http_proxy
    unset https_proxy
    export TORCHINDUCTOR_CACHE_DIR=/data/taurus/cache_release
    CPU_MEM_PARAM=""
    if [ "${ENABLE_HOST}" = "1" ]; then
      CPU_MEM_PARAM="--enable-hierarchical-cache"
      CPU_MEM_PARAM+=" --hicache-ratio 2"
      CPU_MEM_PARAM+=" --hicache-io-backend kernel"
      CPU_MEM_PARAM+=" --hicache-mem-layout page_first"
      CPU_MEM_PARAM+=" --hicache-write-policy write_through"
      CPU_MEM_PARAM+=" --page-size 64"
    fi

    # 创建日志目录
    mkdir -p /data/taurus/triton-server/bin/

    if [ ${array_length} -eq 1 ]; then
      START_CMD="nohup python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --nnodes ${HOST_NUM} \
        --node-rank ${NODE_INDEX} \
        --trust-remote-code \
        --served-model-name ${MODEL_NAME} \
        --max-prefill-tokens ${MAX_INPUT_TOKEN_LEN} \
        --context-length ${MAX_MODEL_LEN} \
        --tensor-parallel-size ${INFERENCE_TP_SIZE} \
        --max-running-requests ${MAX_BATCH_SIZE} \
        --dtype ${dtype} \
        --host ${HOST} \
        --port ${PORT} \
        --mem-fraction-static ${MEM_FRACTION_STATIC} \
        --watchdog-timeout ${WATCH_DOG_TIMEOUT} \
        --enable-metrics \
        --enable-mfu-metrics \
        --enable-cache-report \
        --log-requests \
        --log-requests-level 1 \
        --enable-request-time-stats-logging \
        ${CPU_MEM_PARAM} \
        ${EXTRA_PARAM} \
        > /data/taurus/triton-server/bin/run.log 2>&1 &"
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
      export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_5,mlx5_bond_3,mlx5_bond_7
      NCCL_IB_HCA+=,mlx5_bond_4,mlx5_bond_8,mlx5_bond_2,mlx5_bond_6
      export NCCL_COLLNET_ENABLE=0
      export SHARP_COLL_ENABLE_SAT=0
      export NCCL_NET_GDR_LEVEL=2
      export NCCL_IB_QPS_PER_CONNECTION=4
      export NCCL_IB_TC=160
      export NCCL_PXN_DISABLE=0
      START_CMD="nohup python3 -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --dist-init-addr ${HEAD_NODE_ADDRESS}:20000 \
        --nnodes ${HOST_NUM} \
        --node-rank ${NODE_INDEX} \
        --trust-remote-code \
        --served-model-name ${MODEL_NAME} \
        --max-prefill-tokens ${MAX_INPUT_TOKEN_LEN} \
        --context-length ${MAX_MODEL_LEN} \
        --tensor-parallel-size ${INFERENCE_TP_SIZE} \
        --max-running-requests ${MAX_BATCH_SIZE} \
        --dtype ${dtype} \
        --host ${HOST} \
        --port ${PORT} \
        --mem-fraction-static ${MEM_FRACTION_STATIC} \
        --watchdog-timeout ${WATCH_DOG_TIMEOUT} \
        --enable-metrics \
        --enable-mfu-metrics \
        --enable-cache-report \
        --log-requests \
        --log-requests-level 1 \
        --enable-request-time-stats-logging \
        ${CPU_MEM_PARAM} \
        ${EXTRA_PARAM} \
        > /data/taurus/triton-server/bin/run.log 2>&1 &"
    fi
    echo ${START_CMD}
    eval ${START_CMD}
}

# 杀死上一实例残余 sglang 进程
for (( i=0; i<${array_length}; i++ ))
do
    addr=${IP_LISTS[$i]}
    REMOTE_CMD="$(
        typeset -f kill_old_process
        echo "kill_old_process"
    )"
    ssh "${addr}" "${REMOTE_CMD}"
done

sleep 10

# 兼容 EXTRA_PARAM 和 EXTRA_PARAMS 两种变量名
if [ -n "${EXTRA_PARAMS}" ]; then
    EXTRA_PARAM="${EXTRA_PARAMS}"
fi

# 额外参数EXTRA_PARAM 用base64编码
EXTRA_PARAM_B64=$(echo -n "$EXTRA_PARAM" | base64)

# 启动智研agent上报，日志采集
run_report

# 启动服务
for (( i=0; i<${array_length}; i++ ))
do
    addr=${IP_LISTS[$i]}
    REMOTE_CMD="$(
        typeset -f run_server
        echo "run_server \
          ${HEAD_NODE_ADDRESS} \
          ${i} \
          ${MODEL_NAME} \
          ${MAX_MODEL_LEN} \
          ${INFERENCE_TP_SIZE} \
          ${MAX_BATCH_SIZE} \
          ${dtype} \
          ${PORT} \
          ${MODEL_PATH} \
          ${MEM_FRACTION_STATIC} \
          ${MAX_INPUT_TOKEN_LEN} \
          ${WATCH_DOG_TIMEOUT} \
          ${NCCL_TIMEOUT} \
          ${HOST_NUM} \
          ${array_length} \
          '${EXTRA_PARAM_B64}' \
          ${ENABLE_HOST:-0} \
          '${SGLANG_ENABLE_UNIFIED_RADIX_TREE:-0}'"
    )"
    ssh "${addr}" "${REMOTE_CMD}"
done

while [ 1 == 1 ]
do
    sleep 600000
done
