#!/bin/bash

set -x

unset http_proxy
unset https_proxy

HEAD_NODE_ADDRESS=${LOCAL_IP}
echo HEAD_NODE_ADDRESS:${HEAD_NODE_ADDRESS}

HOST=0.0.0.0
PORT=8001
PREFILL_URLS=(
  http://${HEAD_NODE_ADDRESS}:5001
)
DECODE_URLS=(
  http://${HEAD_NODE_ADDRESS}:5002
)
ROUTER_EXTRA_ARGS=()

ROUTER_ARGS=(
  --pd-disaggregation
  --host ${HOST}
  --port ${PORT}
)

for prefill_url in "${PREFILL_URLS[@]}"; do
  ROUTER_ARGS+=(--prefill "${prefill_url}")
done

for decode_url in "${DECODE_URLS[@]}"; do
  ROUTER_ARGS+=(--decode "${decode_url}")
done

ROUTER_ARGS+=("${ROUTER_EXTRA_ARGS[@]}")

python3 -m sglang_router.launch_router "${ROUTER_ARGS[@]}"