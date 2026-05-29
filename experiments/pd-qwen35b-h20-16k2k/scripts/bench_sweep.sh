#!/bin/bash
# =============================================================================
# 压力阶梯压测 + 自动生成报告（一键）
# -----------------------------------------------------------------------------
# 做了什么：
#   1) 按 CONCURRENCIES 数组里列出的并发档位，逐档跑 sglang.bench_serving
#   2) bench_serving 对 --output-file 是【追加写】，所以 N 档 → N 行 JSONL
#   3) 全部跑完后，自动调 bench_report.py 渲染成 Markdown / CSV / HTML 报告
#
# 使用（远程服务器上）：
#   # 1) 改下面 VARIABLES 段（BASE_URL / MODEL / TOKENIZER / 档位数组）
#   # 2) 赋执行权限 + 跑起来
#   chmod +x scripts/bench_sweep.sh
#   bash scripts/bench_sweep.sh
#
#   # 3) 跑完后会产出：
#   #    <OUT_DIR>/sweep.jsonl        ← 原始数据（每档一行）
#   #    <OUT_DIR>/sweep_report.md    ← Markdown 报告
#   #    <OUT_DIR>/sweep_report.csv   ← Excel 友好
#   #    <OUT_DIR>/sweep_report.html  ← 浏览器打开看
#   #    <OUT_DIR>/logs/concurrency_<N>.log ← 每档的完整 stdout 日志
#
# 失败安全：
#   - 单档位失败不会让整个 sweep 崩掉（失败会记录到 FAILED_LEVELS）
#   - 最终即使有档位失败，只要至少一档成功，仍然会生成报告
# =============================================================================

# 注：这里故意不用 `set -e`，因为我们希望单档位失败时继续跑下一档
set -uo pipefail

# ----- 离线模式：禁止 transformers / huggingface_hub 去联网 -----
# 为什么需要？bench_serving 里 check_chat_template(args.model) 会用 args.model
# 当作 HF Hub 的 repo_id 去 HEAD https://huggingface.co/...。如果服务器没外网，
# 它会重试 5 次（每次 1-30s），虽然最终会 fallback 但每档都会白白等上 1 分钟。
# 设置这几个环境变量后，transformers 只用本地缓存/路径，不会发任何 HTTP 请求。
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
rm -rf ./bench_reports

# =============================================================================
# VARIABLES —— 按你的真实环境修改
# =============================================================================
BASE_URL="http://29.119.97.111:3000" # 你的IP 和端口
# MODEL:      要和服务端 --served-model-name 一致（HTTP 请求 payload 里的 "model"）
# TOKENIZER:  本地 tokenizer 路径（用来在客户端算 token 数）
MODEL="Qwen3.5-35B-A3B-Memstream-SFT"
TOKENIZER="/sgl-workspace/sglang/Qwen3.5-35B-A3B-Memstream-SFT"
BACKEND="sglang-oai-chat"

DATASET_NAME="random-ids"
NUM_PROMPTS=400
RANDOM_INPUT_LEN=16384
RANDOM_OUTPUT_LEN=2048  #2048
RANDOM_RANGE_RATIO=1

WARMUP=5
EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'

# 阶梯压力档位（按需修改）
# 建议：从小到大，覆盖"远未饱和 / 饱和点附近 / 明显过载" 三段
CONCURRENCIES=(320 360 400 440)

# 档位之间冷却秒数（让上一档尾包处理完，服务回归稳态）
COOLDOWN_SECONDS=10

# 输出目录：以时间戳命名，避免重复跑互相覆盖
RUN_TAG="$(date +%Y%m%d_%H%M%S)"

# bench_report.py 的路径（绝对路径最稳；若留空脚本会在 PATH/仓库里自己找）
# 典型：
#   /sgl-workspace/sglang/python/sglang/bench_report.py
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_SCRIPT="${REPORT_SCRIPT:-${SCRIPT_DIR}/bench_report.py}"

# =============================================================================
# 准备工作
# =============================================================================
# 注意：我们【不再 cd 到 sglang 仓库根目录】，而是就在当前执行目录生成报告。
# 这样不管你把脚本放在哪（/root/run.sh / ./bench_sweep.sh / 仓库里），
# 产物都落在"你执行命令的那个目录"下的 bench_reports/<时间戳>/，不会迷路。
WORK_DIR="$(pwd)"
OUT_DIR="${WORK_DIR}/bench_reports/${RUN_TAG}"
OUTPUT_FILE="${OUT_DIR}/sweep-li.jsonl"
LOG_DIR="${OUT_DIR}/logs"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

# 把本次 sweep 的配置留档（便于事后复现）
CONFIG_SNAPSHOT="${OUT_DIR}/run_config.txt"
{
  echo "# Bench sweep run config"
  echo "RUN_TAG=${RUN_TAG}"
  echo "DATE=$(date '+%Y-%m-%d %H:%M:%S')"
  echo "HOST=$(hostname)"
  echo "WORK_DIR=${WORK_DIR}"
  echo ""
  echo "BASE_URL=${BASE_URL}"
  echo "MODEL=${MODEL}"
  echo "TOKENIZER=${TOKENIZER}"
  echo "BACKEND=${BACKEND}"
  echo "DATASET_NAME=${DATASET_NAME}"
  echo "NUM_PROMPTS=${NUM_PROMPTS}"
  echo "RANDOM_INPUT_LEN=${RANDOM_INPUT_LEN}"
  echo "RANDOM_OUTPUT_LEN=${RANDOM_OUTPUT_LEN}"
  echo "RANDOM_RANGE_RATIO=${RANDOM_RANGE_RATIO}"
  echo "WARMUP=${WARMUP}"
  echo "EXTRA_BODY=${EXTRA_BODY}"
  echo "CONCURRENCIES=(${CONCURRENCIES[*]})"
  echo "COOLDOWN_SECONDS=${COOLDOWN_SECONDS}"
} > "${CONFIG_SNAPSHOT}"

echo "=============================================================="
echo "  Bench Sweep"
echo "  RUN_TAG:       ${RUN_TAG}"
echo "  OUT_DIR:       ${OUT_DIR}"
echo "  OUTPUT_FILE:   ${OUTPUT_FILE}"
echo "  Levels:        ${CONCURRENCIES[*]}"
echo "  Config saved:  ${CONFIG_SNAPSHOT}"
echo "  HF offline:    HF_HUB_OFFLINE=${HF_HUB_OFFLINE}, TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE}"
echo "=============================================================="

# =============================================================================
# 检查服务连通性（失败就直接停，避免空跑半小时才发现 URL 错了）
# =============================================================================
echo ""
echo "[PRECHECK] Probing ${BASE_URL}/v1/models ..."
if ! curl -sSf --max-time 10 "${BASE_URL}/v1/models" > /dev/null 2>&1; then
  echo "[FATAL] Cannot reach ${BASE_URL}/v1/models"
  echo "        Please verify BASE_URL and that the server is ready."
  exit 2
fi
echo "[PRECHECK] OK"

# =============================================================================
# 主循环：逐档压测
# =============================================================================
FAILED_LEVELS=()
SUCCESS_LEVELS=()

for C in "${CONCURRENCIES[@]}"; do
  echo ""
  echo "=============================================================="
  echo "[SWEEP] max-concurrency = ${C}   ($(date '+%H:%M:%S'))"
  echo "=============================================================="

  LOG_FILE="${LOG_DIR}/concurrency_${C}.log"

  # 注意：把日志 tee 到文件 + 终端。set +e 让命令失败不会退出整个脚本
  python3 -m sglang.bench_serving \
    --backend "$BACKEND" \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --tokenizer "$TOKENIZER" \
    --dataset-name "$DATASET_NAME" \
    --num-prompts "$NUM_PROMPTS" \
    --random-input-len "$RANDOM_INPUT_LEN" \
    --random-output-len "$RANDOM_OUTPUT_LEN" \
    --random-range-ratio "$RANDOM_RANGE_RATIO" \
    --request-rate inf \
    --max-concurrency "$C" \
    --warmup-requests "$WARMUP" \
    --extra-request-body "$EXTRA_BODY" \
    --output-file "$OUTPUT_FILE" \
    --output-details \
    --fake-prefill \
    2>&1 | tee "${LOG_FILE}"

  # 注意：上面走了 pipe，要看 PIPESTATUS[0] 才是 python 的真实退出码
  RC=${PIPESTATUS[0]}
  if [ "$RC" -ne 0 ]; then
    echo "[WARN] concurrency=${C} exited with code ${RC}. Log: ${LOG_FILE}"
    FAILED_LEVELS+=("${C}(rc=${RC})")
  else
    SUCCESS_LEVELS+=("${C}")
    echo "[OK]   concurrency=${C} done."
  fi

  echo "[SWEEP] Cooling down ${COOLDOWN_SECONDS}s ..."
  sleep "${COOLDOWN_SECONDS}"
done

# =============================================================================
# 收尾：自动生成报告
# =============================================================================
echo ""
echo "=============================================================="
echo "[SUMMARY]"
echo "  Success levels: ${SUCCESS_LEVELS[*]:-<none>}"
echo "  Failed  levels: ${FAILED_LEVELS[*]:-<none>}"
echo "  Raw JSONL:      ${OUTPUT_FILE}"
echo "=============================================================="

if [ ! -s "${OUTPUT_FILE}" ]; then
  echo "[FATAL] No data was produced in ${OUTPUT_FILE}. Skipping report."
  exit 3
fi

if [ ! -f "${REPORT_SCRIPT}" ]; then
  echo "[WARN] Report script not found: ${REPORT_SCRIPT}"
  echo "       You can still render the report manually later:"
  echo "         python3 ${REPORT_SCRIPT} ${OUTPUT_FILE} --md <out>.md --csv <out>.csv --html <out>.html"
  exit 0
fi

echo ""
echo "[REPORT] Rendering report..."
python3 "${REPORT_SCRIPT}" "${OUTPUT_FILE}" \
  --md   "${OUT_DIR}/sweep_report.md" \
  --csv  "${OUT_DIR}/sweep_report.csv" \
  --html "${OUT_DIR}/sweep_report.html"

RC_REPORT=$?
if [ "$RC_REPORT" -eq 0 ]; then
  echo ""
  echo "=============================================================="
  echo "  ✔ DONE"
  echo "  Output directory: ${OUT_DIR}"
  echo "    - sweep.jsonl          (raw data, one line per level)"
  echo "    - sweep_report.md      (Markdown report)"
  echo "    - sweep_report.csv     (Excel friendly)"
  echo "    - sweep_report.html    (open in browser)"
  echo "    - run_config.txt       (reproducibility snapshot)"
  echo "    - logs/concurrency_*.log (per-level full stdout)"
  echo "=============================================================="
else
  echo "[WARN] Report rendering failed (rc=${RC_REPORT}). Raw data kept at ${OUTPUT_FILE}."
  exit 4
fi

# 如果有失败档位，最终用非 0 码退出，CI / 监控可以捕获
if [ "${#FAILED_LEVELS[@]}" -ne 0 ]; then
  echo "[NOTE] Finished with ${#FAILED_LEVELS[@]} failed level(s): ${FAILED_LEVELS[*]}"
  exit 5
fi
exit 0
