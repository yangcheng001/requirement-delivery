#!/usr/bin/env bash
# =============================================================================
# AISBench AgentX 真实环境端到端批量执行脚本（支持后台无人值守运行）
# 适用：已安装 AISBench 与 agentx-harness，且已启动 OpenAI 兼容推理服务的 Linux 服务器
#
# 用例编号沿用 agentx_test_cases.csv：
#   B01  纯 CLI dry-run（单档，公共语料，仅落盘执行计划）
#   B02  多档 dry-run 逐档计划（并发档取 DRY_RUN_LEVELS）
#   B03  公共语料真实 Harness smoke
#   B04  本地语料 hash smoke（未设置 DATASET_PATH 时 SKIP）
#   B05  本地语料 hash 不匹配政策（smoke 继续 / benchmark 拒绝，需 AGENTX_BAD_DATASET）
#   B06  Harness 版本与依赖冲突诊断（需 AGENTX_PY_OLD + AGENTX_PY_CONFLICT）
#   B07  reuse 复用时间戳目录并覆盖原结果
#   B08  失败报告与非零退出
#   B10  secret 全链路明文泄漏检查
#   B11  正式 benchmark 单并发（并发取 BATCH_SIZES 第一档）
#   B13  多档串行执行与档间冷却（并发档取 MULTI_LEVELS）
#   B14  适配层资源开销（RSS/线程/日志管道）
#   B19  配置文件入口 smoke（不传任何 AgentX CLI 参数，校验与纯 CLI 等价）
#   B20  参数真实落地（--agentx-env 注入子进程 / --agentx-bin 自定义入口 / --cooldown）
#   B21  --trust-remote-code 透传（Harness 命令带 --tokenizer-trust-remote-code）
#   B23  agentx_raw 直通（固定公共语料；完整 agentx 命令写在 --agentx-extra-arg；同名产物目录覆盖被忽略并记录，含 console 指标回读）
#   C01  AISBench 与 AgentX 直跑结果一致性（并发取 C01_LEVELS，误差 <= ERROR_LIMIT）
#        对比两侧同名指标：吞吐类取 avg；TTFT/ITL/请求时延/输入输出长度取 avg + p90；
#        总量、request_count、benchmark_duration 受收尾 grace 影响，仅展示不判定
#   C02  AISBench 与 AgentX 直跑耗时对比（并发取 TIMING_CONCURRENCIES）
#   C03  同核数 X86/ARM 架构对比（单机产出本架构 CSV，并发档取 C03_LEVELS）
#
# 约定：
#   - 每个用例在独立子 shell 中执行，日志 logs/<用例>.log、结果 logs/<用例>.result
#   - 每个用例执行前清理自己的输出目录，避免上次残留导致误判
#   - 单条失败 / 超时 / 异常退出都不会中断后续用例；末尾输出汇总并写 summary.txt
#   - 每条命令都有超时保护（CASE_TIMEOUT，默认 7200s），超时强制回收进程组
#
# 用法：
#   bash run_agentx_e2e.sh                     # 全部用例顺序执行
#   bash run_agentx_e2e.sh --only B01 B03 B11  # 只跑指定用例
#   bash run_agentx_e2e.sh --skip C02 C03      # 跳过指定用例
#   bash run_agentx_e2e.sh --clean             # 先清理 WORK_ROOT 下旧的 nightly_* 目录
#   bash run_agentx_e2e.sh --dry-run           # 只打印将要执行的用例
#   bash run_agentx_e2e.sh --list              # 列出用例及说明
#
# 后台夜间执行：
#   nohup setsid bash run_agentx_e2e.sh >/dev/null 2>&1 &
#   tail -f agentx_e2e_runs/nightly_<时间戳>/logs/summary.txt
#
# 说明：语料固定使用 256k 版（服务端上下文不支持全量语料），传其他值也会按 256k 执行。
# 说明：B11 固定使用 benchmark 模式 + BENCH_DURATION（默认 900s），并校验
#       request_count 样本量 >= MIN_SAMPLES（默认 30），避免 smoke 口径个位数样本
#       被当作稳定性结论；32 并发档在 256k 上下文下会打满 KV cache，已从所有用例移除。
# 说明：C01 使用 smoke 模式 + C01_DURATION（默认 900s），默认只跑并发 1 档；
#       默认跑 10 轮，并在第 3 轮、第 10 轮结束各输出一份对比（C01_CHECKPOINTS），
#       中间检查点只记录、不判失败，最终判定以最大轮次（默认 10 轮）为准；
#       并发档为 8 时两端都限制只发 8 条 trace（--agentx-trace-limit /
#       --num-dataset-entries 同口径透传），其余档位沿用 TRACE_LIMIT（默认 4）。
# 说明：C01/C02 在两端每次运行前调用服务端 POST /reset_prefix_cache 清理 KV 前缀缓存，
#       避免上一轮/上一端驻留的前缀污染对比；TIMING_CONCURRENCIES 默认 1，
#       C01_LEVELS 默认只跑并发 1 档；
# 说明：脚本用 LOCK_FILE（默认 /tmp/aisbench_agentx_e2e_<用户>.lock）做单实例锁，
#       同一用户同时只允许一轮 nightly，避免并行压测互相污染指标；
#       确需并行时显式指定不同的 LOCK_FILE 与 WORK_ROOT。
# =============================================================================
set -u
set -o pipefail

# ============================== 可配置项 ==============================
# 以下变量均可通过环境变量覆盖，示例：
#   BASE_URL=http://127.0.0.1:8000 MODEL_NAME=qwen3.8 MODEL_PATH=/mnt/weight/Qwen3.8-27B-w8a8 \
#   AGENTX_PYTHON=/opt/venvs/agentx113/bin/python bash run_agentx_e2e.sh

AISBENCH="${AISBENCH:-ais_bench}"                  # ais_bench 可执行文件
PYTHON_BIN="${PYTHON_BIN:-python3}"                # 脚本内辅助解析用 Python

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"      # 推理服务地址
ENDPOINT="${ENDPOINT:-/v1/chat/completions}"       # Chat Completions 路径
MODEL_NAME="${MODEL_NAME:-qwen3.8}"                 # 服务端模型名，必填
MODEL_PATH="${MODEL_PATH:-/mnt/weight/Qwen3.8-27B-w8a8}"  # 模型/Tokenizer 路径，同时作为 --tokenizer
MODEL_ABBR="${MODEL_ABBR:-qwen3.8}"                # 结果中的模型缩写
DATASET_ABBR="${DATASET_ABBR:-weka_trace}"         # 结果中的数据集缩写

DATASET_VARIANT="${DATASET_VARIANT:-256k}"         # 固定 256k（服务端上下文不支持全量语料）
DATASET_PATH="${DATASET_PATH:-/home/yangcheng/hf_cache/cc-traces-weka-062126-256K}"                   # 本地 traces.jsonl 目录，空则走公共数据集
DATASET_ALIAS="${DATASET_ALIAS:-}"                 # 公共数据集别名，空则按 variant 自动映射
API_KEY="${API_KEY:-}"                             # 服务需要鉴权时填写
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"        # 1 表示追加 --trust-remote-code

AGENTX_PYTHON="${AGENTX_PYTHON:-/home/yangcheng/miniforge3/envs/agentx/bin/python}"  # 装了 agentx-harness 的解释器
AGENTX_BIN="${AGENTX_BIN:-}"                       # agentx 可执行文件，优先级高于 AGENTX_PYTHON
AGENTX_ENV="${AGENTX_ENV:-}"                       # 透传环境变量，分号分隔，如 HF_HUB_OFFLINE=1;NO_PROXY=*

BATCH_SIZES="${BATCH_SIZES:-1}"                    # 并发档位，空格分隔；单档用例取第一档
RUN_MODE="${RUN_MODE:-smoke}"                      # smoke | benchmark
DURATION="${DURATION:-}"                           # 秒；smoke 缺省 60，benchmark 缺省沿用 preset(3600)
TRACE_LIMIT="${TRACE_LIMIT:-}"                     # 仅 smoke 生效，缺省 4
EXTRA_ARG="${EXTRA_ARG:-}"                         # 透传给 agentx profile 的原始参数，赋值时整段用单引号，如 EXTRA_ARG='{ --log-level INFO }'
COOLDOWN="${COOLDOWN:-5}"                          # 两次运行之间的等待秒数

REPEATS="${REPEATS:-3}"                            # C03 等用例的重复次数（C01 由 C01_CHECKPOINTS 控制）
C01_CHECKPOINTS="${C01_CHECKPOINTS:-3 10}"         # C01 对比检查点轮次（空格分隔、严格递增）
ERROR_LIMIT="${ERROR_LIMIT:-1.0}"                  # C01 允许的相对误差百分比
C01_LEVELS="${C01_LEVELS:-1}"                      # C01 一致性对比的并发档（空格分隔）
BENCH_DURATION="${BENCH_DURATION:-900}"            # B11 正式 benchmark 时长（秒）
C01_DURATION="${C01_DURATION:-900}"                # C01 一致性对比 smoke 时长（秒）
RESET_PREFIX_CACHE="${RESET_PREFIX_CACHE:-1}"      # C01/C02 每次运行前是否 POST /reset_prefix_cache
MIN_SAMPLES="${MIN_SAMPLES:-30}"                   # B11/C01 最小样本量（request_count），低于该值判为口径无效
TIMING_DURATIONS="${TIMING_DURATIONS:-60 900}"     # C02 时长组合（秒）
TIMING_CONCURRENCIES="${TIMING_CONCURRENCIES:-1 4}"  # C02 并发组合（1、4 两档）
WORK_ROOT="${WORK_ROOT:-$PWD/agentx_e2e_runs}"     # 所有产物与日志根目录
SERVICE_CHECK="${SERVICE_CHECK:-1}"                # 1 表示预检时访问 /v1/models
# =====================================================================

# ============================== 批跑控制项 ==============================
CASE_TIMEOUT="${CASE_TIMEOUT:-7200}"               # 单条命令超时秒数，0 表示不限制
DRY_RUN_LEVELS="${DRY_RUN_LEVELS:-1 4}"            # B02 多档 dry-run 的并发档（最大不超过 4）
MULTI_LEVELS="${MULTI_LEVELS:-1 4}"                # B13 多档串行 benchmark 的并发档（最大不超过 4）
C03_LEVELS="${C03_LEVELS:-1 4}"                    # C03 架构对比档位（最大不超过 4）
AGENTX_BAD_DATASET="${AGENTX_BAD_DATASET:-}"       # B05：内容与官方 sha256 不一致的本地语料目录（含 traces.jsonl）
AGENTX_PY_OLD="${AGENTX_PY_OLD:-}"                 # B06：装有非 1.0.13 版本 agentx-harness 的解释器
AGENTX_PY_CONFLICT="${AGENTX_PY_CONFLICT:-}"       # B06：混装 upstream aiperf 的解释器
SECRET_VALUE="${SECRET_VALUE:-aisbench-e2e-secret}"  # B10：注入的假密钥，仅用于明文泄漏检查
B14_RSS_LIMIT_MB="${B14_RSS_LIMIT_MB:-2048}"       # B14：适配层进程树 RSS 峰值上限（MB）
B14_THREAD_LIMIT="${B14_THREAD_LIMIT:-512}"        # B14：适配层进程树线程数上限
AIS_COOLDOWN="${AIS_COOLDOWN:-}"                   # B20：传给 AISBench 的 --cooldown 秒数；为空则不传，走默认口径
# =====================================================================

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_ROOT="$WORK_ROOT/nightly_$RUN_TS"
LOG_ROOT="$RUN_ROOT/logs"
RESULT_ROOT="$RUN_ROOT/results"
SUMMARY_FILE="$LOG_ROOT/summary.txt"

CASES=(B01 B02 B03 B04 B05 B06 B07 B08 B10 B11 B13 B14 B19 B20 B21 B23 C01 C02 C03)
ONLY=()
SKIP=()
ONLY_SET=0
CLEAN=0
DRY_RUN=0
LIST_ONLY=0
RESULTS=()
TOTAL_OK=0
TOTAL_FAIL=0
TOTAL_SKIP=0
RESULT_FILE=""
LAST_RC=0
LAST_MS=0
VALIDATE_REASON=""
SMOKE_REASON=""
AGENTX_PREFIX=()
AGENTX_ENV_ARGS=()

RUN_PID_FILE="$RUN_ROOT/run.pid"         # 主进程 PID，供外部 kill -TERM 定位
CHILD_PGID_FILE="$RUN_ROOT/child.pgid"   # 当前用例命令的进程组号，信号到来时据此整组回收
CHILD_PID=""                             # 当前用例命令的主进程 PID
CASE_PID=""                              # 当前用例子 shell 的 PID
INTERRUPTED=0                            # 1 表示已收到 INT/TERM，on_exit 不再重复回收
RESOURCE_SAMPLE_FILE=""                  # 非空时 run_cmd 会后台采样该进程组的 RSS/线程数（B14 使用）
SAMPLER_PID=""                           # 资源采样后台进程 PID，信号到来时一并回收
LOCK_FILE="${LOCK_FILE:-/tmp/aisbench_agentx_e2e_$(id -un).lock}"  # 单实例锁，防止两轮 nightly 并行压测同一服务
LOCK_HELD=0                              # 1 表示已持有单实例锁，on_exit 时释放

usage() {
    cat <<'EOF'
用法：bash run_agentx_e2e.sh [选项]

选项：
  --only <ID...>   只执行指定用例，例如 --only B01 B03
  --skip <ID...>   跳过指定用例，例如 --skip C02 C03
  --clean          先删除 WORK_ROOT 下旧的 nightly_* 目录（不含本次）
  --dry-run        只打印将要执行的用例，不执行
  --list           列出用例及说明
  -h, --help       显示帮助

用例：
  B01 纯 CLI dry-run（单档，公共语料）
  B02 多档 dry-run 逐档计划
  B03 公共语料真实 Harness smoke
  B04 本地语料 hash smoke（需 DATASET_PATH）
  B05 本地语料 hash 不匹配政策（需 DATASET_PATH + AGENTX_BAD_DATASET）
  B06 Harness 版本与依赖冲突诊断（需 AGENTX_PY_OLD + AGENTX_PY_CONFLICT）
  B07 reuse 复用时间戳目录并覆盖原结果
  B08 失败报告与非零退出
  B10 secret 全链路明文泄漏检查
  B11 正式 benchmark 单并发
  B13 多档串行执行与档间冷却
  B14 适配层资源开销与日志管道
  B19 配置文件入口 smoke（与纯 CLI 等价）
  B20 参数真实落地（--agentx-env 注入 / --agentx-bin 入口 / --cooldown）
  B21 --trust-remote-code 透传（--tokenizer-trust-remote-code）
  B23 agentx_raw 直通（完整 agentx 命令写在 --agentx-extra-arg，同名 --output-artifact-dir 覆盖被忽略并记录）
  C01 AISBench 与 AgentX 直跑一致性（<= ERROR_LIMIT）
  C02 AISBench 与 AgentX 直跑耗时对比
  C03 同核数 X86/ARM 架构对比（单机产出本架构 CSV，并发档取 C03_LEVELS）

后台执行：
  nohup setsid bash run_agentx_e2e.sh --only B01 B03 B11 >/dev/null 2>&1 &
  tail -f agentx_e2e_runs/nightly_<时间戳>/logs/summary.txt
  停止：kill -TERM $(cat agentx_e2e_runs/nightly_<时间戳>/run.pid)
        TERM 会回收当前用例的整个进程组与 AIPerf 子进程，15 秒内仍未退出则自动 KILL
EOF
}

case_desc() {
    case "$1" in
        B01) printf '纯 CLI dry-run（单档，公共语料）' ;;
        B02) printf '多档 dry-run 逐档计划' ;;
        B03) printf '公共语料真实 Harness smoke' ;;
        B04) printf '本地语料 hash smoke' ;;
        B05) printf '本地语料 hash 不匹配政策（smoke 继续 / benchmark 拒绝）' ;;
        B06) printf 'Harness 版本与依赖冲突诊断' ;;
        B07) printf 'reuse 复用时间戳目录并覆盖原结果' ;;
        B08) printf '失败报告与非零退出' ;;
        B10) printf 'secret 全链路明文泄漏检查' ;;
        B11) printf '正式 benchmark 单并发（benchmark %ss）' "$BENCH_DURATION" ;;
        B13) printf '多档串行执行与档间冷却' ;;
        B14) printf '适配层资源开销（RSS/线程/日志管道）' ;;
        B19) printf '配置文件入口 smoke（与纯 CLI 等价）' ;;
        B20) printf '参数真实落地（--agentx-env 注入 / --agentx-bin 入口 / --cooldown）' ;;
        B21) printf '%s' '--trust-remote-code 透传（--tokenizer-trust-remote-code）' ;;
        B23) printf '%s' 'agentx_raw 直通（完整 agentx 命令写在 --agentx-extra-arg，同名 --output-artifact-dir 覆盖被忽略并记录）' ;;
        C01) printf 'AISBench 与 AgentX 直跑一致性（smoke %ss，并发 %s，检查点 %s 轮）' "$C01_DURATION" "$C01_LEVELS" "$C01_CHECKPOINTS" ;;
        C02) printf 'AISBench 与 AgentX 直跑耗时对比' ;;
        C03) printf '同核数 X86/ARM 架构对比' ;;
        *)   printf '未知用例' ;;
    esac
}

# 日志目录先建好：参数错误提前退出时 on_exit 也要能写 summary.txt
mkdir -p "$LOG_ROOT" "$RESULT_ROOT" || { echo "无法创建日志目录：$LOG_ROOT" >&2; exit 1; }
# 落盘主进程 PID：外部用 kill -TERM $(cat run.pid) 即可触发信号回收，避免残留 AIPerf 子进程
printf '%s\n' "$$" > "$RUN_PID_FILE" 2>/dev/null || true

log() {
    printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$SUMMARY_FILE"
}

warn() {
    log "[WARN] $*"
}

die() {
    log "[ERROR] $*"
    exit 2
}

record() {
    local line
    line=$(printf '%-4s %-4s %s' "$1" "$2" "$3")
    [ -n "$RESULT_FILE" ] && printf '%s\n' "$line" >> "$RESULT_FILE"
    log "$line"
    return 0
}

pass() { record "$1" PASS "$2"; }
fail() { record "$1" FAIL "$2"; }

skip() {
    local line
    line=$(printf '%-4s %-4s %s' "$1" SKIP "$2")
    # 子 shell 内调用时依赖结果文件回传，父 shell 依据结果文件统计
    [ -n "$RESULT_FILE" ] && printf '%s\n' "$line" >> "$RESULT_FILE"
    RESULTS+=("$line")
    log "SKIP $1 $2"
    TOTAL_SKIP=$((TOTAL_SKIP + 1))
    return 0
}

# 每个用例跑之前清掉自己的输出目录，避免上一次运行残留造成误判
fresh_dir() {
    [ -n "${1:-}" ] && rm -rf "$1"
    return 0
}

require_base() {
    [ -n "$MODEL_NAME" ] || die "必须设置 MODEL_NAME（服务端模型名）"
    [ -n "$MODEL_PATH" ] || die "必须设置 MODEL_PATH（模型或 Tokenizer 路径）"
    # 语料固定 256k：服务端上下文不支持全量语料，传其他值也按 256k 执行
    if [ "$DATASET_VARIANT" != "256k" ]; then
        warn "DATASET_VARIANT=$DATASET_VARIANT 不受支持，已按 256k 执行"
        DATASET_VARIANT="256k"
    fi
}

resolve_runtime() {
    if [ -z "$DATASET_ALIAS" ]; then
        DATASET_ALIAS="semianalysis_cc_traces_weka_062126_256k"
    fi

    if [ -n "$AGENTX_BIN" ]; then
        AGENTX_PREFIX=("$AGENTX_BIN")
    elif [ -n "$AGENTX_PYTHON" ]; then
        AGENTX_PREFIX=("$AGENTX_PYTHON" -m agentx_cli)
    elif command -v agentx >/dev/null 2>&1; then
        AGENTX_PREFIX=("$(command -v agentx)")
    else
        die "找不到 agentx：请设置 AGENTX_PYTHON 或 AGENTX_BIN"
    fi

    if [ "$RUN_MODE" = "smoke" ]; then
        DURATION="${DURATION:-60}"
        TRACE_LIMIT="${TRACE_LIMIT:-4}"
    else
        TRACE_LIMIT=""
    fi
    case "$REPEATS" in
        ''|*[!0-9]*|0) die "REPEATS 必须是正整数" ;;
    esac
    case "$COOLDOWN" in
        ''|*[!0-9]*) die "COOLDOWN 必须是非负整数" ;;
    esac
    case "$C01_DURATION" in
        ''|*[!0-9]*|0) die "C01_DURATION 必须是正整数" ;;
    esac
    local -a c01_checkpoints=()
    local c01_prev=0 c01_round
    read -ra c01_checkpoints <<< "$C01_CHECKPOINTS"
    [ ${#c01_checkpoints[@]} -gt 0 ] || die "C01_CHECKPOINTS 不能为空"
    for c01_round in "${c01_checkpoints[@]}"; do
        case "$c01_round" in
            ''|*[!0-9]*|0) die "C01_CHECKPOINTS 必须是正整数列表（空格分隔）" ;;
        esac
        [ "$c01_round" -gt "$c01_prev" ] || die "C01_CHECKPOINTS 必须严格递增"
        c01_prev="$c01_round"
    done
    case "$RESET_PREFIX_CACHE" in
        0|1) ;;
        *) die "RESET_PREFIX_CACHE 只能是 0 或 1" ;;
    esac
}

agentx_env_args() {
    AGENTX_ENV_ARGS=()
    [ -z "$AGENTX_ENV" ] && return 0
    local item
    local -a items
    IFS=';' read -ra items <<< "$AGENTX_ENV"
    for item in "${items[@]}"; do
        [ -z "$item" ] && continue
        AGENTX_ENV_ARGS+=(--agentx-env "$item")
    done
    return 0
}

build_ais_cmd() {
    # $1 输出目录  $2 concurrency（可多值，空格分隔）  $3 run_mode  $4 duration  $5 trace_limit
    # 多个并发档必须放在同一个 --batch-size 里（空格分隔）；重复写 --batch-size 时
    # argparse 只保留最后一次，其余档位会被静默丢弃。
    local out_dir="$1" concurrency="$2" mode="$3" duration="$4" trace_limit="$5"
    local value
    local -a batch_args=(--batch-size)
    for value in $concurrency; do
        batch_args+=("$value")
    done
    agentx_env_args
    AIS_CMD=("$AISBENCH" --mode agentx
        --url "$BASE_URL" --endpoint "$ENDPOINT"
        --model-name "$MODEL_NAME" --path "$MODEL_PATH"
        --model-abbr "$MODEL_ABBR" --dataset-abbr "$DATASET_ABBR"
        "${batch_args[@]}"
        --agentx-dataset-variant "$DATASET_VARIANT"
        --agentx-run-mode "$mode" --work-dir "$out_dir")
    [ -n "$AGENTX_PYTHON" ] && AIS_CMD+=(--agentx-python "$AGENTX_PYTHON")
    [ -n "$AGENTX_BIN" ] && AIS_CMD+=(--agentx-bin "$AGENTX_BIN")
    [ -n "$DATASET_PATH" ] && AIS_CMD+=(--agentx-dataset-path "$DATASET_PATH")
    [ -n "$API_KEY" ] && AIS_CMD+=(--api-key "$API_KEY")
    [ "$TRUST_REMOTE_CODE" = "1" ] && AIS_CMD+=(--trust-remote-code)
    [ -n "$duration" ] && AIS_CMD+=(--agentx-duration "$duration")
    [ -n "$trace_limit" ] && AIS_CMD+=(--agentx-trace-limit "$trace_limit")
    [ -n "$AIS_COOLDOWN" ] && AIS_CMD+=(--cooldown "$AIS_COOLDOWN")
    [ -n "$EXTRA_ARG" ] && AIS_CMD+=(--agentx-extra-arg "$EXTRA_ARG")
    if [ ${#AGENTX_ENV_ARGS[@]} -gt 0 ]; then
        AIS_CMD+=("${AGENTX_ENV_ARGS[@]}")
    fi
    return 0
}

build_direct_cmd() {
    # 与 AISBench 内部生成的命令保持同一口径，仅替换 output-artifact-dir
    local out_dir="$1" concurrency="$2" mode="$3" duration="$4" trace_limit="$5"
    DIRECT_CMD=("${AGENTX_PREFIX[@]}" profile --scenario agentx
        --url "${BASE_URL%/}" --endpoint "$ENDPOINT"
        --model "$MODEL_NAME" --concurrency "$concurrency"
        --output-artifact-dir "$out_dir")
    if [ -n "$DATASET_PATH" ]; then
        # 本地语料与 scenario 不变量冲突，直跑同样必须显式 --unsafe-override，
        # 否则 Harness 会直接配置失败、不产出 profile_export（与 AISBench 侧一致）。
        DIRECT_CMD+=(--hf-weka-dataset "$DATASET_PATH" --unsafe-override)
    else
        DIRECT_CMD+=(--public-dataset "$DATASET_ALIAS")
        [ "$mode" = "smoke" ] && DIRECT_CMD+=(--unsafe-override)
    fi
    [ -n "$MODEL_PATH" ] && DIRECT_CMD+=(--tokenizer "$MODEL_PATH")
    [ "$TRUST_REMOTE_CODE" = "1" ] && DIRECT_CMD+=(--tokenizer-trust-remote-code)
    [ -n "$API_KEY" ] && DIRECT_CMD+=(--api-key "$API_KEY")
    [ -n "$duration" ] && DIRECT_CMD+=(--benchmark-duration "$duration")
    if [ "$mode" = "smoke" ] && [ -n "$trace_limit" ]; then
        DIRECT_CMD+=(--num-dataset-entries "$trace_limit")
    fi
    if [ -n "$EXTRA_ARG" ]; then
        local -a extra_tokens
        read -r -a extra_tokens <<< "$EXTRA_ARG"
        if [ ${#extra_tokens[@]} -gt 0 ]; then
            DIRECT_CMD+=("${extra_tokens[@]}")
        fi
    fi
    return 0
}

# 当前用例命令的进程组号（由 run_cmd 启动时写入 child.pgid）
current_child_pgid() {
    local pgid=""
    [ -s "$CHILD_PGID_FILE" ] && pgid="$(head -n 1 "$CHILD_PGID_FILE" 2>/dev/null)"
    case "$pgid" in
        ''|*[!0-9]*) return 0 ;;
    esac
    printf '%s' "$pgid"
    return 0
}

# AIPerf 的 system_controller 会自己 setsid 建立新 session（worker 也落在该 session 内），
# 按进程组或 SID 回收都够不到；它的命令行统一形如 “aiperf <角色名>”，
# 因此按第一个参数匹配，不依赖 PPID（父进程可能是仍存活的上一轮脚本）
# 和启动时间（遗留进程往往比当前脚本更早）。
# 单实例锁保证同一时刻只有一轮脚本在跑，本用户下的 aiperf 进程可以安全回收。
aiperf_orphan_pids() {
    ps -u "${USER:-$(id -un)}" -o pid=,args= 2>/dev/null \
        | awk '$2 == "aiperf" {print $1}'
}

cleanup_aiperf_orphans() {
    local pid
    local -a pids=()
    mapfile -t pids < <(aiperf_orphan_pids)
    [ "${#pids[@]}" -eq 0 ] && return 0
    for pid in ${pids[@]+"${pids[@]}"}; do
        kill -TERM "$pid" 2>/dev/null
    done
    sleep 2
    for pid in ${pids[@]+"${pids[@]}"}; do
        kill -KILL "$pid" 2>/dev/null
    done
    return 0
}

# 回收当前用例的子进程组：先 TERM，最多等 5 秒，再 KILL；最后兜底清理 AIPerf 孤儿。
# 幂等：没有在跑的命令时几乎无开销，可重复调用。
kill_child_tree() {
    local pgid pid case_pid i
    pgid="$(current_child_pgid)"
    pid="${CHILD_PID:-}"
    case_pid="${CASE_PID:-}"

    if [ -n "${SAMPLER_PID:-}" ]; then
        kill -TERM "$SAMPLER_PID" 2>/dev/null
        SAMPLER_PID=""
    fi

    [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2>/dev/null
    [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null
    [ -n "$case_pid" ] && kill -TERM "$case_pid" 2>/dev/null

    if [ -n "$pgid" ]; then
        for i in 1 2 3 4 5; do
            kill -0 -- "-$pgid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pgid" 2>/dev/null
    fi
    if [ -n "$pid" ]; then
        for i in 1 2 3 4 5; do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$pid" 2>/dev/null
    fi
    if [ -n "$case_pid" ]; then
        for i in 1 2 3 4 5; do
            kill -0 "$case_pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "$case_pid" 2>/dev/null
    fi

    rm -f "$CHILD_PGID_FILE"
    cleanup_aiperf_orphans
    return 0
}

# 采样进程组资源：每 5 秒记录一行“时间戳 总RSS(KB) 总线程数”，供 B14 使用
sample_resources() {
    local pgid_file="$1" out="$2" pgid line
    : > "$out"
    while :; do
        pgid="$(head -n 1 "$pgid_file" 2>/dev/null)"
        if [ -n "$pgid" ]; then
            line="$(ps -eo pgid=,rss=,nlwp= 2>/dev/null \
                | awk -v g="$pgid" '$1==g {rss+=$2; thr+=$3; n++} END {if (n>0) print rss, thr}')"
            [ -n "$line" ] && printf '%s %s\n' "$(date +%s)" "$line" >> "$out"
        fi
        sleep 5
    done
}

# 日志展示用：把 AGENTX_ENV 中名字像密钥的变量值替换成 <redacted>
redact_env_secrets() {
    local text="$1" item name value
    local -a items
    [ -z "$AGENTX_ENV" ] && { printf '%s' "$text"; return 0; }
    IFS=';' read -ra items <<< "$AGENTX_ENV"
    for item in "${items[@]}"; do
        name="${item%%=*}"
        value="${item#*=}"
        [ "$name" = "$item" ] && continue
        [ -z "$value" ] && continue
        case "$name" in
            *KEY*|*TOKEN*|*SECRET*|*PASSWORD*) text="${text//$value/<redacted>}" ;;
        esac
    done
    printf '%s' "$text"
    return 0
}

# 执行命令：实时输出 + 落盘，带超时保护；耗时记录在 LAST_MS（毫秒），退出码在 LAST_RC
run_cmd() {
    local label="$1"; shift
    local log_file="$LOG_ROOT/$label.log"
    local start_ms end_ms shown
    local -a exec_cmd=()
    start_ms="$(date +%s%3N)"
    shown="$*"
    [ -n "$API_KEY" ] && shown="${shown//$API_KEY/<redacted>}"
    shown="$(redact_env_secrets "$shown")"
    log ">>> $label：$shown"

    if [ "${CASE_TIMEOUT:-0}" -gt 0 ] 2>/dev/null; then
        exec_cmd=(timeout -k 30 "$CASE_TIMEOUT")
    fi
    exec_cmd+=("$@")

    # 命令跑在独立进程组里（setsid），组号落盘，信号到来时整组回收。
    # 必须后台启动 + wait：前台管道要等子进程结束才会执行 trap，收不到即时的 TERM/INT。
    rm -f "$CHILD_PGID_FILE"
    if command -v setsid >/dev/null 2>&1; then
        setsid -w bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' _ "$CHILD_PGID_FILE" "${exec_cmd[@]}" \
            > >(tee "$log_file") 2>&1 &
    else
        bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' _ "$CHILD_PGID_FILE" "${exec_cmd[@]}" \
            > >(tee "$log_file") 2>&1 &
    fi
    CHILD_PID=$!
    if [ -n "$RESOURCE_SAMPLE_FILE" ]; then
        sample_resources "$CHILD_PGID_FILE" "$RESOURCE_SAMPLE_FILE" &
        SAMPLER_PID=$!
    fi
    wait "$CHILD_PID"
    LAST_RC=$?
    if [ -n "$SAMPLER_PID" ]; then
        kill "$SAMPLER_PID" 2>/dev/null
        wait "$SAMPLER_PID" 2>/dev/null
        SAMPLER_PID=""
    fi
    CHILD_PID=""
    rm -f "$CHILD_PGID_FILE"
    end_ms="$(date +%s%3N)"
    LAST_MS=$((end_ms - start_ms))

    if [ "$LAST_RC" -eq 124 ] || [ "$LAST_RC" -eq 137 ]; then
        log "[FAIL] $label 超时（>${CASE_TIMEOUT}s，已强制回收），见 $log_file"
    elif [ "$LAST_RC" -ne 0 ]; then
        log "[FAIL] $label 退出码 $LAST_RC，耗时 $((LAST_MS / 1000))s，见 $log_file"
    else
        log "完成 $label，耗时 $((LAST_MS / 1000))s"
    fi
    return "$LAST_RC"
}

# 组装并执行 AISBench 命令：$1 标签  $2 输出目录  $3 并发  $4 run_mode  $5 时长  $6 trace_limit
run_ais() {
    build_ais_cmd "$2" "$3" "$4" "$5" "$6"
    run_cmd "$1" "${AIS_CMD[@]}"
}

# 只出执行计划：环境预检与 hash 校验照常执行，但不启动 Harness
run_ais_dry() {
    build_ais_cmd "$2" "$3" "$4" "$5" "$6"
    AIS_CMD+=(--dry-run)
    run_cmd "$1" "${AIS_CMD[@]}"
}

cooldown() {
    [ "$COOLDOWN" -gt 0 ] && sleep "$COOLDOWN"
    return 0
}

# 清理服务端 KV 前缀缓存：C01/C02 每次运行（AISBench/直跑）开跑前调用，
# 避免驻留前缀影响离散度或污染两端对比
reset_prefix_cache() {
    [ "$RESET_PREFIX_CACHE" = "1" ] || return 0
    local url="${BASE_URL%/}/reset_prefix_cache" code
    if ! command -v curl >/dev/null 2>&1; then
        warn "未找到 curl，跳过 reset_prefix_cache（$url）"
        return 0
    fi
    code="$(curl -sS -m 30 -o /dev/null -w '%{http_code}' -X POST "$url" 2>/dev/null)"
    case "$code" in
        200|204)
            log "已清理服务端前缀缓存：POST $url -> $code" ;;
        404|405)
            warn "服务端不支持 reset_prefix_cache（POST $url -> $code），继续下一轮" ;;
        *)
            warn "reset_prefix_cache 返回 $code（$url），继续下一轮" ;;
    esac
    return 0
}

# AISBench 会在 --work-dir 下再追加一层时间戳目录，因此按 run_id 反向定位档位目录
find_ais_run_dir() {
    # $1 work_dir  $2 concurrency  [$3 variant，raw 模式传 raw]
    local variant="${3:-$DATASET_VARIANT}"
    find "$1" -type d -path "*/performances/agentx_${variant}_batchsize_$2" 2>/dev/null | head -n 1
}

find_ais_summary() {
    # $1 work_dir  $2 concurrency  [$3 variant]
    local dir
    dir="$(find_ais_run_dir "$1" "$2" "${3:-}")"
    [ -n "$dir" ] && printf '%s' "$dir/agentx_summary.json"
    return 0
}

find_ais_manifest() {
    # $1 work_dir  $2 concurrency  [$3 variant]
    local dir
    dir="$(find_ais_run_dir "$1" "$2" "${3:-}")"
    [ -n "$dir" ] && printf '%s' "$dir/manifest.json"
    return 0
}

# jget <json 文件> <python 表达式，用 d 引用已加载的数据>
jget() {
    "$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2" 2>/dev/null
}

count_files() {
    # $1 目录  $2 文件名
    find "$1" -name "$2" 2>/dev/null | wc -l | tr -d ' '
}

# 校验单档位产物：manifest 是否存在、run 是否完成、指标是否可用、benchmark 是否满足榜单口径
# 失败原因写入 VALIDATE_REASON，返回非 0 表示校验失败
validate_ais_run() {
    local out_dir="$1" concurrency="$2" mode="$3" variant="${4:-}"
    local manifest rc
    manifest="$(find_ais_manifest "$out_dir" "$concurrency" "$variant")"
    if [ ! -f "$manifest" ]; then
        VALIDATE_REASON="缺少 manifest：$manifest"
        return 1
    fi
    # 2>&1 保证失败原因（sys.exit 写到 stderr）能进入 VALIDATE_REASON
    local use_local=0
    [ -n "$DATASET_PATH" ] && use_local=1
    VALIDATE_REASON="$("$PYTHON_BIN" - "$manifest" "$mode" "$use_local" "$MIN_SAMPLES" 2>&1 <<'PY'
import json
import os
import sys

path, mode = sys.argv[1], sys.argv[2]
use_local = sys.argv[3] == "1"
min_samples = int(sys.argv[4])
try:
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
except Exception as exc:
    sys.exit("manifest 无法解析：%s" % exc)

result = doc.get("result") or {}
status = result.get("status") or "unknown"
data_status = result.get("data_status") or "unknown"
if status != "completed":
    sys.exit("run 未完成：status=%s" % status)
if data_status == "unavailable":
    sys.exit("没有可用指标：data_status=%s" % data_status)
if mode == "benchmark":
    reasons = [str(item) for item in
               (result.get("all_invalid_reasons") or result.get("invalid_reasons") or [])]
    if use_local:
        # 本地语料必然带 --unsafe-override，榜单口径恒为 invalid；
        # 此时只要求「除 unsafe_override 外没有其它无效原因」，并额外校验样本量。
        unexpected = [item for item in reasons if item != "unsafe_override"]
        if unexpected:
            sys.exit("本地语料口径仍有其它无效原因：%s" % "; ".join(unexpected))
        scope = result.get("comparison_scope")
        if scope != "internal_only":
            sys.exit("本地语料口径应为 internal_only，实际=%s" % scope)
        summary_path = os.path.join(
            os.path.dirname(path), result.get("summary_json") or ""
        )
        try:
            with open(summary_path, encoding="utf-8") as handle:
                summary = json.load(handle)
            request_count = (summary.get("request_count") or {}).get("avg")
        except Exception as exc:
            sys.exit("读取样本量失败：%s" % exc)
        if not isinstance(request_count, (int, float)):
            sys.exit("summary 缺少 request_count，无法判断样本量")
        if request_count < min_samples:
            sys.exit("样本量不足：request_count=%g < %d（本地语料口径）"
                     % (request_count, min_samples))
    elif result.get("benchmark_valid") is not True:
        sys.exit("不满足榜单有效口径：%s"
                 % ("; ".join(reasons) or "unknown"))
print("status=%s data_status=%s benchmark_valid=%s%s"
      % (status, data_status, result.get("benchmark_valid"),
         "（本地语料 internal_only）" if use_local else ""))
PY
)"
    rc=$?
    if [ "$rc" -ne 0 ] && [ -z "$VALIDATE_REASON" ]; then
        VALIDATE_REASON="校验脚本执行失败，rc=$rc（检查 PYTHON_BIN=$PYTHON_BIN）"
    fi
    return "$rc"
}

# ============================== 用例实现 ==============================

# B01 纯 CLI dry-run：单档执行计划落盘，且不产生 manifest
case_b01() {
    local level out_dir count
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B01_dryrun_bs${level}"
    fresh_dir "$out_dir"
    build_ais_cmd "$out_dir" "$level" "$RUN_MODE" "$DURATION" "$TRACE_LIMIT"
    AIS_CMD+=(--dry-run)
    if ! run_cmd "B01_dryrun_bs${level}" "${AIS_CMD[@]}"; then
        fail B01 "命令失败，rc=$LAST_RC，见 logs/B01_dryrun_bs${level}.log"
        return
    fi
    count="$(count_files "$out_dir" 'execution_plan.redacted.json')"
    [ "$count" = "1" ] || { fail B01 "执行计划数量=$count（预期 1）"; return; }
    [ "$(count_files "$out_dir" 'manifest.json')" = "0" ] \
        || { fail B01 "dry-run 不应生成 manifest.json"; return; }
    pass B01 "exit=0，$((LAST_MS / 1000))s，1 份执行计划，无 manifest"
}

# B02 多档 dry-run：一次命令生成逐档独立执行计划
case_b02() {
    local levels out_dir expected count dirs
    levels="$DRY_RUN_LEVELS"
    out_dir="$RUN_ROOT/B02_dryrun_multi"
    expected="$(printf '%s\n' $levels | wc -l | tr -d ' ')"
    fresh_dir "$out_dir"
    build_ais_cmd "$out_dir" "$levels" "$RUN_MODE" "$DURATION" "$TRACE_LIMIT"
    AIS_CMD+=(--dry-run)
    if ! run_cmd "B02_dryrun_multi" "${AIS_CMD[@]}"; then
        fail B02 "命令失败，rc=$LAST_RC，见 logs/B02_dryrun_multi.log"
        return
    fi
    count="$(count_files "$out_dir" 'execution_plan.redacted.json')"
    [ "$count" = "$expected" ] \
        || { fail B02 "执行计划数量=$count（预期 $expected，档位：$levels）"; return; }
    dirs="$(find "$out_dir" -name 'execution_plan.redacted.json' -exec dirname {} \; | sort -u | wc -l | tr -d ' ')"
    [ "$dirs" = "$expected" ] \
        || { fail B02 "互不相同的档位目录=$dirs（预期 $expected）"; return; }
    pass B02 "exit=0，$((LAST_MS / 1000))s，$expected 档独立执行计划"
}

# 真实 smoke 的公共执行部分：$1 用例ID  $2 输出目录  $3 是否使用本地语料(1/0)
# 返回 0 成功、1 失败（原因在 SMOKE_REASON）、2 跳过（原因在 SMOKE_REASON）
run_smoke_stage() {
    local id="$1" out_dir="$2" use_local="$3"
    local level saved_path="" duration trace_limit rc ms scope
    if [ "$use_local" = "1" ] && [ -z "$DATASET_PATH" ]; then
        SMOKE_REASON="未设置 DATASET_PATH（本地语料目录）"
        return 2
    fi
    level="${BATCH_SIZES%% *}"
    duration="${DURATION:-60}"
    trace_limit="${TRACE_LIMIT:-4}"
    if [ "$use_local" = "0" ]; then
        saved_path="$DATASET_PATH"
        DATASET_PATH=""
    fi
    fresh_dir "$out_dir"
    build_ais_cmd "$out_dir" "$level" "smoke" "$duration" "$trace_limit"
    run_cmd "${id}_smoke_bs${level}" "${AIS_CMD[@]}"
    rc=$LAST_RC
    ms=$LAST_MS
    DATASET_PATH="$saved_path"
    if [ "$rc" -ne 0 ]; then
        SMOKE_REASON="命令失败，rc=$rc，见 logs/${id}_smoke_bs${level}.log"
        return 1
    fi
    if ! validate_ais_run "$out_dir" "$level" "smoke"; then
        SMOKE_REASON="$VALIDATE_REASON"
        return 1
    fi
    scope="$(jget "$(find_ais_manifest "$out_dir" "$level")" 'd.get("result",{}).get("comparison_scope")')"
    if [ "$scope" != "smoke" ]; then
        SMOKE_REASON="comparison_scope=$scope（预期 smoke）"
        return 1
    fi
    SMOKE_REASON="exit=0，$((ms / 1000))s，comparison_scope=smoke，$VALIDATE_REASON"
    return 0
}

case_b03() {
    local rc
    run_smoke_stage B03 "$RUN_ROOT/B03_smoke_public" 0
    rc=$?
    if [ "$rc" -eq 0 ]; then
        pass B03 "$SMOKE_REASON"
    elif [ "$rc" -eq 2 ]; then
        skip B03 "$SMOKE_REASON"
    else
        fail B03 "$SMOKE_REASON"
    fi
}

# B04 本地语料 smoke：额外校验 harness 参数与 hash 落盘
case_b04() {
    local out_dir="$RUN_ROOT/B04_smoke_local" level man out rc
    run_smoke_stage B04 "$out_dir" 1
    rc=$?
    if [ "$rc" -eq 2 ]; then
        skip B04 "$SMOKE_REASON"
        return
    fi
    if [ "$rc" -ne 0 ]; then
        fail B04 "$SMOKE_REASON"
        return
    fi
    level="${BATCH_SIZES%% *}"
    man="$(find_ais_manifest "$out_dir" "$level")"
    out="$("$PYTHON_BIN" - "$man" 2>&1 <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    doc = json.load(handle)
params = (doc.get("agentx_command") or {}).get("parameters") or {}
if "--hf-weka-dataset" not in params:
    sys.exit("Harness 参数缺少 --hf-weka-dataset")
if "--input-file" in params:
    sys.exit("不应出现 --input-file")
dataset = doc.get("dataset") or {}
if not dataset.get("expected_sha256") or not dataset.get("actual_sha256"):
    sys.exit("hash 未落盘：expected=%r actual=%r"
             % (dataset.get("expected_sha256"), dataset.get("actual_sha256")))
if dataset.get("sha256_mismatch") is True:
    print("注意：smoke 命中 hash 不匹配（已按 smoke 政策放行）")
print("本地语料校验通过：source=%s mismatch=%s"
      % (dataset.get("source"), dataset.get("sha256_mismatch")))
PY
)"
    rc=$?
    log "$out"
    if [ "$rc" -ne 0 ]; then
        fail B04 "$(printf '%s' "$out" | tail -n 1)"
        return
    fi
    pass B04 "$(printf '%s' "$out" | tail -n 1)"
}

# B05 本地语料 hash 不匹配政策：benchmark 必须在启动 Harness 前拒绝，smoke 允许继续并记录
case_b05() {
    local level out_dir manifest saved_path
    if [ -z "$DATASET_PATH" ] || [ ! -f "$DATASET_PATH/traces.jsonl" ]; then
        skip B05 "未设置 DATASET_PATH（需包含 traces.jsonl 的本地语料目录）"
        return
    fi
    if [ -z "$AGENTX_BAD_DATASET" ] || [ ! -f "$AGENTX_BAD_DATASET/traces.jsonl" ]; then
        skip B05 "未设置 AGENTX_BAD_DATASET（内容与官方 sha256 不一致的本地语料目录）"
        return
    fi
    level="${BATCH_SIZES%% *}"
    saved_path="$DATASET_PATH"

    # 1) benchmark：hash 不匹配必须失败，且不得启动 Harness
    out_dir="$RUN_ROOT/B05_hash_benchmark"
    fresh_dir "$out_dir"
    DATASET_PATH="$AGENTX_BAD_DATASET"
    build_ais_cmd "$out_dir" "$level" "benchmark" "$BENCH_DURATION" ""
    DATASET_PATH="$saved_path"
    run_cmd "B05_hash_benchmark" "${AIS_CMD[@]}"
    if [ "$LAST_RC" -eq 0 ]; then
        fail B05 "benchmark 模式在 hash 不匹配时仍然退出 0"
        return
    fi
    if ! grep -q "AGENTX_DATASET_HASH_MISMATCH" "$LOG_ROOT/B05_hash_benchmark.log" 2>/dev/null; then
        fail B05 "benchmark 拒绝原因不含 AGENTX_DATASET_HASH_MISMATCH，见 logs/B05_hash_benchmark.log"
        return
    fi
    if [ -n "$(find "$out_dir" -name 'profile_export.jsonl' -print -quit 2>/dev/null)" ]; then
        fail B05 "hash 不匹配时仍启动了 Harness（发现 profile_export.jsonl）"
        return
    fi
    cooldown

    # 2) smoke：允许继续，manifest 需记录 mismatch 且不得判为榜单有效
    out_dir="$RUN_ROOT/B05_hash_smoke"
    fresh_dir "$out_dir"
    DATASET_PATH="$AGENTX_BAD_DATASET"
    run_ais "B05_hash_smoke" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    DATASET_PATH="$saved_path"
    if [ "$LAST_RC" -ne 0 ]; then
        fail B05 "smoke 模式未按政策继续，rc=$LAST_RC，见 logs/B05_hash_smoke.log"
        return
    fi
    manifest="$(find_ais_manifest "$out_dir" "$level")"
    if [ ! -f "$manifest" ]; then
        fail B05 "smoke 缺少 manifest：$manifest"
        return
    fi
    if [ "$(jget "$manifest" "d['dataset']['sha256_mismatch']")" != "True" ]; then
        fail B05 "manifest 未记录 dataset.sha256_mismatch=true"
        return
    fi
    if [ "$(jget "$manifest" "d['result'].get('benchmark_valid')")" = "True" ]; then
        fail B05 "hash 不匹配的 smoke 结果被标为 benchmark_valid=true"
        return
    fi
    pass B05 "benchmark 拒绝（AGENTX_DATASET_HASH_MISMATCH，未启动 Harness）；smoke 继续并记录 mismatch=true、benchmark_valid=false"
}

# B06 Harness 版本与依赖冲突诊断：基准通过、旧版本拒绝、混装 aiperf 拒绝
case_b06() {
    local level out_dir rc saved_python saved_path
    if [ -n "$AGENTX_BIN" ]; then
        skip B06 "已设置 AGENTX_BIN，无法用解释器切换版本做诊断"
        return
    fi
    if [ -z "$AGENTX_PY_OLD" ] || [ -z "$AGENTX_PY_CONFLICT" ]; then
        skip B06 "未设置 AGENTX_PY_OLD / AGENTX_PY_CONFLICT（分别装非 1.0.13 与混装 upstream aiperf 的解释器）"
        return
    fi
    level="${BATCH_SIZES%% *}"
    saved_python="$AGENTX_PYTHON"
    # 环境诊断与语料无关：临时改走公共语料，避免 DATASET_PATH 无效干扰结论
    saved_path="$DATASET_PATH"
    DATASET_PATH=""

    out_dir="$RUN_ROOT/B06_env_baseline"
    fresh_dir "$out_dir"
    run_ais_dry "B06_env_baseline" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    if [ "$LAST_RC" -ne 0 ]; then
        fail B06 "基准环境 dry-run 失败，rc=$LAST_RC，见 logs/B06_env_baseline.log"
        return
    fi

    out_dir="$RUN_ROOT/B06_env_old"
    fresh_dir "$out_dir"
    AGENTX_PYTHON="$AGENTX_PY_OLD"
    run_ais_dry "B06_env_old" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    rc=$LAST_RC
    AGENTX_PYTHON="$saved_python"
    if [ "$rc" -eq 0 ]; then
        fail B06 "旧版本 Harness 未被拒绝（AGENTX_PY_OLD=$AGENTX_PY_OLD）"
        return
    fi
    if ! grep -q "AGENTX_VERSION_UNSUPPORTED" "$LOG_ROOT/B06_env_old.log" 2>/dev/null; then
        fail B06 "旧版本拒绝原因不含 AGENTX_VERSION_UNSUPPORTED，见 logs/B06_env_old.log"
        return
    fi

    out_dir="$RUN_ROOT/B06_env_conflict"
    fresh_dir "$out_dir"
    AGENTX_PYTHON="$AGENTX_PY_CONFLICT"
    run_ais_dry "B06_env_conflict" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    rc=$LAST_RC
    AGENTX_PYTHON="$saved_python"
    DATASET_PATH="$saved_path"
    if [ "$rc" -eq 0 ]; then
        fail B06 "混装 upstream aiperf 的环境未被拒绝（AGENTX_PY_CONFLICT=$AGENTX_PY_CONFLICT）"
        return
    fi
    if ! grep -q "AGENTX_ENV_INVALID" "$LOG_ROOT/B06_env_conflict.log" 2>/dev/null; then
        fail B06 "混装环境拒绝原因不含 AGENTX_ENV_INVALID，见 logs/B06_env_conflict.log"
        return
    fi

    if [ -n "$(find "$RUN_ROOT"/B06_env_* -name 'profile_export.jsonl' -print -quit 2>/dev/null)" ]; then
        fail B06 "诊断阶段意外启动了 Harness（发现 profile_export.jsonl）"
        return
    fi
    pass B06 "基准通过；旧版本报 AGENTX_VERSION_UNSUPPORTED；混装 aiperf 报 AGENTX_ENV_INVALID；均未启动 Harness"
}

# B07 reuse：只复用已有时间戳目录，本次档位旧结果文件由重跑覆盖，目录与其他文件保留，不新建目录
case_b07() {
    local level out_dir ts_dir run_dir marker sentinel count_before count_after first_mtime second_mtime
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B07_reuse"
    fresh_dir "$out_dir"

    # 第一次运行，制造可复用的时间戳目录
    run_ais "B07_first_bs${level}" "$out_dir" "$level" "smoke" "$DURATION" "1"
    if [ "$LAST_RC" -ne 0 ]; then
        fail B07 "首次运行失败，rc=$LAST_RC，见 logs/B07_first_bs${level}.log"
        return
    fi
    count_before="$(find "$out_dir" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ')"
    if [ "$count_before" != "1" ]; then
        fail B07 "首次运行应只产生 1 个时间戳目录，实际 $count_before"
        return
    fi
    ts_dir="$(dirname "$(find "$out_dir" -maxdepth 2 -type d -name performances | head -n 1)")"
    if [ ! -d "$ts_dir/performances" ]; then
        fail B07 "未找到 performances 目录：$out_dir"
        return
    fi
    run_dir="$(find_ais_run_dir "$out_dir" "$level")"
    marker="$run_dir/agentx_raw/profile_export.jsonl"
    if [ ! -f "$marker" ]; then
        fail B07 "首次运行缺少原始产物：$marker"
        return
    fi
    first_mtime="$(stat -c %Y "$marker" 2>/dev/null || echo 0)"
    # reuse 是覆盖语义：产物目录本身和目录内非结果文件都不应被删除
    artifact_keep="$run_dir/agentx_raw/keep_user_file.txt"
    : > "$artifact_keep"
    # 非本次档位的目录必须保持不动；哨兵放在档位目录根部，避免被 Viz 当作半成品档位
    sentinel="$ts_dir/performances/agentx_${DATASET_VARIANT}_batchsize_999/keep.marker"
    mkdir -p "$(dirname "$sentinel")" && : > "$sentinel"
    sleep 1
    cooldown

    # 第二次：--reuse latest 继续执行并覆盖
    build_ais_cmd "$out_dir" "$level" "smoke" "$DURATION" "1"
    AIS_CMD+=(--reuse latest)
    run_cmd "B07_reuse_bs${level}" "${AIS_CMD[@]}"
    if [ "$LAST_RC" -ne 0 ]; then
        fail B07 "reuse 运行失败，rc=$LAST_RC，见 logs/B07_reuse_bs${level}.log"
        return
    fi
    count_after="$(find "$out_dir" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ')"
    if [ "$count_after" != "$count_before" ]; then
        fail B07 "reuse 新建了时间戳目录（$count_before -> $count_after）"
        return
    fi
    run_dir="$(find_ais_run_dir "$out_dir" "$level")"
    marker="$run_dir/agentx_raw/profile_export.jsonl"
    second_mtime="$(stat -c %Y "$marker" 2>/dev/null || echo 0)"
    if [ "$second_mtime" -le "$first_mtime" ]; then
        fail B07 "reuse 未覆盖本次档位旧产物（mtime 未更新）"
        return
    fi
    if [ ! -f "$sentinel" ]; then
        fail B07 "reuse 误删了未参与本次运行的档位目录"
        return
    fi
    if [ ! -f "$artifact_keep" ]; then
        fail B07 "reuse 删除了本次档位产物目录内的其他文件"
        return
    fi

    # 负向：reuse 不再放宽启动参数校验
    run_cmd "B07_reuse_missing_params" "$AISBENCH" --mode agentx --reuse latest \
        --work-dir "$out_dir" --batch-size "$level" \
        --agentx-dataset-variant "$DATASET_VARIANT"
    if [ "$LAST_RC" -eq 0 ]; then
        fail B07 "reuse 缺少 url/model-name 时仍然退出 0"
        return
    fi
    # 负向：reuse 与 dry-run 互斥
    run_cmd "B07_reuse_dryrun" "$AISBENCH" --mode agentx --reuse latest --dry-run \
        --url "$BASE_URL" --model-name "$MODEL_NAME" --path "$MODEL_PATH" \
        --batch-size "$level" --agentx-dataset-variant "$DATASET_VARIANT" \
        --work-dir "$out_dir"
    if [ "$LAST_RC" -eq 0 ]; then
        fail B07 "--reuse 与 --dry-run 同时使用时仍然退出 0"
        return
    fi
    if ! grep -qi "cannot be combined" "$LOG_ROOT/B07_reuse_dryrun.log" 2>/dev/null; then
        warn "B07 reuse+dry-run 的拒绝原因未包含 cannot be combined，见 logs/B07_reuse_dryrun.log"
    fi
    count_after="$(find "$out_dir" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ')"
    if [ "$count_after" != "$count_before" ]; then
        fail B07 "负向用例改动了时间戳目录"
        return
    fi
    pass B07 "沿用同一时间戳目录；本次档位结果被覆盖；目录与其中其他文件保留；其它档位保持不变；缺启动参数与 reuse+dry-run 均被拒绝"
}

# B08 失败报告与非零退出：Harness 非零后仍保留 manifest/日志，Viz 输出失败报告，整体非零退出
case_b08() {
    local level out_dir manifest summary_log saved_extra
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B08_failure_report"
    fresh_dir "$out_dir"
    saved_extra="$EXTRA_ARG"
    EXTRA_ARG='{ --definitely-not-a-flag }'
    run_ais "B08_failure_report" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    EXTRA_ARG="$saved_extra"
    if [ "$LAST_RC" -eq 0 ]; then
        fail B08 "Harness 参数非法的运行仍然退出 0"
        return
    fi
    manifest="$(find_ais_manifest "$out_dir" "$level")"
    if [ ! -f "$manifest" ]; then
        fail B08 "失败运行未落 manifest：$manifest"
        return
    fi
    if [ "$(jget "$manifest" "d['result']['status']")" != "failed" ]; then
        fail B08 "manifest 未记录 status=failed"
        return
    fi
    if ! jget "$manifest" "any(str(e.get('code','')).startswith('AGENTX_') for e in (d['result'].get('errors') or []))" | grep -q True; then
        fail B08 "manifest 未记录 AGENTX_* 错误码"
        return
    fi
    if [ "$(jget "$manifest" "d['result']['data_status']")" != "unavailable" ]; then
        fail B08 "失败运行未标记 data_status=unavailable"
        return
    fi
    summary_log="$(dirname "$(dirname "$(dirname "$manifest")")")/logs/$(jget "$manifest" "d['run_id']")/agentx_summary.log"
    if [ ! -f "$summary_log" ]; then
        fail B08 "Viz 未生成失败报告：$summary_log"
        return
    fi
    if ! grep -qi "failed\|unavailable" "$summary_log" 2>/dev/null; then
        fail B08 "失败报告未包含失败标记：$summary_log"
        return
    fi
    if ! grep -qi "AGENTX_\|error" "$LOG_ROOT/B08_failure_report.log" 2>/dev/null; then
        fail B08 "命令日志未见明确错误信息，见 logs/B08_failure_report.log"
        return
    fi
    pass B08 "退出码非 0；manifest status=failed 且含 AGENTX_* 错误码；Viz 生成失败报告；错误未被日志异常掩盖"
}

# B10 secret 全链路：api-key 与 env token 不得以明文出现在 AISBench 产物中
case_b10() {
    local level out_dir hits raw_hits saved_api saved_env saved_extra
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B10_secret"
    fresh_dir "$out_dir"
    saved_api="$API_KEY"; saved_env="$AGENTX_ENV"; saved_extra="$EXTRA_ARG"
    API_KEY="$SECRET_VALUE"
    AGENTX_ENV="API_TOKEN=$SECRET_VALUE;HF_HUB_OFFLINE=1"
    EXTRA_ARG="{ --api-key=$SECRET_VALUE }"
    run_ais "B10_secret" "$out_dir" "$level" "smoke" "$DURATION" "$TRACE_LIMIT"
    API_KEY="$saved_api"; AGENTX_ENV="$saved_env"; EXTRA_ARG="$saved_extra"
    if [ "$LAST_RC" -ne 0 ]; then
        fail B10 "带 secret 的 smoke 失败，rc=$LAST_RC，见 logs/B10_secret.log"
        return
    fi
    # AISBench 自有产物（manifest/plan/summary/configs/adapter 日志）不得含明文
    hits="$(find "$out_dir" -path '*/agentx_raw' -prune -o -type f -print 2>/dev/null \
        | xargs -r grep -l -- "$SECRET_VALUE" 2>/dev/null | head -n 5)"
    if [ -n "$hits" ]; then
        fail B10 "AISBench 产物含明文密钥：$hits"
        return
    fi
    # 上游原始产物不可修改，出现明文只告警（便于跟进 Harness 行为）
    raw_hits="$(find "$out_dir" -path '*/agentx_raw/*' -type f -print 2>/dev/null \
        | xargs -r grep -l -- "$SECRET_VALUE" 2>/dev/null | head -n 3)"
    [ -n "$raw_hits" ] && warn "B10 上游 agentx_raw 含明文密钥（不可修改，仅记录）：$raw_hits"
    if ! grep -rq -- "<redacted>" "$out_dir" 2>/dev/null; then
        fail B10 "执行计划未出现 <redacted> 占位"
        return
    fi
    if ! grep -rq -- "HF_HUB_OFFLINE" "$out_dir" 2>/dev/null; then
        warn "B10 未在产物中找到非敏感 env（HF_HUB_OFFLINE）记录"
    fi
    pass B10 "AISBench 产物无明文密钥，执行计划含 <redacted>，非敏感 env 可追踪"
}

# B14 适配层资源开销：采集进程树 RSS/线程峰值，确认日志管道持续消费、Viz 输入为 run 级摘要
case_b14() {
    local level out_dir sample_file n max_rss max_thr limit_kb log_file manifest summary size
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B14_resources"
    fresh_dir "$out_dir"
    sample_file="$RUN_ROOT/B14_resources.sample"
    RESOURCE_SAMPLE_FILE="$sample_file"
    run_ais "B14_resources" "$out_dir" "$level" "smoke" "$DURATION" "1"
    RESOURCE_SAMPLE_FILE=""
    if [ "$LAST_RC" -ne 0 ]; then
        fail B14 "采样式运行失败，rc=$LAST_RC，见 logs/B14_resources.log"
        return
    fi
    n=0; max_rss=0; max_thr=0
    if [ -f "$sample_file" ]; then
        while read -r _ rss thr; do
            [ -z "${rss:-}" ] && continue
            # 采样行可能被中断截断，非数字行直接丢弃，避免算术比较报错
            case "$rss$thr" in *[!0-9]*) continue ;; esac
            n=$((n + 1))
            [ "$rss" -gt "$max_rss" ] && max_rss="$rss"
            [ "$thr" -gt "$max_thr" ] && max_thr="$thr"
        done < "$sample_file"
    fi
    if [ "$n" -lt 3 ]; then
        fail B14 "资源采样点不足（$n），无法判定开销"
        return
    fi
    limit_kb=$((B14_RSS_LIMIT_MB * 1024))
    if [ "$max_rss" -gt "$limit_kb" ]; then
        fail B14 "适配层进程树 RSS 峰值 ${max_rss}KB 超过阈值 ${B14_RSS_LIMIT_MB}MB"
        return
    fi
    if [ "$max_thr" -gt "$B14_THREAD_LIMIT" ]; then
        fail B14 "适配层线程峰值 $max_thr 超过阈值 $B14_THREAD_LIMIT"
        return
    fi
    log_file="$LOG_ROOT/B14_resources.log"
    if [ ! -s "$log_file" ]; then
        fail B14 "stdout 未持续落盘，日志管道可能未消费"
        return
    fi
    if grep -qi "broken pipe\|BlockingIOError" "$log_file" 2>/dev/null; then
        fail B14 "日志管道出现阻塞/断管"
        return
    fi
    manifest="$(find_ais_manifest "$out_dir" "$level")"
    summary="$(find_ais_summary "$out_dir" "$level")"
    if [ ! -f "$manifest" ] || [ ! -f "$summary" ]; then
        fail B14 "缺少 manifest/summary：$manifest / $summary"
        return
    fi
    size="$(wc -c < "$summary" | tr -d ' ')"
    if [ "$size" -gt 524288 ]; then
        fail B14 "summary 体积 ${size}B 过大，Viz 输入可能随请求数膨胀"
        return
    fi
    pass B14 "RSS 峰值 ${max_rss}KB、线程峰值 $max_thr、采样 $n 点均低于阈值；日志持续落盘；summary ${size}B 为 run 级摘要"
}

# B19 配置文件入口 smoke：模型/语料/并发全部写在配置文件里，不传任何 AgentX CLI 参数
case_b19() {
    local out_dir cfg level duration trace_limit rc man scope concurrency
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B19_config_smoke"
    fresh_dir "$out_dir"
    mkdir -p "$out_dir"
    cfg="$out_dir/agentx_config.py"
    duration="${DURATION:-60}"
    trace_limit="${TRACE_LIMIT:-4}"
    # 用 Python 生成配置，避免路径/引号在 shell 里手工拼接
    B19_WORK_DIR="$out_dir" \
    B19_MODEL_ABBR="${MODEL_ABBR:-qwen}" B19_DATASET_ABBR="${DATASET_ABBR:-weka}" \
    B19_MODEL_NAME="$MODEL_NAME" B19_BASE_URL="$BASE_URL" B19_ENDPOINT="$ENDPOINT" \
    B19_MODEL_PATH="$MODEL_PATH" B19_VARIANT="$DATASET_VARIANT" \
    B19_DATASET_PATH="$DATASET_PATH" B19_AGENTX_PYTHON="$AGENTX_PYTHON" \
    B19_AGENTX_BIN="$AGENTX_BIN" B19_EXTRA_ARG="$EXTRA_ARG" \
    B19_TRUST="$TRUST_REMOTE_CODE" B19_API_KEY="$API_KEY" \
    "$PYTHON_BIN" - "$cfg" "$level" "$duration" "$trace_limit" <<'PY'
import os
import sys

path, level, duration, trace_limit = sys.argv[1:5]
env = os.environ
model = {
    "abbr": env["B19_MODEL_ABBR"],
    "model": env["B19_MODEL_NAME"],
    "url": env["B19_BASE_URL"],
    "endpoint": env["B19_ENDPOINT"],
    "path": env["B19_MODEL_PATH"],
}
if env.get("B19_TRUST") == "1":
    model["trust_remote_code"] = True
if env.get("B19_API_KEY"):
    model["api_key"] = env["B19_API_KEY"]
dataset_args = {
    "concurrency": int(level),
    "run_mode": "smoke",
    "duration": float(duration),
    "trace_limit": int(trace_limit),
    "variant": env["B19_VARIANT"],
}
if env.get("B19_DATASET_PATH"):
    dataset_args["dataset_path"] = env["B19_DATASET_PATH"]
if env.get("B19_AGENTX_PYTHON"):
    dataset_args["agentx_python"] = env["B19_AGENTX_PYTHON"]
if env.get("B19_AGENTX_BIN"):
    dataset_args["agentx_bin"] = env["B19_AGENTX_BIN"]
if env.get("B19_EXTRA_ARG"):
    dataset_args["extra_args"] = env["B19_EXTRA_ARG"]
with open(path, "w", encoding="utf-8") as handle:
    handle.write("work_dir = %r\n" % env["B19_WORK_DIR"])
    handle.write("models = %r\n" % [model])
    handle.write("datasets = %r\n" % [{"abbr": env["B19_DATASET_ABBR"], "args": dataset_args}])
    handle.write("summarizer = dict(attr='agentx')\n")
PY
    rc=$?
    if [ "$rc" -ne 0 ]; then
        fail B19 "生成配置文件失败，rc=$rc"
        return
    fi
    # 刻意不传 --url/--model-name/--batch-size：校验配置文件入口能独立完成配置
    run_cmd "B19_config_smoke_bs${level}" "$AISBENCH" "$cfg" --mode agentx
    rc=$LAST_RC
    if [ "$rc" -ne 0 ]; then
        fail B19 "命令失败，rc=$rc，见 logs/B19_config_smoke_bs${level}.log"
        return
    fi
    if ! validate_ais_run "$out_dir" "$level" "smoke"; then
        fail B19 "$VALIDATE_REASON"
        return
    fi
    man="$(find_ais_manifest "$out_dir" "$level")"
    scope="$(jget "$man" 'd.get("result",{}).get("comparison_scope")')"
    if [ "$scope" != "smoke" ]; then
        fail B19 "comparison_scope=$scope（预期 smoke）"
        return
    fi
    concurrency="$(jget "$man" '((d.get("agentx_command") or {}).get("parameters") or {}).get("--concurrency")')"
    if [ "$concurrency" != "$level" ]; then
        fail B19 "manifest --concurrency=$concurrency（预期 $level，配置文件未生效）"
        return
    fi
    pass B19 "exit=0，$((LAST_MS / 1000))s，配置文件入口，comparison_scope=smoke，$VALIDATE_REASON"
}

# B20 参数真实落地：--agentx-env 注入 Harness 子进程、--agentx-bin 自定义入口、AISBench 档间 --cooldown
case_b20() {
    local levels out_dir dump wrapper marker plan_file env_value cooldown_value duration trace_limit
    local missing=0 level run_dir hits=0
    levels="$MULTI_LEVELS"
    duration="${DURATION:-60}"
    trace_limit="${TRACE_LIMIT:-4}"
    out_dir="$RUN_ROOT/B20_params_injection"
    fresh_dir "$out_dir"
    mkdir -p "$out_dir"
    dump="$out_dir/agentx_child_env.txt"
    wrapper="$out_dir/agentx_bin_wrapper.sh"
    marker="aisbench-e2e-marker-$$"
    # 用包装入口先记录 Harness 子进程真实环境再原样转发，
    # 验证 --agentx-env 确实注入子进程，而不只是写进配置/命令回显。
    {
        printf '#!/usr/bin/env bash\n'
        printf 'env >> %q\n' "$dump"
        printf 'exec'
        printf ' %q' "${AGENTX_PREFIX[@]}"
        printf ' "$@"\n'
    } > "$wrapper"
    chmod +x "$wrapper"
    AGENTX_BIN="$wrapper"
    AGENTX_ENV="AGENTX_E2E_MARKER=$marker"
    AIS_COOLDOWN=2
    if ! run_ais "B20_params_injection" "$out_dir" "$levels" "smoke" "$duration" "$trace_limit"; then
        fail B20 "命令失败，rc=$LAST_RC，见 logs/B20_params_injection.log"
        return
    fi
    if ! grep -q "^AGENTX_E2E_MARKER=$marker$" "$dump" 2>/dev/null; then
        fail B20 "Harness 子进程环境里没有 AGENTX_E2E_MARKER，--agentx-env 未注入"
        return
    fi
    for level in $levels; do
        if ! validate_ais_run "$out_dir" "$level" "smoke"; then
            warn "B20 档位 $level 校验失败：$VALIDATE_REASON"
            missing=$((missing + 1))
            continue
        fi
        run_dir="$(find_ais_run_dir "$out_dir" "$level")"
        plan_file="$run_dir/execution_plan.redacted.json"
        env_value="$(jget "$plan_file" '(d.get("env") or {}).get("AGENTX_E2E_MARKER")')"
        if [ "$env_value" != "$marker" ]; then
            warn "B20 档位 $level 执行计划 env=$env_value（预期 $marker）"
            missing=$((missing + 1))
        fi
        cooldown_value="$(jget "$plan_file" 'int(d["cooldown"]) if d.get("cooldown") is not None else -1')"
        if [ "$cooldown_value" != "2" ]; then
            warn "B20 档位 $level 执行计划 cooldown=$cooldown_value（预期 2）"
            missing=$((missing + 1))
        fi
    done
    [ "$missing" -eq 0 ] || { fail B20 "$missing 项参数落地校验失败"; return; }
    hits="$(grep -rc 'before next concurrency level' "$out_dir" 2>/dev/null | awk -F: '{sum += $2} END {print sum + 0}')"
    set -- $levels
    if [ "$#" -ge 2 ] && [ "$hits" -lt 1 ]; then
        fail B20 "多档执行未出现档间冷却记录（--cooldown 2 未生效）"
        return
    fi
    pass B20 "env 已注入 Harness 子进程，agentx-bin 包装入口生效，cooldown=2，冷却记录 ${hits} 条，$((LAST_MS / 1000))s"
}

# B21 --trust-remote-code 透传：开启后 Harness 命令必须带 --tokenizer-trust-remote-code
case_b21() {
    local level out_dir run_dir plan_file duration trace_limit trust_flag tokenizer_path
    local missing=0
    level="${BATCH_SIZES%% *}"
    duration="${DURATION:-60}"
    trace_limit="${TRACE_LIMIT:-4}"
    out_dir="$RUN_ROOT/B21_trust_remote_code"
    fresh_dir "$out_dir"
    TRUST_REMOTE_CODE=1
    if ! run_ais "B21_trust_remote_code" "$out_dir" "$level" "smoke" "$duration" "$trace_limit"; then
        fail B21 "命令失败，rc=$LAST_RC，见 logs/B21_trust_remote_code.log"
        return
    fi
    if ! validate_ais_run "$out_dir" "$level" "smoke"; then
        fail B21 "smoke 校验失败：$VALIDATE_REASON"
        return
    fi
    run_dir="$(find_ais_run_dir "$out_dir" "$level")"
    plan_file="$run_dir/execution_plan.redacted.json"
    trust_flag="$(jget "$plan_file" '"--tokenizer-trust-remote-code" in (d.get("argv") or [])')"
    tokenizer_path="$(jget "$plan_file" 'd["argv"][d["argv"].index("--tokenizer") + 1] if "--tokenizer" in (d.get("argv") or []) else ""')"
    if [ "$trust_flag" != "True" ]; then
        warn "B21 命令缺少 --tokenizer-trust-remote-code（--trust-remote-code 未透传）"
        missing=$((missing + 1))
    fi
    if [ -z "$tokenizer_path" ]; then
        warn "B21 命令缺少 --tokenizer 取值，无法确认 trust flag 作用对象"
        missing=$((missing + 1))
    fi
    [ "$missing" -eq 0 ] || { fail B21 "$missing 项 --trust-remote-code 透传校验失败"; return; }
    pass B21 "--trust-remote-code 生效：--tokenizer ${tokenizer_path} 带 --tokenizer-trust-remote-code，$((LAST_MS / 1000))s"
}

# B23 agentx_raw 直通：AISBench 只保留 --mode agentx_raw，完整 agentx 命令写在 --agentx-extra-arg 里
# extra args 中与 AISBench 生成项（--output-artifact-dir/--concurrency 等）同名的片段会被忽略并记录，
# 以此验证“AISBench 参数优先”以及多档之间不会复用产物目录。
case_b23() {
    local level out_dir run_dir manifest_file extra duration trace_limit
    local variant_value source_value scope url_value url_count artifact_value
    local expected_variant expected_source expected_alias alias_value expected_artifact
    local ignored_artifact
    local missing=0
    level="${BATCH_SIZES%% *}"
    duration="${DURATION:-60}"
    trace_limit="${TRACE_LIMIT:-4}"
    out_dir="$RUN_ROOT/B23_raw_extra_arg"
    fresh_dir "$out_dir"
    extra="{ --url ${BASE_URL%/} --endpoint $ENDPOINT --model $MODEL_NAME --concurrency $level"
    if [ -z "$DATASET_ALIAS" ]; then
        # 公共数据集别名由 AISBench 注册表决定，raw 模式需在 extra args 里显式给出。
        DATASET_ALIAS="$("$PYTHON_BIN" -c 'import sys; from ais_bench.benchmark.tasks.custom_tasks.agentx_spec import DATASETS; print(DATASETS[sys.argv[1]]["alias"])' "$DATASET_VARIANT" 2>/dev/null)"
    fi
    if [ -z "$DATASET_ALIAS" ]; then
        fail B23 "无法确定公共数据集别名，请显式设置 DATASET_ALIAS"
        return
    fi
    # raw 直通固定走公共语料：本地 --hf-weka-dataset 会让语料来源变成 local，
    # comparison_scope 恒为 internal_only，与用例要求的 official_agentx/invalid 口径冲突。
    # --unsafe-override 仅用于放行 benchmark 模式下的 smoke 级时长/条数覆盖，结果按 invalid 记录。
    extra+=" --public-dataset $DATASET_ALIAS --unsafe-override"
    [ -n "$MODEL_PATH" ] && extra+=" --tokenizer $MODEL_PATH"
    [ -n "$API_KEY" ] && extra+=" --api-key $API_KEY"
    # 与 AISBench 生成的 --output-artifact-dir 同名：应被忽略并记录在 ignored_extra_args。
    extra+=" --output-artifact-dir $out_dir/custom_artifacts"
    extra+=" --benchmark-duration $duration --num-dataset-entries $trace_limit }"

    # 只给 AISBench 命令入口与 Harness 定位参数，其余全部由 extra args 描述。
    # 注意：agentx_raw 不接受 --agentx-run-mode 等口径参数，run mode 按 benchmark 推导。
    AIS_CMD=("$AISBENCH" --mode agentx_raw
        --work-dir "$out_dir" --agentx-extra-arg "$extra")
    [ -n "$AGENTX_PYTHON" ] && AIS_CMD+=(--agentx-python "$AGENTX_PYTHON")
    [ -n "$AGENTX_BIN" ] && AIS_CMD+=(--agentx-bin "$AGENTX_BIN")
    agentx_env_args
    if [ ${#AGENTX_ENV_ARGS[@]} -gt 0 ]; then
        AIS_CMD+=("${AGENTX_ENV_ARGS[@]}")
    fi
    if ! run_cmd "B23_raw_extra_arg" "${AIS_CMD[@]}"; then
        fail B23 "命令失败，rc=$LAST_RC，见 logs/B23_raw_extra_arg.log"
        return
    fi
    if ! validate_ais_run "$out_dir" "$level" "smoke" "raw"; then
        fail B23 "产物校验失败：$VALIDATE_REASON"
        return
    fi
    run_dir="$(find_ais_run_dir "$out_dir" "$level" "raw")"
    manifest_file="$run_dir/manifest.json"
    variant_value="$(jget "$manifest_file" 'd["dataset"]["variant"]')"
    source_value="$(jget "$manifest_file" 'd["dataset"]["source"]')"
    scope="$(jget "$manifest_file" 'd["result"]["comparison_scope"]')"
    url_value="$(jget "$manifest_file" 'd["agentx_command"]["parameters"].get("--url")')"
    url_count="$(jget "$manifest_file" 'd["run_params"]["command"].count("--url")')"
    artifact_value="$(jget "$manifest_file" 'd["agentx_command"]["parameters"].get("--output-artifact-dir", "")')"
    # 溯源信息取自最终命令：--public-dataset 映射到 registry（B23 固定公共语料）。
    expected_variant="$DATASET_VARIANT"
    expected_source="public"
    expected_alias="$DATASET_ALIAS"
    alias_value="$(jget "$manifest_file" 'd["dataset"]["registry_alias"] or ""')"
    [ "$variant_value" = "$expected_variant" ] || { warn "B23 dataset.variant=$variant_value（预期 $expected_variant）"; missing=$((missing + 1)); }
    [ "$source_value" = "$expected_source" ] || { warn "B23 dataset.source=$source_value（预期 $expected_source）"; missing=$((missing + 1)); }
    if [ -n "$expected_alias" ]; then
        [ "$alias_value" = "$expected_alias" ] || { warn "B23 dataset.registry_alias=$alias_value（预期 $expected_alias）"; missing=$((missing + 1)); }
    fi
    case "$scope" in
        official_agentx|invalid) ;;
        *) warn "B23 comparison_scope=$scope（raw 未设置 run-mode，预期按 benchmark 口径推导）"; missing=$((missing + 1));;
    esac
    [ "$url_value" = "${BASE_URL%/}" ] || { warn "B23 extra args 的 --url 未生效：$url_value"; missing=$((missing + 1)); }
    [ "$url_count" = "1" ] || { warn "B23 命令里 --url 出现 $url_count 次（预期 1，基础命令不应重复注入）"; missing=$((missing + 1)); }
    # extra args 与 AISBench 生成的产物目录同名，必须以 AISBench 为准并记录忽略项
    expected_artifact="$("$PYTHON_BIN" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$run_dir/agentx_raw")"
    ignored_artifact="$(jget "$manifest_file" '((d["agentx_command"].get("ignored_extra_args")) or []).count("--output-artifact-dir")')"
    [ "$artifact_value" = "$expected_artifact" ] || { warn "B23 --output-artifact-dir=$artifact_value（预期 AISBench 生成：$expected_artifact）"; missing=$((missing + 1)); }
    [ "$ignored_artifact" = "1" ] || { warn "B23 ignored_extra_args 未记录 --output-artifact-dir（实际 $ignored_artifact 次）"; missing=$((missing + 1)); }
    # 产物目录由 AISBench 按档位生成，summary 日志仍要按 manifest 的 raw_artifacts 定位到上游 console 指标
    summary_log="$(dirname "$(dirname "$(dirname "$manifest_file")")")/logs/$(jget "$manifest_file" "d['run_id']")/agentx_summary.log"
    grep -q "LLM Metrics: Effective" "$summary_log" 2>/dev/null || { warn "B23 agentx_summary.log 缺少上游 console 指标：$summary_log"; missing=$((missing + 1)); }
    [ "$missing" -eq 0 ] || { fail B23 "$missing 项 raw 直通校验失败"; return; }
    pass B23 "raw 直通生效：命令主体由 extra args 描述，--url 1 次，variant/source 来自命令，同名产物目录覆盖按 AISBench 优先被忽略并记录，summary 日志含 console 指标，scope=$scope（benchmark 口径），$((LAST_MS / 1000))s"
}

# B11 正式 benchmark 单并发（固定 benchmark 模式与 BENCH_DURATION，不再跟随 RUN_MODE）
case_b11() {
    local level out_dir saved_dataset_path manifest scope summary request_count
    level="${BATCH_SIZES%% *}"
    out_dir="$RUN_ROOT/B11_benchmark_bs${level}"
    fresh_dir "$out_dir"
    # B11 是公共语料正式验收：即使全局设置了 DATASET_PATH 也不能传给 AISBench，
    # 否则语料来源变成 local，comparison_scope 必然是 internal_only，测不出 official_agentx 口径。
    saved_dataset_path="$DATASET_PATH"
    DATASET_PATH=""
    if ! run_ais "B11_benchmark_bs${level}" "$out_dir" "$level" "benchmark" "$BENCH_DURATION" ""; then
        DATASET_PATH="$saved_dataset_path"
        fail B11 "命令失败，rc=$LAST_RC，见 logs/B11_benchmark_bs${level}.log"
        return
    fi
    if ! validate_ais_run "$out_dir" "$level" "benchmark"; then
        DATASET_PATH="$saved_dataset_path"
        fail B11 "$VALIDATE_REASON"
        return
    fi
    DATASET_PATH="$saved_dataset_path"
    manifest="$(find_ais_manifest "$out_dir" "$level")"
    scope="$(jget "$manifest" 'd["result"].get("comparison_scope") or ""')"
    if [ "$scope" != "official_agentx" ]; then
        fail B11 "comparison_scope=$scope（公共语料正式口径应为 official_agentx），manifest=$manifest"
        return
    fi
    # 公共语料分支在 validate_ais_run 里不校验样本量，这里按用例口径补上 request_count >= MIN_SAMPLES
    summary="$(find_ais_summary "$out_dir" "$level")"
    request_count="$(jget "$summary" '((d.get("request_count") or {}).get("avg"))')"
    if ! awk -v v="${request_count:-0}" -v m="$MIN_SAMPLES" 'BEGIN{exit !(v + 0 >= m)}'; then
        fail B11 "样本量不足：request_count=${request_count:-缺失} < ${MIN_SAMPLES}，summary=$summary"
        return
    fi
    pass B11 "exit=0，$((LAST_MS / 1000))s，scope=$scope，request_count=$request_count，$VALIDATE_REASON"
}

# B13 多档串行：每档独立 run 目录/manifest，档间冷却可在日志中看到
case_b13() {
    local levels out_dir level missing=0 cooldowns
    levels="$MULTI_LEVELS"
    out_dir="$RUN_ROOT/B13_multi_benchmark"
    fresh_dir "$out_dir"
    if ! run_ais "B13_multi_benchmark" "$out_dir" "$levels" "$RUN_MODE" "$DURATION" "$TRACE_LIMIT"; then
        fail B13 "命令失败，rc=$LAST_RC，见 logs/B13_multi_benchmark.log"
        return
    fi
    for level in $levels; do
        if [ ! -f "$(find_ais_manifest "$out_dir" "$level")" ]; then
            warn "B13 缺少档位 $level 的 manifest"
            missing=$((missing + 1))
            continue
        fi
        if ! validate_ais_run "$out_dir" "$level" "$RUN_MODE"; then
            warn "B13 档位 $level 校验失败：$VALIDATE_REASON"
            missing=$((missing + 1))
        fi
    done
    [ "$missing" -eq 0 ] || { fail B13 "$missing 个档位未通过（档位：$levels）"; return; }

    cooldowns="$(grep -rc 'before next concurrency level' "$out_dir" 2>/dev/null | awk -F: '{sum += $2} END {print sum + 0}')"
    if [ "$COOLDOWN" -gt 0 ] && [ "$cooldowns" = "0" ]; then
        warn "B13 未在日志中找到档间冷却记录（COOLDOWN=$COOLDOWN）"
    fi
    pass B13 "$levels 档串行完成，$((LAST_MS / 1000))s，冷却记录 $cooldowns 条"
}

# C01 AISBench 与 AgentX 直跑结果一致性
case_c01() {
    local concurrency case_dir i out rc trace_limit checkpoint max_rounds level_rc
    local -a failed_levels=()
    local -a checkpoints=()
    read -ra checkpoints <<< "$C01_CHECKPOINTS"
    max_rounds=0
    for checkpoint in "${checkpoints[@]}"; do
        [ "$checkpoint" -gt "$max_rounds" ] && max_rounds="$checkpoint"
    done
    for concurrency in $C01_LEVELS; do
        case_dir="$RUN_ROOT/C01/bs${concurrency}"
        fresh_dir "$case_dir"
        mkdir -p "$case_dir"
        # 并发 8 档只发 8 条 trace，两端保持同口径，避免高并发档下 trace 排队吃满时长；
        # 并发 1 档沿用 TRACE_LIMIT（默认 4），轨迹数量足够铺满 900s。
        if [ "$concurrency" = "8" ]; then
            trace_limit=8
        else
            trace_limit="${TRACE_LIMIT:-4}"
        fi
        level_rc=0
        for i in $(seq 1 "$max_rounds"); do
            # 两端开跑前都清理服务端 KV 前缀缓存，避免上一端/上一轮驻留前缀污染对比
            reset_prefix_cache
            run_ais "C01_ais_bs${concurrency}_r${i}" "$case_dir/aisbench_run$i" \
                "$concurrency" "smoke" "$C01_DURATION" "$trace_limit" \
                || warn "C01 AISBench 第 $i 次失败"
            cooldown

            reset_prefix_cache
            mkdir -p "$case_dir/direct_run$i"
            build_direct_cmd "$case_dir/direct_run$i" "$concurrency" "smoke" "$C01_DURATION" "$trace_limit"
            run_cmd "C01_direct_bs${concurrency}_r${i}" "${DIRECT_CMD[@]}" \
                || warn "C01 AgentX 直跑第 $i 次失败"
            cooldown

            # 到达检查点（默认第 3、10 轮）时，基于已完成的 1..i 轮输出一份对比结果
            for checkpoint in "${checkpoints[@]}"; do
                [ "$checkpoint" = "$i" ] || continue
                out="$("$PYTHON_BIN" - "$case_dir" "$concurrency" "$ERROR_LIMIT" \
                    "$RESULT_ROOT/C01_compare_batchsize_${concurrency}_rounds${i}.csv" "$MIN_SAMPLES" 2>&1 <<'PY'
import glob
import json
import os
import statistics
import sys

case_dir, concurrency, limit, csv_path, min_samples = sys.argv[1:6]
limit = float(limit)
min_samples = int(min_samples)

# AISBench 侧产物：<work-dir>/<时间戳>/performances/<run_id>/agentx_summary.json
ais_paths = sorted(glob.glob(os.path.join(
    case_dir, "aisbench_run*", "**", "performances",
    "agentx_*_batchsize_%s" % concurrency, "agentx_summary.json"), recursive=True))
# 直跑侧产物：<output-artifact-dir> 下的 profile_export_aiperf.json
direct_paths = sorted(glob.glob(os.path.join(
    case_dir, "direct_run*", "**", "profile_export_aiperf.json"), recursive=True))
if not direct_paths:
    direct_paths = sorted(p for p in glob.glob(
        os.path.join(case_dir, "direct_run*", "**", "*.json"), recursive=True)
        if "profile_export" in os.path.basename(p))

if not ais_paths or not direct_paths:
    sys.exit("缺少可对比结果：aisbench=%d direct=%d" % (len(ais_paths), len(direct_paths)))

# 检查点文件名为 ..._rounds<轮次>.csv，轮次不足说明中间有运行失败，不做部分轮次对比
expected_rounds = int(os.path.basename(csv_path).rsplit("rounds", 1)[1].split(".")[0])
if len(ais_paths) < expected_rounds or len(direct_paths) < expected_rounds:
    sys.exit("轮次不足：期望 %d 轮，aisbench=%d direct=%d"
             % (expected_rounds, len(ais_paths), len(direct_paths)))

# (metric, field, strict)：strict=True 参与 PASS/FAIL，False 仅展示
# 吞吐类只有 avg；时延与序列长度同时有 avg/p90，逐项对比。
METRICS = [
    ("request_throughput", "avg", True),
    ("output_token_throughput", "avg", True),
    ("input_token_throughput", "avg", True),
    ("total_token_throughput", "avg", True),
    ("time_to_first_token", "avg", True),
    ("time_to_first_token", "p90", True),
    ("inter_token_latency", "avg", True),
    ("inter_token_latency", "p90", True),
    ("request_latency", "avg", True),
    ("request_latency", "p90", True),
    ("input_sequence_length", "avg", True),
    ("input_sequence_length", "p90", True),
    ("output_sequence_length", "avg", True),
    ("output_sequence_length", "p90", True),
    # 总量/count/时长会因"900s 截止 + grace 窗口是否容纳最后一条长请求"而变化，
    # 属于收尾边界效应而非适配层差异，只展示不参与判定。
    ("total_isl", "avg", False),
    ("total_osl", "avg", False),
    ("request_count", "avg", False),
    ("benchmark_duration", "avg", False),
]

# 对比表使用 AgentX 自身输出的指标名（与 agentx_summary.csv / 控制台一致），
# 不直接暴露 agentx_summary.json 的 snake_case 键名。
AGENTX_METRIC_NAMES = {
    "request_throughput": "Request Throughput",
    "output_token_throughput": "Output Token Throughput",
    "input_token_throughput": "Input Token Throughput",
    "total_token_throughput": "Total Token Throughput",
    "time_to_first_token": "Time to First Token",
    "inter_token_latency": "Inter Token Latency",
    "request_latency": "Request Latency",
    "input_sequence_length": "Input Sequence Length",
    "output_sequence_length": "Output Sequence Length",
    "total_isl": "Total Input Sequence Length",
    "total_osl": "Total Output Sequence Length",
    "request_count": "Request Count",
    "benchmark_duration": "Benchmark Duration",
}


def load(paths):
    docs = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            docs.append(json.load(handle))
    return docs


def values(docs, key, field):
    result = []
    for doc in docs:
        item = doc.get(key)
        if isinstance(item, dict) and isinstance(item.get(field), (int, float)):
            result.append(float(item[field]))
    return result


ais_docs = load(ais_paths)
direct_docs = load(direct_paths)


def sample_counts(docs):
    counts = []
    for doc in docs:
        item = doc.get("request_count")
        if isinstance(item, dict) and isinstance(item.get("avg"), (int, float)):
            counts.append(float(item["avg"]))
    return counts


for label, docs in (("aisbench", ais_docs), ("agentx", direct_docs)):
    counts = sample_counts(docs)
    if not counts:
        sys.exit("%s 侧缺少 request_count，无法判断样本量" % label)
    if min(counts) < min_samples:
        sys.exit("%s 侧样本量不足：request_count=%s（要求 >= %d）"
                 % (label, ["%g" % value for value in counts], min_samples))

rows = []
bad = []
for key, field, strict in METRICS:
    name = AGENTX_METRIC_NAMES.get(key, key)
    left = values(ais_docs, key, field)
    right = values(direct_docs, key, field)
    if not left or not right:
        rows.append([name, field, "", "", "", "SKIP"])
        continue
    a = statistics.fmean(left)
    b = statistics.fmean(right)
    error = abs(a - b) / abs(b) * 100 if b else float("inf")
    if not strict:
        status = "INFO"
    else:
        status = "PASS" if error <= limit else "FAIL"
        if status == "FAIL":
            bad.append("%s.%s=%.4f%%" % (name, field, error))
    rows.append([name, field, "%.6f" % a, "%.6f" % b, "%.4f" % error, status])

with open(csv_path, "w", encoding="utf-8") as handle:
    handle.write("metric,field,aisbench_mean,agentx_mean,rel_error_pct,status\n")
    for row in rows:
        handle.write(",".join(row) + "\n")

print("并发 %s 对比（共 %d 轮，AISBench 样本 %d，直跑样本 %d）"
      % (concurrency, len(ais_docs), len(ais_paths), len(direct_paths)))
print("%-36s %14s %14s %10s %6s" % ("metric", "aisbench", "agentx", "err%", "status"))
for row in rows:
    print("%-36s %14s %14s %10s %6s" % (row[0], row[2] or "-", row[3] or "-",
                                        row[4] or "-", row[5]))
print("明细：%s" % csv_path)
if bad:
    sys.exit("以下指标超过 %.2f%%：%s" % (limit, ", ".join(bad)))
PY
)"
                rc=$?
                log "$out"
                if [ "$rc" -ne 0 ]; then
                    if [ "$i" -eq "$max_rounds" ]; then
                        level_rc=1
                    else
                        warn "C01 bs${concurrency} 第 ${i} 轮对比未通过（仅记录，最终以第 ${max_rounds} 轮为准）"
                    fi
                fi
            done
        done
        [ "$level_rc" -eq 0 ] || failed_levels+=("bs${concurrency}")
    done
    if [ ${#failed_levels[@]} -gt 0 ]; then
        fail C01 "以下并发档未通过：${failed_levels[*]}（检查点 ${C01_CHECKPOINTS} 轮，明细见 $RESULT_ROOT）"
        return
    fi
    pass C01 "全部并发档各指标误差 <= ${ERROR_LIMIT}%（检查点 ${C01_CHECKPOINTS} 轮，最终以第 ${max_rounds} 轮为准，明细见 $RESULT_ROOT）"
}

# C02 AISBench 与 AgentX 直跑耗时对比
case_c02() {
    local csv="$RESULT_ROOT/C02_timing.csv"
    local duration concurrency mode trace_limit dir ais_ms direct_ms
    local expected rows
    printf 'mode,duration_s,concurrency,aisbench_ms,agentx_ms,delta_ms,overhead_pct\n' > "$csv"
    for duration in $TIMING_DURATIONS; do
        if [ "$duration" -ge 900 ] 2>/dev/null; then
            mode="benchmark"; trace_limit=""
        else
            mode="smoke"; trace_limit="${TRACE_LIMIT:-4}"
        fi
        for concurrency in $TIMING_CONCURRENCIES; do
            log "耗时对比：mode=$mode duration=${duration}s concurrency=$concurrency"
            dir="$RUN_ROOT/C02/${mode}_${duration}s_bs${concurrency}"
            fresh_dir "$dir"
            # 两端计时前都清理服务端 KV 前缀缓存，保证耗时对比从同一状态起跑
            reset_prefix_cache
            run_ais "C02_ais_${mode}_${duration}s_bs${concurrency}" "$dir/aisbench" \
                "$concurrency" "$mode" "$duration" "$trace_limit" \
                || warn "C02 AISBench 运行失败，仍记录耗时"
            ais_ms="$LAST_MS"
            cooldown

            reset_prefix_cache
            mkdir -p "$dir/direct"
            build_direct_cmd "$dir/direct" "$concurrency" "$mode" "$duration" "$trace_limit"
            run_cmd "C02_direct_${mode}_${duration}s_bs${concurrency}" "${DIRECT_CMD[@]}" \
                || warn "C02 AgentX 直跑失败，仍记录耗时"
            direct_ms="$LAST_MS"
            cooldown

            awk -v mode="$mode" -v d="$duration" -v c="$concurrency" \
                -v a="$ais_ms" -v b="$direct_ms" 'BEGIN {
                    delta = a - b;
                    pct = (b > 0) ? delta / b * 100 : 0;
                    printf "%s,%s,%s,%.0f,%.0f,%.0f,%.2f\n", mode, d, c, a, b, delta, pct;
                }' >> "$csv"
        done
    done

    expected=$(( $(printf '%s\n' $TIMING_DURATIONS | wc -l) * $(printf '%s\n' $TIMING_CONCURRENCIES | wc -l) ))
    rows=$(( $(wc -l < "$csv") - 1 ))
    [ "$rows" = "$expected" ] || { fail C02 "耗时记录行数=$rows（预期 $expected）"; return; }
    if awk -F, 'NR>1 && ($4+0 == 0 || $5+0 == 0) {exit 1}' "$csv"; then
        log "$(cat "$csv")"
        pass C02 "$expected 组时长x并发耗时对比完成（$csv）"
    else
        fail C02 "存在 0 耗时记录（命令未真正执行），见 $csv"
    fi
}

# C03 同核数架构对比：单机只产出本架构 CSV，跨架构需在两台机器各跑一次再合并
case_c03() {
    local arch levels csv concurrency i dir seconds summary rows expected
    local -a failed_runs=()
    arch="$(uname -m)"
    levels="$C03_LEVELS"
    csv="$RESULT_ROOT/C03_arch_${arch}.csv"
    printf 'arch,batch_size,run,status,aisbench_ms,request_throughput,output_token_throughput,ttft_p90,itl_p90,request_latency_p90\n' > "$csv"
    for concurrency in $levels; do
        for i in $(seq 1 "$REPEATS"); do
            dir="$RUN_ROOT/C03/${arch}/bs${concurrency}/run$i"
            fresh_dir "$dir"
            run_ais "C03_${arch}_bs${concurrency}_r${i}" "$dir" \
                "$concurrency" "$RUN_MODE" "$DURATION" "$TRACE_LIMIT" \
                || warn "C03 档位 $concurrency 第 $i 次失败"
            seconds="$LAST_MS"
            summary="$(find_ais_summary "$dir" "$concurrency")"
            if [ -f "$summary" ]; then
                "$PYTHON_BIN" - "$summary" "$arch" "$concurrency" "$i" "$seconds" "$csv" <<'PY'
import json
import sys

path, arch, concurrency, run, seconds, csv_path = sys.argv[1:7]
with open(path, encoding="utf-8") as handle:
    doc = json.load(handle)


def value(key, field):
    item = doc.get(key)
    if isinstance(item, dict) and isinstance(item.get(field), (int, float)):
        return "%.6f" % float(item[field])
    return ""


row = [arch, concurrency, run, "ok", seconds,
       value("request_throughput", "avg"),
       value("output_token_throughput", "avg"),
       value("time_to_first_token", "p90"),
       value("inter_token_latency", "p90"),
       value("request_latency", "p90")]
with open(csv_path, "a", encoding="utf-8") as handle:
    handle.write(",".join(row) + "\n")
PY
            else
                # 失败运行也落一行，避免行数统计把「运行失败」误报成「脚本少写行」
                warn "C03 缺少 summary：$summary"
                printf '%s,%s,%s,failed,%s,,,,,\n' \
                    "$arch" "$concurrency" "$i" "$seconds" >> "$csv"
                failed_runs+=("bs${concurrency}/run${i}")
            fi
            cooldown
        done
    done

    rows=$(( $(wc -l < "$csv") - 1 ))
    expected=$(( $(printf '%s\n' $levels | wc -l) * REPEATS ))
    [ "$rows" = "$expected" ] || { fail C03 "架构对比记录行数=$rows（预期 $expected）"; return; }
    if [ ${#failed_runs[@]} -gt 0 ]; then
        fail C03 "有 ${#failed_runs[@]} 次运行无 summary：${failed_runs[*]}（详见 $csv）"
        return
    fi
    log "$(cat "$csv")"
    pass C03 "$arch 架构 $expected 条记录（$csv），需在另一架构机器用相同命令生成后合并"
}

selected() {
    local id="$1" item
    if [ ${#ONLY[@]} -gt 0 ]; then
        for item in "${ONLY[@]}"; do [ "$item" = "$id" ] && return 0; done
        return 1
    fi
    for item in ${SKIP[@]+"${SKIP[@]}"}; do [ "$item" = "$id" ] && return 1; done
    return 0
}

on_signal() {
    local sig="$1" code="$2"
    INTERRUPTED=1
    log "[WARN] 收到 SIG$sig，开始回收子进程组（当前用例产物可能不完整）"
    kill_child_tree
    log "[WARN] 子进程组已回收，退出"
    exit "$code"
}

on_exit() {
    # 正常结束兜底回收；中断路径已在 on_signal 里回收过，这里只补一次 AIPerf 孤儿清理
    [ "$INTERRUPTED" -eq 0 ] && kill_child_tree
    cleanup_aiperf_orphans
    if [ "$LOCK_HELD" -eq 1 ]; then
        flock -u 200 2>/dev/null || true
        rm -f "$LOCK_FILE"
        LOCK_HELD=0
    fi
    rm -f "$RUN_PID_FILE"
    echo
    echo "================ 执行汇总 ================"
    if [ ${#RESULTS[@]} -gt 0 ]; then
        printf '%s\n' "${RESULTS[@]}" | tee -a "$SUMMARY_FILE"
    fi
    echo "------------------------------------------"
    echo "PASS=$TOTAL_OK FAIL=$TOTAL_FAIL SKIP=$TOTAL_SKIP"
    echo "运行目录：$RUN_ROOT"
    echo "用例日志：$LOG_ROOT"
    echo "结果文件：$RESULT_ROOT"
    echo "=========================================="
}

# 在独立子 shell 中执行单个用例：子 shell 内的任何异常只影响本条用例
run_one() {
    local id="$1" lc rc line
    lc=$(printf '%s' "$id" | tr '[:upper:]' '[:lower:]')
    RESULT_FILE="$LOG_ROOT/$id.result"
    rm -f "$RESULT_FILE"
    log ">>> $id 开始（$(case_desc "$id")）"
    (
        trap - EXIT INT TERM
        RESULT_FILE="$LOG_ROOT/$id.result"
        "case_$lc"
    ) &
    # 后台 + wait：父 shell 处于 wait 时收到 INT/TERM 会立刻执行 trap，
    # 否则前台子 shell 会让 trap 一直等到用例结束才触发。
    CASE_PID=$!
    wait "$CASE_PID"
    rc=$?
    CASE_PID=""
    if [ -s "$RESULT_FILE" ]; then
        while IFS= read -r line; do
            RESULTS+=("$line")
        done < "$RESULT_FILE"
        if grep -q ' FAIL ' "$RESULT_FILE"; then
            TOTAL_FAIL=$((TOTAL_FAIL + 1))
        elif grep -q ' SKIP ' "$RESULT_FILE"; then
            TOTAL_SKIP=$((TOTAL_SKIP + 1))
        else
            TOTAL_OK=$((TOTAL_OK + 1))
        fi
    else
        RESULTS+=("$(printf '%-4s %-4s %s' "$id" FAIL "用例异常退出（rc=$rc），无结果记录，见 logs/$id.log")")
        TOTAL_FAIL=$((TOTAL_FAIL + 1))
    fi
    return 0
}

# 启动前预检：只告警不中断，保证后台批跑不会因为环境小问题整体退出
preflight() {
    log "仓库=$ROOT 运行目录=$RUN_ROOT"
    log "模型=$MODEL_NAME 服务=${BASE_URL%/}$ENDPOINT 语料=$DATASET_VARIANT"
    log "用例模式=$RUN_MODE 并发=$BATCH_SIZES C01并发=$C01_LEVELS C01轮次=$C01_CHECKPOINTS C02并发=$TIMING_CONCURRENCIES 重复=$REPEATS 误差阈值=${ERROR_LIMIT}% bench时长=${BENCH_DURATION}s C01时长=${C01_DURATION}s 最小样本=${MIN_SAMPLES}"
    if [ "$CASE_TIMEOUT" -gt 0 ] && [ "$CASE_TIMEOUT" -lt $((C01_DURATION + 2400)) ]; then
        warn "CASE_TIMEOUT=${CASE_TIMEOUT}s 可能不足以支撑 C01 单轮（${C01_DURATION}s smoke + warmup），建议 >= $((C01_DURATION + 2400))"
    fi

    command -v "$AISBENCH" >/dev/null 2>&1 \
        || die "找不到 $AISBENCH，请先激活 ais_bench 环境"
    command -v "$PYTHON_BIN" >/dev/null 2>&1 \
        || die "找不到 $PYTHON_BIN，请通过 PYTHON_BIN 指定"

    log "AgentX 入口：${AGENTX_PREFIX[*]}"
    "${AGENTX_PREFIX[@]}" --help >/dev/null 2>&1 \
        || warn "agentx 命令不可用，B03/B04/B11/B13/C01/C02 预计失败"

    if [ -n "$AGENTX_PYTHON" ]; then
        "$AGENTX_PYTHON" - <<'PY' || warn "agentx-harness 环境检查失败（B03 起预计失败）"
import sys
try:
    import importlib.metadata as meta
    version = meta.version("agentx-harness")
except Exception as exc:
    sys.exit("无法读取 agentx-harness 版本：%s" % exc)
if version != "1.0.13":
    sys.exit("需要 agentx-harness==1.0.13，当前：%s" % version)
if sys.version_info[:2] not in ((3, 11), (3, 12), (3, 13)):
    sys.exit("Harness 需要 Python 3.11~3.13，当前：%s" % sys.version.split()[0])
upstream = [d for d in meta.distributions()
            if (d.metadata.get("Name") or "").lower() == "aiperf"]
if upstream:
    sys.exit("检测到上游 PyPI aiperf，与 agentx-harness 冲突，请使用隔离环境")
print("agentx-harness %s / Python %s OK" % (version, sys.version.split()[0]))
PY
    fi

    if [ "$SERVICE_CHECK" = "1" ] && command -v curl >/dev/null 2>&1; then
        local models_url="${BASE_URL%/}/v1/models" served
        served=$(curl -fsS -m 10 "$models_url" 2>/dev/null \
            | "$PYTHON_BIN" -c 'import json,sys; print(" ".join(m.get("id","") for m in json.load(sys.stdin).get("data", [])))' \
            2>/dev/null || true)
        if [ -z "$served" ]; then
            warn "服务不可用或未暴露 /v1/models（$models_url），真实 Harness 用例预计失败"
        else
            case " $served " in
                *" $MODEL_NAME "*) log "模型校验通过：$MODEL_NAME（服务端：$served）" ;;
                *) warn "MODEL_NAME=$MODEL_NAME 不在服务端模型列表 [$served] 中，请求会 404" ;;
            esac
        fi
    fi

    cat <<EOF

请确认以下运行前提（脚本无法自动校验）：
  1. 被测服务 max-model-len >= 262144，且已开启 prefix caching；
  2. 每个并发档位使用全新服务实例/输出目录，禁止跨档复用服务端缓存；
  3. 正式 benchmark 单次运行时长 >= 900 秒，短跑仅用于 smoke；
  4. 本地语料 DATASET_PATH 指向包含 traces.jsonl 的目录。
EOF
}

main() {
    local item known id holder
    while [ $# -gt 0 ]; do
        case "$1" in
            --only)
                ONLY_SET=1
                shift
                while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do ONLY+=("$1"); shift; done
                ;;
            --skip)
                shift
                while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do SKIP+=("$1"); shift; done
                ;;
            --clean) CLEAN=1; shift ;;
            --dry-run) DRY_RUN=1; shift ;;
            --list) LIST_ONLY=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *) echo "未知参数：$1" >&2; usage; exit 2 ;;
        esac
    done

    if [ "$ONLY_SET" -eq 1 ] && [ ${#ONLY[@]} -eq 0 ]; then
        echo "--only 至少需要一个用例 ID（用 --list 查看）" >&2
        exit 2
    fi

    if [ "$LIST_ONLY" -eq 1 ]; then
        printf '%-5s %s\n' "ID" "说明"
        for id in "${CASES[@]}"; do
            printf '%-5s %s\n' "$id" "$(case_desc "$id")"
        done
        exit 0
    fi

    # 校验 --only/--skip 中的用例 ID，避免拼错后静默不执行
    for item in ${ONLY[@]+"${ONLY[@]}"} ${SKIP[@]+"${SKIP[@]}"}; do
        known=0
        for id in "${CASES[@]}"; do
            if [ "$item" = "$id" ]; then known=1; break; fi
        done
        [ "$known" -eq 1 ] || { echo "未知用例 ID：$item（用 --list 查看）" >&2; exit 2; }
    done

    if [ "$DRY_RUN" -eq 1 ]; then
        for id in "${CASES[@]}"; do
            if selected "$id"; then
                printf '%s %s\n' "$id" "$(case_desc "$id")"
            else
                printf '%s (skipped)\n' "$id"
            fi
        done
        exit 0
    fi

    # 单实例锁：两轮 nightly 并行会同时压测同一服务，指标互相污染，
    # 后面的 AIPerf 兜底回收也可能误杀另一轮的进程。
    exec 200>>"$LOCK_FILE"
    if ! flock -n 200; then
        holder="$(head -n 1 "$LOCK_FILE" 2>/dev/null)"
        echo "另一个 run_agentx_e2e.sh 正在运行（${holder:+PID $holder，}锁文件：$LOCK_FILE）；" >&2
        echo "确需并行请显式指定不同的 LOCK_FILE 与 WORK_ROOT。" >&2
        exit 3
    fi
    LOCK_HELD=1
    printf '%s\n' "$$" > "$LOCK_FILE"

    # 上一轮若被 SIGKILL、机器重启或 OOM 杀掉，on_exit 不会执行，残留的 aiperf
    # 会继续压测并污染本轮指标；此时已持有单实例锁，按名字清理本用户的 aiperf 是安全的。
    # 副作用：同一用户手动启动的 agentx profile 也会被一并回收，请避开 nightly 运行窗口。
    cleanup_aiperf_orphans

    require_base
    resolve_runtime

    if [ "$CLEAN" -eq 1 ]; then
        find "$WORK_ROOT" -maxdepth 1 -type d -name 'nightly_*' \
            ! -name "nightly_$RUN_TS" -exec rm -rf {} + 2>/dev/null || true
        log "已清理 $WORK_ROOT/nightly_* 旧目录（保留本次 nightly_$RUN_TS）"
    fi

    preflight

    for id in "${CASES[@]}"; do
        if selected "$id"; then
            run_one "$id"
        else
            skip "$id" "未在本次范围"
        fi
    done

    if [ "$TOTAL_FAIL" -gt 0 ]; then
        exit 1
    fi
    exit 0
}

trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap on_exit EXIT
main "$@"
