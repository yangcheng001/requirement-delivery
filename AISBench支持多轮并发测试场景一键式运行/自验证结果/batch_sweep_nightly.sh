#!/usr/bin/env bash
# =============================================================================
# AISBench 并发批量压测 B01~B21 夜间批跑脚本
# （编号沿用用例表，B06/B09/B13 已移除，编号保留空洞）
#
# 用例来源：batch_sweep_test_cases.csv 第 13 行起的业务命令
# 约定：
#   - 每个用例在独立子 shell 中执行，日志 $LOG_ROOT/<用例>.log、结果 $LOG_ROOT/<用例>.result
#   - 每个用例执行前先清理自己的 work-dir，避免上一次运行残留导致误判
#   - 单条失败 / 超时 / 异常退出都不会中断后续用例；末尾输出汇总
#   - 用例之间不共享状态：退出码、超时、日志目录均为单条用例私有
#
# 用法：
#   bash batch_sweep_nightly.sh                      # 全部执行
#   bash batch_sweep_nightly.sh --only B02 B03 B12   # 只跑指定用例
#   bash batch_sweep_nightly.sh --skip B14 B13       # 跳过指定用例
#   bash batch_sweep_nightly.sh --clean              # 先删除 output/sweep_bNN 旧目录
#   bash batch_sweep_nightly.sh --dry-run            # 只打印将执行的用例列表
#
# 后台夜间执行：
#   nohup setsid bash batch_sweep_nightly.sh >/dev/null 2>&1 &
#   tail -f output/nightly_<时间戳>/summary.txt
#
# 可覆盖的环境变量：
#   MODEL_PATH（默认 /mnt/weight/Qwen3.8-27B-w8a8，加载 tokenizer 用）
#   MODEL_NAME（默认 qwen3.8，必须是服务端 /v1/models 返回的 id，否则请求 404）
#   HOST_IP（127.0.0.1）、HOST_PORT（8000）
#   OUT_ROOT（默认 <repo>/output）、LOG_ROOT（默认 <repo>/output/nightly_<时间戳>）
#   AIS_BENCH_BIN（默认 ais_bench）、PYTHON_BIN（默认 python）、CASE_TIMEOUT（默认 3600s）
#   GEN_KWARGS：非空时自动追加到所有跑推理的用例，
#               固定输出长度建议 export GEN_KWARGS='{"temperature":0.01,"ignore_eos":true}'
#
# 前置条件：
#   - HOST_IP:HOST_PORT 上的 vLLM 服务已就绪
#   - B16/B17 需要 synthetic_gen_string 数据集配置可用
# =============================================================================
set -u
set -o pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUT_ROOT="${OUT_ROOT:-$REPO_ROOT/output}"
MODEL_PATH="${MODEL_PATH:-/mnt/weight/Qwen3.8-27B-w8a8}"
# 服务端注册的模型 id（curl /v1/models 的 data[0].id），不是权重路径
MODEL_NAME="${MODEL_NAME:-qwen3.8}"
HOST_IP="${HOST_IP:-127.0.0.1}"
HOST_PORT="${HOST_PORT:-8000}"
AIS_BENCH_BIN="${AIS_BENCH_BIN:-ais_bench}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MANIFEST_NAME="combos_manifest.json"
CASE_TIMEOUT="${CASE_TIMEOUT:-3600}"

RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${LOG_ROOT:-$OUT_ROOT/nightly_$RUN_TS}"
CASES=(B01 B02 B03 B04 B05 B07 B08 B10 B11 B12 B14 B15 B16 B17 B18 B19 B20 B21)

ONLY=()
SKIP=()
CLEAN=0
DRY_RUN=0
RESULTS=()
TOTAL_OK=0
TOTAL_FAIL=0
LAST_RC=0
LAST_DURATION=0
GEN_ARGS=()
if [ -n "${GEN_KWARGS:-}" ]; then
  GEN_ARGS=(--generation-kwargs "$GEN_KWARGS")
fi

usage() {
  sed -n '2,36p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# 日志目录先建好：--help / 参数错误提前退出时 on_exit 也要能写 summary.txt
mkdir -p "$LOG_ROOT" || { echo "无法创建日志目录：$LOG_ROOT" >&2; exit 1; }

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_ROOT/summary.txt"
}

# 当前用例的结果文件；用例在子 shell 中执行，结果写文件回传给父 shell
RESULT_FILE=""

record() {
  local line
  line=$(printf '%-4s %-4s %s' "$1" "$2" "$3")
  # 追加而非覆盖：已经 FAIL 的用例不会被后续 PASS 覆盖掉
  [ -n "$RESULT_FILE" ] && printf '%s\n' "$line" >> "$RESULT_FILE"
  log "$line"
  return 0
}

pass() { record "$1" PASS "$2"; }
fail() { record "$1" FAIL "$2"; }

# 跳过只发生在父 shell，直接汇总，不走结果文件
skip() {
  RESULTS+=("$(printf '%-4s %-4s %s' "$1" SKIP "$2")")
  log "SKIP $1 $2"
}

# 每个用例跑之前清掉自己的 work-dir，避免上一次运行残留造成误判
fresh_dir() {
  local dir="$1"
  [ -n "$dir" ] && rm -rf "$dir"
  return 0
}

# AISBench 会把 --work-dir 变成 <work-dir>/<时间戳>/，manifest 与汇总产物都在这一层。
# 这里在 work-dir 下（最多 3 层）定位 combos_manifest.json，兼容新旧目录结构；
# 找不到时返回空串。
manifest_path() {
  local base="$1" found
  [ -d "$base" ] || return 0
  found=$(find "$base" -maxdepth 3 -name "$MANIFEST_NAME" 2>/dev/null | sort | tail -n 1)
  [ -n "$found" ] && printf '%s\n' "$found"
  return 0
}

# 实际产物目录：manifest 所在目录（两者同级）；没有 manifest 时取最新的时间戳子目录
artifact_dir() {
  local base="$1" man sub
  man=$(manifest_path "$base")
  if [ -n "$man" ]; then
    dirname "$man"
    return 0
  fi
  sub=$(find "$base" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | sort | tail -n 1)
  printf '%s\n' "${sub:-$base}"
}

# jget <json 文件> <python 表达式，用 d 引用已加载的数据>
jget() {
  "$PYTHON_BIN" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"
}

# run_case <用例> <ok|fail> <ais_bench 参数...>
# 返回 0 表示退出码符合预期，1 表示不符（已记 FAIL）
run_case() {
  local id="$1" expect="$2" logfile start
  shift 2
  logfile="$LOG_ROOT/$id.log"
  start=$(date +%s)
  # timeout 默认新建进程组，超时先 TERM 整个进程组，30s 后仍在则 KILL，
  # 避免残留子进程占着显存/端口影响后续用例
  (cd "$REPO_ROOT" && timeout -k 30 "$CASE_TIMEOUT" "$AIS_BENCH_BIN" "$@") >"$logfile" 2>&1
  LAST_RC=$?
  LAST_DURATION=$(( $(date +%s) - start ))
  if [ "$LAST_RC" -eq 124 ] || [ "$LAST_RC" -eq 137 ]; then
    fail "$id" "超时（>${CASE_TIMEOUT}s，已强制回收），见 $id.log"
    return 1
  fi
  if [ "$expect" = ok ] && [ "$LAST_RC" -ne 0 ]; then
    fail "$id" "退出码 $LAST_RC（预期 0），耗时 ${LAST_DURATION}s，见 $id.log"
    return 1
  fi
  if [ "$expect" = fail ] && [ "$LAST_RC" -eq 0 ]; then
    fail "$id" "退出码 0（预期非 0），耗时 ${LAST_DURATION}s，见 $id.log"
    return 1
  fi
  return 0
}

# 跑推理的用例：额外附加 GEN_KWARGS
# 用 ${arr[@]+...} 展开：bash 4.2/4.3 在 set -u 下展开空数组会报 unbound variable
run_infer() {
  run_case "$1" "$2" "${@:3}" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"}
}

case_b01() {
  fresh_dir "$OUT_ROOT/sweep_b01"
  run_infer B01 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 16 --num-prompts 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --num-warmups 1 --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$OUT_ROOT/sweep_b01" || return
  [ -z "$(manifest_path "$OUT_ROOT/sweep_b01")" ] \
    || { fail B01 "单档路径不应生成 combos_manifest.json"; return; }
  # 单任务没有「任务之间」的冷却，日志不应出现 Cooldown（对照 B21）
  [ "$(grep -c 'before launching task' "$LOG_ROOT/B01.log" 2>/dev/null || true)" = "0" ] \
    || { fail B01 "单档路径不应出现 Cooldown 日志"; return; }
  pass B01 "exit=0，${LAST_DURATION}s，未生成 manifest，无 Cooldown"
}

case_b02() {
  local dir="$OUT_ROOT/sweep_b02" n vals man rundir
  fresh_dir "$dir"
  run_infer B02 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 4 8 16 --num-prompts 4 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --num-warmups 1 --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B02 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  rundir=$(dirname "$man")
  n=$(jget "$man" 'len(d["combos"])')
  [ "$n" = "3" ] || { fail B02 "combo 数量=$n（预期 3）"; return; }
  vals=$(jget "$man" 'sorted({c["model_config"]["model_name"] for c in d["combos"]})')
  [ "$vals" = "['$MODEL_NAME']" ] \
    || { fail B02 "model_config.model_name=$vals（预期 $MODEL_NAME）"; return; }
  [ -f "$rundir/batch_perf_summary.csv" ] || { fail B02 "缺少 batch_perf_summary.csv（$rundir）"; return; }
  [ -f "$rundir/batch_perf_report.html" ] || { fail B02 "缺少 batch_perf_report.html（$rundir）"; return; }
  pass B02 "exit=0，${LAST_DURATION}s，3 组合 + CSV/HTML（$rundir）"
}

case_b03() {
  fresh_dir "$OUT_ROOT/sweep_b03"
  run_case B03 fail \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 8 16 32 --num-prompts 32 --request-count 32 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  [ ! -d "$OUT_ROOT/sweep_b03" ] \
    || { fail B03 "校验失败时不应创建结果目录"; return; }
  pass B03 "exit=$LAST_RC（一侧列表一侧标量被拒，要求一一对应）"
}

case_b04() {
  fresh_dir "$OUT_ROOT/sweep_b04"
  run_case B04 fail \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 1 8 16 --num-prompts 1 8 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  [ ! -d "$OUT_ROOT/sweep_b04" ] \
    || { fail B04 "校验失败时不应创建结果目录"; return; }
  pass B04 "exit=$LAST_RC（双列表不等长被拒）"
}

case_b05() {
  local dir="$OUT_ROOT/sweep_b05"
  fresh_dir "$dir"
  run_infer B05 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 64 --num-prompts 16 --request-count 64 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  grep -qi "concurrency window" "$LOG_ROOT/B05.log" \
    || { fail B05 "日志缺少 concurrency window 告警"; return; }
  pass B05 "exit=0，含并发窗口告警，${LAST_DURATION}s"
}

case_b07() {
  local dir="$OUT_ROOT/sweep_b07" vals man
  fresh_dir "$dir"
  run_infer B07 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 4 8 16 --num-prompts 4 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --no-stream --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B07 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  vals=$(jget "$man" 'sorted({c["model_config"]["ttft_valid"] for c in d["combos"]})')
  [ "$vals" = "[False]" ] \
    || { fail B07 "ttft_valid=$vals（预期 [False]）"; return; }
  pass B07 "exit=0，非流式组合 ttft_valid=false"
}

case_b08() {
  local dir="$OUT_ROOT/sweep_b08" rc_size ps req man
  fresh_dir "$dir"
  run_infer B08 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 8 16 32 --num-prompts 8 16 32 --request-count 32 \
    --tokenid-config-request-size 8192 --tokenid-config-prefix-len 4096 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B08 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  rc_size=$(jget "$man" 'sorted({c["dataset_config"]["RequestSize"] for c in d["combos"]})')
  ps=$(jget "$man" 'sorted({c["dataset_config"]["PrefixLen"] for c in d["combos"]})')
  req=$(jget "$man" 'sorted({c["request_count"] for c in d["combos"]})')
  [ "$rc_size" = "[8192]" ] && [ "$ps" = "[4096]" ] && [ "$req" = "[32]" ] \
    || { fail B08 "RequestSize=$rc_size PrefixLen=$ps RequestCount=$req"; return; }
  pass B08 "exit=0，数据集字段写入 manifest"
}

case_b10() {
  run_case B10 fail \
    --models vllm_api_stream_chat vllm_api_general_chat \
    --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 4 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --model-abbr same --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  pass B10 "exit=$LAST_RC（abbr 冲突被拒）"
}

case_b11() {
  # V07 仅在多组合展开时生效（单档/配置文件路径沿用既有行为），故用两档触发
  run_case B11 fail \
    --models vllm_api_stream_chat \
    --datasets synthetic_gen_tokenid synthetic_gen --mode perf \
    --batch-size 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  grep -Fq 'Only one random synthetic dataset' "$LOG_ROOT/B11.log" \
    || { fail B11 "日志缺少 V07 多合成数据集报错"; return; }
  pass B11 "exit=$LAST_RC（多档 + 多个随机合成数据集被拒）"
}

# B12 不跑推理：核对 B02 产物
case_b12() {
  local dir="$OUT_ROOT/sweep_b02" rundir hits rows
  rundir=$(artifact_dir "$dir")
  [ -f "$rundir/batch_perf_summary.csv" ] || { fail B12 "缺少 B02 的 CSV（$rundir），请先跑 B02"; return; }
  [ -f "$rundir/batch_perf_report.html" ] || { fail B12 "缺少 B02 的 HTML（$rundir）"; return; }
  # 只检查三个对外交付产物；AISBench 会在 configs/ 下自动落盘配置快照
  # （含 api_key=None 等既有字段），不属于本次交付需要脱敏的范围。
  hits=$(grep -il "api_key" \
    "$rundir/$MANIFEST_NAME" "$rundir/batch_perf_summary.csv" "$rundir/batch_perf_report.html" \
    2>/dev/null | wc -l)
  [ "$hits" = "0" ] || { fail B12 "产物中出现 api_key（$hits 个文件）"; return; }
  rows=$("$PYTHON_BIN" -c 'import csv,sys; print(sum(1 for _ in csv.reader(open(sys.argv[1]))))' \
    "$rundir/batch_perf_summary.csv")
  pass B12 "CSV/HTML 齐全（$rundir），CSV 共 $rows 行，无 api_key"
}

case_b14() {
  local dir="$OUT_ROOT/sweep_b14" n man
  fresh_dir "$dir"
  run_infer B14 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 1 2 4 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 80000 90000 100000 \
    --num-prompts 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 8 --request-count 8 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B14 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  n=$(jget "$man" 'len(d["combos"])')
  [ "$n" = "20" ] || { fail B14 "combo 数量=$n（预期 20）"; return; }
  pass B14 "exit=0，20 组合，${LAST_DURATION}s"
}

case_b15() {
  fresh_dir "$OUT_ROOT/sweep_b15"
  run_infer B15 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 16 --num-prompts 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$OUT_ROOT/sweep_b15" || return
  [ -z "$(manifest_path "$OUT_ROOT/sweep_b15")" ] \
    || { fail B15 "单元素列表不应生成 combos_manifest.json"; return; }
  pass B15 "exit=0，单元素列表等价单值路径"
}

case_b16() {
  local dir="$OUT_ROOT/sweep_b16" types req man rundir
  fresh_dir "$dir"
  run_infer B16 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_string --mode perf \
    --batch-size 8 16 32 --num-prompts 8 16 32 --request-count 32 \
    --string-config-input '{"Method":"uniform","Params":{"MinValue":100,"MaxValue":200}}' \
    --string-config-output '{"Method":"uniform","Params":{"MinValue":50,"MaxValue":100}}' \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B16 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  rundir=$(dirname "$man")
  types=$(jget "$man" 'sorted({c["dataset_config"]["Type"] for c in d["combos"]})')
  req=$(jget "$man" 'sorted({c["request_count"] for c in d["combos"]})')
  [ "$types" = "['string']" ] && [ "$req" = "[32]" ] \
    || { fail B16 "Type=$types RequestCount=$req"; return; }
  [ -f "$rundir/batch_perf_summary.csv" ] || { fail B16 "缺少 batch_perf_summary.csv（$rundir）"; return; }
  pass B16 "exit=0，string 数据集 sweep 完成"
}

case_b17() {
  run_case B17 fail \
    --models vllm_api_stream_chat --datasets synthetic_gen_string --mode perf \
    --batch-size 8 --request-count 16 \
    --tokenid-config-request-size 8192 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  pass B17 "exit=$LAST_RC（tokenid 参数误用于 string 数据集被拒）"
}

case_b18() {
  local dir="$OUT_ROOT/sweep_b18" n man
  fresh_dir "$dir"
  run_infer B18 ok \
    --models vllm_api_stream_chat --datasets gsm8k_gen --mode perf \
    --batch-size 8 16 32 --num-prompts 8 16 32 \
    --model-name "$MODEL_NAME" --path "$MODEL_PATH" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B18 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  n=$(jget "$man" 'len(d["combos"])')
  [ "$n" = "3" ] || { fail B18 "combo 数量=$n（预期 3）"; return; }
  pass B18 "exit=0，非合成数据集 3 组合"
}

# V10：--generation-kwargs 里的 stream 会覆盖请求体 stream，但客户端仍按模型级 stream 解析，
# 必须在启动前拒绝。这里不能再附加 GEN_ARGS，否则会覆盖掉用例自身的 --generation-kwargs。
case_b19() {
  fresh_dir "$OUT_ROOT/sweep_b19"
  run_case B19 fail \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 8 16 --num-prompts 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --generation-kwargs '{"stream": true}' \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" || return
  grep -q 'must not contain the .stream. key' "$LOG_ROOT/B19.log" \
    || { fail B19 "日志缺少 V10 报错（generation-kwargs 含 stream）"; return; }
  grep -q -- '--no-stream' "$LOG_ROOT/B19.log" \
    || { fail B19 "日志未提示改用 --stream/--no-stream"; return; }
  [ ! -d "$OUT_ROOT/sweep_b19" ] \
    || { fail B19 "校验失败时不应创建结果目录"; return; }
  pass B19 "exit=$LAST_RC（generation-kwargs 含 stream 被拒）"
}

# 重复并发档会拼出相同的 -bs{N} 后缀，导致输出路径冲突
case_b20() {
  fresh_dir "$OUT_ROOT/sweep_b20"
  run_case B20 fail \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 8 8 16 --num-prompts 8 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} || return
  # 报错文案带反引号：`--batch-size` contains duplicate value(s): 8
  # 用 -F 固定串并从 `contains` 起匹配，避免反引号与正则元字符干扰
  grep -Fq 'contains duplicate value(s): 8' "$LOG_ROOT/B20.log" \
    || { fail B20 "日志缺少重复 batch-size 报错"; return; }
  [ ! -d "$OUT_ROOT/sweep_b20" ] \
    || { fail B20 "校验失败时不应创建结果目录"; return; }
  pass B20 "exit=$LAST_RC（重复 batch-size 被拒）"
}

# 冷却发生在「任务之间」：3 个串行任务共 2 次，与 B01（1 个任务 0 次）对照
case_b21() {
  local dir="$OUT_ROOT/sweep_b21" n man cooldowns
  fresh_dir "$dir"
  run_infer B21 ok \
    --models vllm_api_stream_chat --datasets synthetic_gen_tokenid --mode perf \
    --batch-size 4 8 16 --num-prompts 4 8 16 --request-count 16 \
    --tokenid-config-request-size 1024 --tokenid-config-prefix-len 0 \
    --max-num-workers 1 \
    --path "$MODEL_PATH" --model-name "$MODEL_NAME" \
    --host-ip "$HOST_IP" --host-port "$HOST_PORT" \
    --work-dir "$dir" || return
  man=$(manifest_path "$dir")
  [ -n "$man" ] || { fail B21 "缺少 combos_manifest.json（$dir 下未找到）"; return; }
  n=$(jget "$man" 'len(d["combos"])')
  [ "$n" = "3" ] || { fail B21 "combo 数量=$n（预期 3）"; return; }
  cooldowns=$(grep -c 'before launching task' "$LOG_ROOT/B21.log" 2>/dev/null || true)
  [ "$cooldowns" = "2" ] \
    || { fail B21 "Cooldown 日志=$cooldowns 条（预期 2，任务之间各一次）"; return; }
  pass B21 "exit=0，3 任务串行，Cooldown 2 次"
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

on_exit() {
  echo
  echo "================ 执行汇总 ================"
  if [ ${#RESULTS[@]} -gt 0 ]; then
    printf '%s\n' "${RESULTS[@]}" | tee -a "$LOG_ROOT/summary.txt"
  fi
  echo "------------------------------------------"
  echo "PASS=$TOTAL_OK FAIL=$TOTAL_FAIL  日志目录：$LOG_ROOT"
  echo "=========================================="
}

# 在独立子 shell 中执行单个用例：子 shell 内的任何异常（set -u、意外 exit、崩溃）
# 只影响本条用例本身；父 shell 依据结果文件判定，结果文件缺失即记 FAIL 并继续下一条
run_one() {
  local id="$1" lc result rc line
  lc=$(printf '%s' "$id" | tr '[:upper:]' '[:lower:]')
  result="$LOG_ROOT/$id.result"
  rm -f "$result"
  log ">>> $id 开始"
  (
    trap - EXIT
    RESULT_FILE="$result"
    "case_$lc"
  )
  rc=$?
  if [ -s "$result" ]; then
    while IFS= read -r line; do
      RESULTS+=("$line")
    done < "$result"
    if grep -q ' FAIL ' "$result"; then
      TOTAL_FAIL=$((TOTAL_FAIL + 1))
    else
      TOTAL_OK=$((TOTAL_OK + 1))
    fi
  else
    RESULTS+=("$(printf '%-4s %-4s %s' "$id" FAIL "用例异常退出（rc=$rc），无结果记录，见 $id.log")")
    TOTAL_FAIL=$((TOTAL_FAIL + 1))
  fi
  return 0
}

main() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --only)
        shift
        while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do ONLY+=("$1"); shift; done
        ;;
      --skip)
        shift
        while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do SKIP+=("$1"); shift; done
        ;;
      --clean) CLEAN=1; shift ;;
      --dry-run) DRY_RUN=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "未知参数：$1" >&2; usage; exit 2 ;;
    esac
  done

  [ -d "$REPO_ROOT" ] || { echo "仓库目录不存在：$REPO_ROOT" >&2; exit 1; }
  command -v "$AIS_BENCH_BIN" >/dev/null 2>&1 \
    || { echo "找不到 $AIS_BENCH_BIN，请先激活 ais_bench 环境" >&2; exit 1; }
  command -v "$PYTHON_BIN" >/dev/null 2>&1 \
    || { echo "找不到 $PYTHON_BIN" >&2; exit 1; }

  mkdir -p "$LOG_ROOT"
  log "仓库=$REPO_ROOT 输出=$OUT_ROOT 日志=$LOG_ROOT"
  log "模型=$MODEL_NAME 服务=http://$HOST_IP:$HOST_PORT"
  [ -n "${GEN_KWARGS:-}" ] && log "GEN_KWARGS=$GEN_KWARGS"

  # 启动前校验：MODEL_NAME 必须出现在服务端 /v1/models 的 id 列表里，
  # 否则每个推理请求都会 404，warmup 全挂（TINFER-RUNTIME-001）
  if command -v curl >/dev/null 2>&1; then
    models_json=$(curl -sf --max-time 5 "http://$HOST_IP:$HOST_PORT/v1/models" || true)
    if [ -z "$models_json" ]; then
      log "WARNING: 服务不可达（http://$HOST_IP:$HOST_PORT），除 B13 外用例预计失败"
    else
      served=$(printf '%s' "$models_json" | "$PYTHON_BIN" -c \
        'import json,sys; print(" ".join(m.get("id","") for m in json.load(sys.stdin).get("data", [])))' \
        2>/dev/null || true)
      if [ -z "$served" ]; then
        log "WARNING: 无法解析 /v1/models 返回，跳过模型名校验"
      else
        case " $served " in
          *" $MODEL_NAME "*)
            log "模型校验通过：$MODEL_NAME（服务端可用：$served）" ;;
          *)
            log "WARNING: MODEL_NAME=$MODEL_NAME 不在服务端模型列表 [$served] 中，请求会 404"
            log "WARNING: 请用 MODEL_NAME=<真实 id> 覆盖，例如 MODEL_NAME=${served%% *}" ;;
        esac
      fi
    fi
  fi

  if [ "$DRY_RUN" = 1 ]; then
    local id
    for id in "${CASES[@]}"; do
      selected "$id" && echo "$id" || echo "$id (skipped)"
    done
    exit 0
  fi

  if [ "$CLEAN" = 1 ]; then
    local id
    for id in "${CASES[@]}"; do
      rm -rf "$OUT_ROOT/sweep_$(printf '%s' "$id" | tr '[:upper:]' '[:lower:]')"
    done
    log "已清理 $OUT_ROOT/sweep_b* 旧目录"
  fi

  local id
  for id in "${CASES[@]}"; do
    if selected "$id"; then
      run_one "$id"
    else
      skip "$id" "未在本次范围"
    fi
  done
}

trap on_exit EXIT
main "$@"
