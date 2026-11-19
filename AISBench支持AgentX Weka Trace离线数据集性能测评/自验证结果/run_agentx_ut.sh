#!/usr/bin/env bash
# AISBench AgentX UT 批量执行脚本
# 用例来源：agentx_test_cases.csv 中的 U01-U30（无 U15）、I01-I04、R01
# 需要真实推理服务/多硬件/镜像构建的 B*、C* 用例不在本脚本自动执行。
set -u
set -o pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT" || exit 2

PYTHON="${PYTHON:-python}"
SELECT=""
WITH_REGRESSION=1
LOG_ROOT="${LOG_ROOT:-$ROOT/agentx_ut_logs}"
LIST_ONLY=0

usage() {
    cat <<'EOF'
用法：bash run_agentx_ut.sh [选项]

选项：
  --python <path>     指定 Python 解释器，默认取环境变量 PYTHON 或 python
  --case <ID[,ID]>    只执行指定用例，例如 --case U08,I01；可重复使用逗号分隔
  --no-regression     跳过 R01 既有链路回归
  --log-dir <dir>     日志根目录，默认 <repo_root>/agentx_ut_logs
  --list              只列出用例，不执行
  -h, --help          显示帮助

示例：
  bash run_agentx_ut.sh --python /opt/conda/envs/ais_bench/bin/python
  bash run_agentx_ut.sh --case U08,U17,I01
  bash run_agentx_ut.sh --no-regression
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python)
            [[ $# -lt 2 ]] && { echo "缺少 --python 参数值" >&2; exit 2; }
            PYTHON="$2"; shift 2 ;;
        --case)
            [[ $# -lt 2 ]] && { echo "缺少 --case 参数值" >&2; exit 2; }
            if [[ -z "$SELECT" ]]; then
                SELECT="$2"
            else
                SELECT="$SELECT,$2"
            fi
            shift 2 ;;
        --no-regression)
            WITH_REGRESSION=0; shift ;;
        --log-dir)
            [[ $# -lt 2 ]] && { echo "缺少 --log-dir 参数值" >&2; exit 2; }
            LOG_ROOT="$2"; shift 2 ;;
        --list)
            LIST_ONLY=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "未知参数：$1" >&2
            usage >&2
            exit 2 ;;
    esac
done

# 用例表：ID|说明|测试文件|pytest -k 表达式（为空表示按文件全跑）
CASES=(
    "U01|CLI 参数解析|tests/UT/cli/test_agentx.py|ArgumentParser"
    "U02|纯 CLI 配置构造|tests/UT/cli/test_agentx.py|minimal_cli or custom_endpoint_is_mapped or smoke_cli_fields"
    "U03|CLI 启动前拒绝非法输入 / agentx_raw 入口|tests/UT/cli/test_agentx.py|missing_required_args or missing_variant or full_chat_completions_url or invalid_endpoint or duplicate_concurrency or config_file_validation_errors or raw_mode or base_args_required"
    "U04|CLI 覆盖配置优先级|tests/UT/cli/test_agentx.py|explicit_cli_overrides or config_file_uses_agentx_override_without_model_type or config_file_keeps_work_dir_summarizer or example_config_template"
    "U05|配置快照脱敏与恢复|tests/UT/cli/test_agentx.py|snapshot_is_redacted"
    "U06|并发、冷却与看门狗超时参数校验|tests/UT/tasks/custom_tasks/test_agentx_task.py|concurrency_levels or invalid_concurrency or cooldown_default or required_model_url or process_timeout"
    "U07|benchmark 与 smoke 时长政策|tests/UT/tasks/custom_tasks/test_agentx_task.py|smoke_duration_and_trace_limit_policy or smoke_defaults_are_applied_when_unset"
    "U08|extra args 透传与最终命令回读|tests/UT/tasks/custom_tasks/test_agentx_task.py|extra_args_passthrough or extra_args_override_flag_options or extra_args_flag_dedup_needs_no_known_flag_list or raw_mode or raw_command or engine_is_skipped or raw_dataset or output_artifact_dir or scenario"
    "U09|variant 必填校验|tests/UT/tasks/custom_tasks/test_agentx_task.py tests/UT/cli/test_agentx.py|variant_must_be_explicit or missing_variant"
    "U10|benchmark 命令 golden|tests/UT/tasks/custom_tasks/test_agentx_task.py|public_benchmark_command_golden or custom_endpoint_is_forwarded"
    "U11|local 与 smoke 命令 golden|tests/UT/tasks/custom_tasks/test_agentx_task.py|local_and_smoke_command_golden or benchmark_duration_override_is_forwarded"
    "U12|命令与日志脱敏|tests/UT/tasks/custom_tasks/test_agentx_task.py|command_redaction"
    "U13|本地数据 SHA256 强校验|tests/UT/tasks/custom_tasks/test_agentx_task.py|local_hash_match_and_mismatch_policy"
    "U14|Harness 环境预检|tests/UT/tasks/custom_tasks/test_agentx_task.py|probe_accepts or probe_rejects"
    "U16|Task 数据集形状和 run ID|tests/UT/tasks/custom_tasks/test_agentx_task.py|direct_and_legacy_nested"
    "U17|dry-run 生命周期|tests/UT/tasks/custom_tasks/test_agentx_task.py|dry_run_writes"
    "U18|启动失败结构化结果|tests/UT/tasks/custom_tasks/test_agentx_task.py|start_failure_writes"
    "U19|summary 解析异常分类|tests/UT/tasks/custom_tasks/test_agentx_task.py|summary_missing_corrupt_schema"
    "U20|判定与指标本体分离|tests/UT/tasks/custom_tasks/test_agentx_result.py|complete_validity_and_no_metric_copy"
    "U21|有效性状态分离|tests/UT/tasks/custom_tasks/test_agentx_result.py|submission_invalid or smoke_hash_mismatch or local_verified"
    "U22|非有限值与原子写|tests/UT/tasks/custom_tasks/test_agentx_result.py|missing_metrics_unknown_schema or json_safe_and_atomic"
    "U23|时延指标原始值透传|tests/UT/summarizers/test_agentx_summarizer.py|manifest_row_passes_through_raw_metric_values"
    "U24|上游 CSV 与 console 日志透传|tests/UT/summarizers/test_agentx_summarizer.py|finalize_run_writes_slot_artifacts or finalize_run_reads_console_log"
    "U25|屏幕与档位 summary 日志同源|tests/UT/summarizers/test_agentx_summarizer.py|summarize_reads_manifests or console_log or does_not_rewrite"
    "U26|Viz 部分损坏与全缺结果|tests/UT/summarizers/test_agentx_summarizer.py|partial_corrupt or no_manifests or artifacts"
    "U27|Workflow 注册与 Worker 直接执行|tests/UT/cli/test_agentx.py|workflow_registration or worker_directly_executes"
    "U28|reuse 复用目录语义与 --reuse --dry-run 拒绝|tests/UT/cli/test_agentx.py tests/UT/tasks/custom_tasks/test_agentx_task.py|reuse_keeps_full_workflow or reuse_still_requires or reuse_with_dry_run or reuse_overwrites or reuse_keeps_files or rejects_existing_artifacts"
    "U29|失败后汇总与退出码|tests/UT/cli/test_agentx.py|run_failure_is_raised_after_viz"
    "U30|Harness 入口环境一致性|tests/UT/tasks/custom_tasks/test_agentx_task.py|agentx_entry_stays"
    "I01|假 Harness 成功全链路|tests/UT/tasks/custom_tasks/test_agentx_integration.py|success_full_chain or multiple_concurrency_levels"
    "I02|假 Harness submission invalid|tests/UT/tasks/custom_tasks/test_agentx_integration.py|submission_invalid_keeps"
    "I03|假 Harness 异常矩阵|tests/UT/tasks/custom_tasks/test_agentx_integration.py|failure_cancelled_missing"
    "I04|AgentX 新增测试整体回归|tests/UT/cli/test_agentx.py tests/UT/tasks/custom_tasks/test_agentx_task.py tests/UT/tasks/custom_tasks/test_agentx_result.py tests/UT/tasks/custom_tasks/test_agentx_integration.py tests/UT/summarizers/test_agentx_summarizer.py|"
    "R01|既有 CLI 与 Task 回归|tests/UT/cli/test_argument_parser.py tests/UT/cli/test_config_manager.py tests/UT/cli/test_workers.py tests/UT/tasks/test_base.py|"
)

case_selected() {
    local case_id="$1"
    [[ -z "$SELECT" ]] && return 0
    local item
    local -a items
    IFS=',' read -ra items <<< "$SELECT"
    for item in "${items[@]}"; do
        item="${item// /}"
        [[ "$item" == "$case_id" ]] && return 0
    done
    return 1
}

case_exists() {
    local target="$1" entry case_id
    for entry in "${CASES[@]}"; do
        IFS='|' read -r case_id _ _ _ <<< "$entry"
        [[ "$case_id" == "$target" ]] && return 0
    done
    return 1
}

validate_selection() {
    [[ -z "$SELECT" ]] && return 0
    local item
    local -a items
    IFS=',' read -ra items <<< "$SELECT"
    for item in "${items[@]}"; do
        item="${item// /}"
        [[ -z "$item" ]] && continue
        if ! case_exists "$item"; then
            echo "错误：未知用例 ID：$item（用 --list 查看可用用例）" >&2
            exit 2
        fi
    done
}

# pytest 退出码 -> 失败原因，便于直接定位
pytest_rc_reason() {
    case "$1" in
        1) echo "存在失败用例" ;;
        2) echo "测试执行被中断" ;;
        3) echo "pytest 内部错误" ;;
        4) echo "pytest 用法错误（命令或参数不合法）" ;;
        5) echo "未收集到任何测试（-k 选择器可能已过期）" ;;
        *) echo "未知退出码" ;;
    esac
}

# 去掉日志中的 ANSI 颜色码：仓库 tests/pytest.ini 可能开启 --color=yes，会污染结果解析
strip_ansi() {
    sed -E $'s/\x1b\\[[0-9;]*m//g'
}

# 从 pytest 日志中提取可读失败原因：优先 FAILED/ERROR 行，其次断言行，最后末几行
collect_failure_reason() {
    local log="$1" reason=""
    if [[ -f "$log" ]]; then
        reason="$(strip_ansi < "$log" | grep -E '^(FAILED|ERROR) ' | head -n 5 | paste -sd '; ' -)"
        if [[ -z "$reason" ]]; then
            reason="$(strip_ansi < "$log" | grep -E '^E  ' | head -n 3 | sed -E 's/^E +//' | paste -sd ' | ' -)"
        fi
        if [[ -z "$reason" ]]; then
            reason="$(strip_ansi < "$log" | grep -E '^[0-9]+ (passed|failed|error)' | tail -n 1)"
        fi
        if [[ -z "$reason" ]]; then
            reason="$(tail -n 3 "$log" | tr '\n' ' ')"
        fi
    fi
    printf '%s' "${reason:-无日志输出}"
}

# 提取 pytest 结果摘要行，用于校验“确实执行了用例”
collect_result_line() {
    local log="$1"
    [[ -f "$log" ]] || { printf 'N/A'; return; }
    local line
    line="$(strip_ansi < "$log" | grep -E '^[0-9]+ (passed|failed|error|skipped|deselected|xfailed|xpassed)|no tests ran' | tail -n 1)"
    printf '%s' "${line:-未识别到 pytest 结果行}"
}

if [[ "$LIST_ONLY" -eq 1 ]]; then
    printf '%-5s %s\n' "ID" "说明"
    for entry in "${CASES[@]}"; do
        IFS='|' read -r CASE_ID CASE_DESC _ _ <<< "$entry"
        printf '%-5s %s\n' "$CASE_ID" "$CASE_DESC"
    done
    exit 0
fi

validate_selection

if ! "$PYTHON" -m pytest --version >/dev/null 2>&1; then
    echo "错误：$PYTHON 无法执行 pytest，请通过 --python 指定已安装依赖的解释器。" >&2
    exit 2
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$LOG_ROOT/$STAMP"
mkdir -p "$LOG_DIR" || exit 2
SUMMARY="$LOG_DIR/summary.txt"
: > "$SUMMARY"

echo "仓库根目录：$ROOT"
echo "Python：$PYTHON"
echo "日志目录：$LOG_DIR"
echo "----------------------------------------"

PASS=0
FAIL=0
SKIP=0
FAILED_CASES=()
FAILED_REASONS=()

for entry in "${CASES[@]}"; do
    IFS='|' read -r CASE_ID CASE_DESC FILES KEXPR <<< "$entry"

    if ! case_selected "$CASE_ID"; then
        continue
    fi

    if [[ "$CASE_ID" == R* && "$WITH_REGRESSION" -eq 0 ]]; then
        echo "[SKIP] $CASE_ID $CASE_DESC（--no-regression）"
        echo "SKIP $CASE_ID - $CASE_DESC 原因：--no-regression" >> "$SUMMARY"
        SKIP=$((SKIP + 1))
        continue
    fi

    # 测试文件缺失直接判定失败，避免 pytest 报用法错误后难以定位
    MISSING_FILES=()
    for test_file in $FILES; do
        [[ -f "$ROOT/$test_file" ]] || MISSING_FILES+=("$test_file")
    done
    if [[ ${#MISSING_FILES[@]} -gt 0 ]]; then
        REASON="测试文件不存在：${MISSING_FILES[*]}"
        echo "[FAIL] $CASE_ID 0s $REASON"
        echo "FAIL $CASE_ID 0s rc=N/A $CASE_DESC" >> "$SUMMARY"
        echo "  REASON: $REASON" >> "$SUMMARY"
        FAIL=$((FAIL + 1))
        FAILED_CASES+=("$CASE_ID")
        FAILED_REASONS+=("$CASE_ID: $REASON")
        continue
    fi

    # FILES 为空格分隔的测试文件列表，需要按空格拆分
    # shellcheck disable=SC2086
    CMD=("$PYTHON" -m pytest $FILES -q)
    if [[ -n "$KEXPR" ]]; then
        CMD+=(-k "$KEXPR")
    fi
    # 放在最后，覆盖 tests/pytest.ini 中的 --color=yes（后者生效），保证日志可解析
    CMD+=(--color=no)

    echo "[RUN ] $CASE_ID $CASE_DESC"
    echo "[CMD ] ${CMD[*]}"
    START_TS=$(date +%s)
    "${CMD[@]}" 2>&1 | tee "$LOG_DIR/$CASE_ID.log"
    RC=${PIPESTATUS[0]}
    COST=$(( $(date +%s) - START_TS ))
    RESULT_LINE="$(collect_result_line "$LOG_DIR/$CASE_ID.log")"

    if [[ "$RC" -eq 0 ]]; then
        # 校验用例是否真的被执行：全部 skipped/deselected 也返回 0，不能算通过
        if [[ "$RESULT_LINE" =~ [0-9]+[[:space:]]+passed ]]; then
            echo "[PASS] $CASE_ID ${COST}s | $RESULT_LINE"
            echo "PASS $CASE_ID ${COST}s $CASE_DESC | $RESULT_LINE" >> "$SUMMARY"
            PASS=$((PASS + 1))
        else
            REASON="用例未真正执行（全部 skipped/deselected）：$RESULT_LINE"
            echo "[FAIL] $CASE_ID ${COST}s, rc=0 | $RESULT_LINE"
            echo "       原因：$REASON"
            echo "FAIL $CASE_ID ${COST}s rc=0 $CASE_DESC | $RESULT_LINE" >> "$SUMMARY"
            echo "  REASON: $REASON" >> "$SUMMARY"
            FAIL=$((FAIL + 1))
            FAILED_CASES+=("$CASE_ID")
            FAILED_REASONS+=("$CASE_ID: $REASON")
        fi
    else
        REASON="$(pytest_rc_reason "$RC")；$(collect_failure_reason "$LOG_DIR/$CASE_ID.log")"
        echo "[FAIL] $CASE_ID ${COST}s, rc=$RC | $RESULT_LINE"
        echo "       原因：$REASON"
        echo "FAIL $CASE_ID ${COST}s rc=$RC $CASE_DESC | $RESULT_LINE" >> "$SUMMARY"
        echo "  REASON: $REASON" >> "$SUMMARY"
        FAIL=$((FAIL + 1))
        FAILED_CASES+=("$CASE_ID")
        FAILED_REASONS+=("$CASE_ID: $REASON")
    fi
    echo "----------------------------------------"
done

echo "汇总：PASS=$PASS FAIL=$FAIL SKIP=$SKIP"
echo "日志：$LOG_DIR"
echo "明细：$SUMMARY"

if [[ "$FAIL" -gt 0 ]]; then
    echo "----------------------------------------"
    echo "失败原因："
    for item in "${FAILED_REASONS[@]}"; do
        echo "  - $item"
    done
fi

cat <<'EOF'

未纳入自动执行（需真实服务/多硬件/镜像构建）：
  B01-B18  业务命令、真实 Harness、镜像构建与发布
  C01-C03  实测对比（AISBench vs AgentX、耗时对比、X86/ARM）
  R02      镜像冒烟回归
EOF

if [[ "$FAIL" -gt 0 ]]; then
    echo "失败用例：${FAILED_CASES[*]}"
    exit 1
fi
if [[ "$PASS" -eq 0 && "$SKIP" -eq 0 ]]; then
    echo "错误：没有执行任何用例，请检查 --case 选择。" >&2
    exit 2
fi
exit 0
