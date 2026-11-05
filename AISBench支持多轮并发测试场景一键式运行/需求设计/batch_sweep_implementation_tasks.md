# AISBench 多轮并发批量测试 代码实现任务清单

- 依据：[batch_sweep_design.md](batch_sweep_design.md) v2.1（2026-10-27 定稿）
- 范围：设计文档第 4 章设计方案 + 第 7 章实施计划的代码落地，不含设计变更
- 任务编号：`T{阶段}.{序号}`；每条任务给出改动文件、实现要点、前置依赖、验收用例

---

## 0. 改动文件总览

| 文件 | 性质 | 关键改动 |
| --- | --- | --- |
| `ais_bench/benchmark/cli/argument_parser.py` | 修改 | `--batch-size`/`--num-prompts` 改 `nargs='+'`；新增 9 个单值参数 |
| `ais_bench/benchmark/cli/config_manager.py` | 修改+新增 | `validate_pairing` / `validate_config_fields` / `expand_sweep_combinations` / `_build_manifest`；`_apply_cli_api_model_overrides` 兼容列表 `batch_size` |
| `ais_bench/benchmark/cli/utils.py` | 修改 | `fill_test_range_use_num_prompts` 在 `num_prompts` 为列表时跳过 |
| `ais_bench/benchmark/runners/local.py` | 修改（约 10 行） | 串行任务间冷却 `sweep_cooldown_s` |
| `ais_bench/benchmark/cli/workers.py` | 修改（1 行） | `Infer.update_cfg` 的 `runner_cfg` 赋值块透传 `sweep_cooldown_s`（已确认接受的唯一例外） |
| `ais_bench/benchmark/summarizers/perf_batch.py` | 新增 | `aggregate_batch_perf` + `render_batch_perf_report` |
| `ais_bench/benchmark/summarizers/templates/batch_perf_report.html.j2` | 新增 | HTML 报告模板（Jinja2） |
| `ais_bench/benchmark/summarizers/default_perf.py` | 修改（约 5 行） | `summarize()` 收尾调用 `aggregate_batch_perf` |
| `requirements/runtime.txt` | 修改 | 新增 `jinja2` |
| `tests/UT/cli/test_config_manager.py`、`test_utils.py`、`test_argument_parser.py` | 修改/新增 | 展开、配对、校验单测 |
| `tests/UT/summarizers/test_perf_batch.py` | 新增 | 聚合、CSV、HTML 渲染与降级单测 |

**明确不改**（防止越界）：`partitioners/base.py`、`tasks/openicl_api_infer.py`、`datasets/synthetic.py`、`cli/task_manager.py`。

---

## 阶段 1：并发档列表化 + 组合展开 + 任务间冷却

目标：`--batch-size`/`--num-prompts` 支持列表，单值行为逐字节等价；多档时展开为独立组合并串行执行、相邻任务间 5s 冷却。

### T1.1 参数解析列表化
- 文件：`ais_bench/benchmark/cli/argument_parser.py`（`--batch-size` 在 L427-428，`--num-prompts` 在 L116-121）
- 要点：
  - `--batch-size` 改为 `nargs='+'`，`type` 保持逐元素整数校验（范围 `1 ≤ v ≤ 100000`，越界报错指明第几个值非法）
  - `--num-prompts` 改为 `nargs='+'`，`type=validate_num_prompts`（argparse 对 `nargs='+'` 逐元素调用，天然满足 V02 逐元素校验）
  - 解析结果恒为 list，**不在 parser 内归一**（归一在 config_manager，见 T1.2）
- 依赖：无
- 验收：E02（列表元素越界）、E08（`--batch-size 16` 长度 1）

### T1.2 长度归一 + 配对校验
- 文件：`ais_bench/benchmark/cli/config_manager.py`（模块级新增函数）
- 要点：
  - `_normalize_sweep_arg(value) -> Union[int, List[int]]`：`list` 且长度 1 → 解包为 `int`；空列表 → 报错
  - `validate_pairing(left, right) -> Tuple[List[Tuple[int, int]], List[str]]`：
    - 双列表等长 → 下标一一配对
    - 一侧列表一侧标量 → 抛 `AISBenchConfigError`（不支持广播，必须一一对应）
    - 双列表不等长 → 抛 `AISBenchConfigError`（文案含两侧取值个数与修复建议，不静默截断）
    - 整体未指定 `--num-prompts` → 每个并发档都不限制请求条数（`(batch_size, None)`）
    - 配对后检查并发窗口是否跑得满：`batch_size > 生效请求数` → WARNING（含 batch_size、生效请求数、建议 `--num-prompts`/`--request-count` 不小于 `--batch-size`）；不阻断
      - 生效请求数：指定 `--num-prompts` 时为 `min(num_prompts, request_count)`；未指定时默认对全量数据集评测，取 `request_count`；两者均未知时跳过
    - `batch_size` 是客户端最大并发请求数（并发窗口），请求完成即补位、无波次，因此**不做整除性/波数检查**
    - 配置已显式设 `reader_cfg.test_range`（此时 `--num-prompts` 被忽略）→ 跳过该检查
  - 仅对 `--batch-size`↔`--num-prompts` 调用一次，纯函数无状态
- 依赖：T1.1
- 验收：E01、E16、I06

### T1.3 既有覆盖逻辑适配列表
- 文件：`ais_bench/benchmark/cli/config_manager.py`（`_apply_cli_api_model_overrides` L784-832）、`ais_bench/benchmark/cli/utils.py`（`fill_test_range_use_num_prompts` L66-75）
- 要点：
  - `_apply_cli_api_model_overrides`：`batch_size` 为多元素列表时**跳过**（由展开器按组合取生效值写入）；长度为 1 时先归一为 int 再走既有"仅覆盖已存在键"逻辑；其余字段语义不变
  - `fill_test_range_use_num_prompts`：`num_prompts` 为 list 时直接 return（`test_range` 由展开器逐副本写入，避免把列表拼进字符串）
  - 保持 `test_range` 已存在时"告警并忽略 `--num-prompts`"的既有语义
- 依赖：T1.2
- 验收：N01、I01、E08

### T1.4 组合展开（多组合分支）
- 文件：`ais_bench/benchmark/cli/config_manager.py`（新增 `expand_sweep_combinations`，插入点为 `_fill_dataset_configs` 之前、`_apply_cli_api_model_overrides` 之后）
- 要点：
  - 遍历配对结果逐组合生成 `CombinationSpec`（`index/batch_size/num_prompts/request_count/request_size/prefix_len/model_abbr/dataset_abbr`）
  - 深拷贝模型配置：写入 `batch_size`（int 生效值）；`abbr = (--model-abbr 或配置值) 幂等追加 -bs{N}`（已存在同后缀不重复追加）；`stream`/`use_timestamp` 直接写入（**不要求配置已存在该键**）；`path`/`max_out_len`/`generation_kwargs` 等既有单值参数照常广播
  - 深拷贝数据集配置：仅把 `reader_cfg.test_range` 置为 `[:num_prompts]`（`test_range` 已存在则沿用配置、告警并令 manifest `num_prompts` 为 null）；其余字段逐组合一致；`DATASETS_NEED_MODELS` 类型写顶层 `model_path`/`trust_remote_code`
  - 构建 `model_dataset_combinations`（M 份模型副本 ↔ M 份数据集副本按下标配对），**并把副本回填到顶层 `models`/`datasets`**（`Partitioner.parse_model_dataset_args` 会校验成员存在于顶层列表）
  - 单值路径（含长度 1 列表解包）走等价分支：只应用新增字段覆盖，不产生副本、不生成 manifest、不写冷却字段
  - 并行告警：组合数 > 1 且 `args.max_num_workers > 1` 且 `mode == "perf"` → WARNING（可能同压一个服务、数据失真；精度模式不告警）；不修改配置、不注入 runner 参数
- 依赖：T1.2、T1.3
- 验收：N02、N04、E06、I02

### T1.5 展开结果接入配置加载链路
- 文件：`ais_bench/benchmark/cli/config_manager.py`（`load_config` L112-120、`_get_config_from_arg` L665-690）
- 要点：`expand_sweep_combinations` 的返回结果覆写 `self.cfg["models"]`/`["datasets"]`/`["model_dataset_combinations"]`；配置文件中已有 `model_dataset_combinations` 时给出提示并以其为准或按设计取舍（需与 P07 配置模式行为一致）；单值路径不新增 `model_dataset_combinations`
- 依赖：T1.4
- 验收：N02、P07

### T1.6 LocalRunner 任务间冷却
- 文件：`ais_bench/benchmark/runners/local.py`（`__init__` L54-66、`_run_normal.submit` L193-214）、`ais_bench/benchmark/cli/workers.py`（`Infer.update_cfg` L101-104）
- 要点：
  - `local.py` `__init__` 新增 `sweep_cooldown_s: int = 0` 形参并保存
  - `local.py` `_run_normal.submit` 在 `index > 0 and self.max_num_workers == 1 and self.sweep_cooldown_s > 0` 时 `time.sleep(self.sweep_cooldown_s)`，位置放在 GPU 资源申请与 `_launch` 之前，保证相邻任务开始时间间隔 ≥ 5s
  - 并行模式（`max_num_workers > 1`）不生效
  - 字段由展开器以 `sweep_cooldown_s=5` 写入配置顶层（**非 CLI、不进 manifest**，仅多组合时写；单值路径不写）
  - 语义：每两次 perf run（即相邻任务）之间休眠，而非仅在并发档切换时休眠
  - 透传（已确认方案）：在 `cli/workers.py` 的 `Infer.update_cfg` 既有 `runner_cfg` 赋值块后，仅当 `cfg` 中存在 `sweep_cooldown_s` 时写入 `runner_cfg['sweep_cooldown_s']`，
    使 `RUNNERS.build(cfg.infer.runner)` 能把字段传入 `LocalRunner.__init__`；这是本方案对 `workers.py` 的唯一改动（1 行透传，无逻辑变更）
- 依赖：T1.4
- 验收：P08、I03

### T1.7 阶段 1 单测
- 文件：`tests/UT/cli/test_config_manager.py`、`tests/UT/cli/test_utils.py`、`tests/UT/cli/test_argument_parser.py`
- 覆盖：一一对应配对/一侧列表一侧标量报错/双列表不等长报错/长度 1 归一/并发窗口跑不满告警、`test_range` 已存在分支、副本回填顶层列表、abbr 幂等（I06/I07）
- 依赖：T1.1-T1.6

---

## 阶段 2：单值数据集参数 + 校验 V01~V10 + manifest

### T2.1 新增单值 CLI 参数
- 文件：`ais_bench/benchmark/cli/argument_parser.py`
- 要点（全部单值，1:1 映射配置字段）：
  - `--request-count`（int，`1 ≤ v ≤ 2^20`）
  - `--tokenid-config-request-size`（int，`1 ≤ v ≤ 2^20`）
  - `--tokenid-config-prefix-len`（int，`v ≥ 0`；**不接受小数/比例**）
  - `--string-config-input` / `--string-config-output`（`type=json.loads`，JSON 子对象）
  - `--model-abbr` / `--dataset-abbr`（str，单值）
  - `--stream` / `--no-stream`、`--use-timestamp` / `--no-use-timestamp`（`BooleanOptionalAction`，`default=None`）
  - `--generation-kwargs` 仍为字典整体替换，新增"禁止包含 `stream` 键"校验（提示改用 `--stream`）
- 依赖：无（可与阶段 1 并行）
- 验收：N09、N10、N11、E02、E15

### T2.2 启动前校验 V01~V10
- 文件：`ais_bench/benchmark/cli/config_manager.py`（新增 `validate_config_fields`，阶段 1 的 V01 逻辑复用 `validate_pairing` 结果）
- 要点：业务错误**一次性汇总后抛错**，WARNING 项汇总输出后继续；单值命令同样执行（仅不产生副本/manifest）

| 编号 | 实现要点 | 处理 |
| --- | --- | --- |
| V01 | 一一对应配对（双列表等长配对；一侧列表一侧标量或个数不一致报错）+ 比较并发窗口与生效请求数（指定 `--num-prompts` 取 `min(N, request_count)`，未指定时默认全量取 `request_count`） | 个数不一致报错；并发窗口跑不满 WARNING 不阻断 |
| V02 | `batch_size ≥ 1`、`num_prompts ≥ 1` 逐元素；`1 ≤ request_count ≤ 2^20`、`1 ≤ request_size ≤ 2^20`、`prefix_len ≥ 0` 单值；`num_prompts > request_count` | 越界报错并指明第几个值；样本池不足 WARNING |
| V03 | 模型 abbr、数据集 abbr 分别全局唯一（仅多组合展开时校验；单档沿用同名数据集合并行为） | 冲突报错，列出冲突名与来源 |
| V04 | 数据集属 `DATASETS_NEED_MODELS` 时，`path` 非空且目录存在 | 报错指明 `--path`；前置替代 `UTILS-CFG-001` 与 `ModelPath does not exist` |
| V05 | `PrefixLen ≤ RequestSize` | 报错并给出合法区间 |
| V06 | `stream=False` + `--mode perf` | WARNING 并标注 `ttft_valid=false` |
| V07 | 多组合展开时只能一个随机合成数据集，配置内也只有一个 synthetic 条目（展开器副本不计；单档/配置文件路径不拦截） | 报错提示用外层循环跑多规格 |
| V08 | `--tokenid-config-prefix-len` 必须为整数 | 报错提示改为绝对 token 数 |
| V09 | 参数与 `config.Type` 匹配（tokenid 组/string 组不交叉）；string 子对象复用 `SyntheticDataset.check_synthetic_string_config` 校验 `Input`/`Output` 的 `Method`/`Params` 白名单；`--use-timestamp` 显式开启且数据集为随机合成 | 报错并指出参数名、非法字段与期望结构（前置替代运行期 `NO_TIMESTAMPS_ERROR`） |
| V10 | `--generation-kwargs` 不得包含 `stream` 键（会覆盖请求体 stream 标志，客户端仍按模型级 `stream` 解析） | 报错提示改用 `--stream` / `--no-stream` |

- 附加：`--use-timestamp` 且 `--batch-size` 列表长度 > 1 时告警（与并发档语义冲突）；`--use-timestamp` 开启后 `request_rate` 失效
- 依赖：T2.1、T1.2
- 验收：E01、E02、E09、E10、E12、E14、E15

### T2.3 字段覆盖落地
- 文件：`ais_bench/benchmark/cli/config_manager.py`
- 要点：
  - `RequestCount`/`RequestSize`/`PrefixLen` 写入唯一数据集 `config.TokenIdConfig`；`StringConfig` 的 `Input`/`Output` 写入 `{"Method":..., "Params":{...}}`（键名大小写敏感）
  - `--model-abbr`/`--dataset-abbr` 覆盖；模型 abbr 幂等追加 `-bs{N}`；数据集 abbr 不追加后缀
  - `--stream`/`--use-timestamp` 广播到全部模型副本并写入 `ttft_valid`
  - `model_path`/`trust_remote_code` 派生基于**最终** `path`（因此展开必须在 `_apply_cli_api_model_overrides` 之后、`_fill_dataset_configs` 之前）
  - 新增字段覆盖**不要求配置已存在该键**（区别于既有"仅覆盖已存在键"）
- 依赖：T2.1、T1.4
- 验收：N09、N10、N11、I08

### T2.4 manifest 生成
- 文件：`ais_bench/benchmark/cli/config_manager.py`（新增 `_build_manifest`，由 `expand_sweep_combinations` 调用，落盘由调用方执行）
- 要点：
  - 路径 `<work_dir>/combos_manifest.json`；临时文件 + `os.replace` **原子写**；一次写入、后续只读
  - 结构：`schema_version=1`、`ais_bench_version`、`created_at`、`cli_args`（用户原始列表参数 + 单值参数）、`combos[]`
  - 每条 combo：`index/model_abbr/dataset_abbr/batch_size/num_prompts/request_count/model_config{abbr,stream,ttft_valid,use_timestamp,max_out_len}/dataset_config{Type,RequestSize,PrefixLen}`
  - `test_range` 已存在时 `num_prompts` 为 `null`；`batch_size` 为并发窗口，不记录波数
  - **禁止写入** `api_key`、endpoint/`url`、权重 `path`；单组合不生成 manifest
- 依赖：T2.3
- 验收：N07、I04、I08

### T2.5 阶段 2 单测
- 文件：`tests/UT/cli/test_config_manager.py`、`tests/UT/cli/test_argument_parser.py`，必要时补 `tests/UT/datasets/test_synthetic.py`（复用校验函数）
- 覆盖：V01~V10 正反用例、警告不阻断、错误一次性汇总、abbr 幂等/唯一、manifest 字段与脱敏
- 依赖：T2.1-T2.4

---

## 阶段 3：批量汇总 CSV + HTML 性能报告

### T3.1 聚合 CSV
- 文件：`ais_bench/benchmark/summarizers/perf_batch.py`（新增）
- 要点：
  - `aggregate_batch_perf(work_dir: Path, manifest: dict) -> BatchPerfArtifacts(csv_path, html_path)`；`manifest` 缺失或 `len(combos) == 1` 时直接跳过（单组合零开销）
  - 逐个 combo 读 `<work_dir>/performances/<model_abbr>/<dataset_abbr>.json`，结果缺失 → 该行 `status=missing`，不抛异常、不阻塞其余行
  - 列与来源严格对齐设计 4.5.2：`model_abbr/dataset_abbr/batch_size/num_prompts`（manifest）、`stream/ttft_valid/output_len`（`manifest.model_config`）、`prefix_len/request_size`（`manifest.dataset_config`）、`throughput_tok_s/ttft_avg/ttft_p90/ttft_p99/tpot_avg/itl_p99/success_rate/completed_requests/duration_s`（performances json）、`status`
  - `stream=false` 或 `ttft_valid=false` → TTFT/TPOT 列**置空**（不填 0）
  - 行序按 `batch_size` 升序；输出 `<work_dir>/batch_perf_summary.csv`
  - CSV 公式注入：仅文本列（abbr 等）以 `=`/`+`/`-`/`@` 开头时前置 `'`
  - `performances/*.json` 只解析一次，rows 同时供 CSV 与 HTML 使用
- 依赖：T2.4（manifest 结构）
- 验收：N08、I05、E03、E05

### T3.2 HTML 报告渲染
- 文件：`ais_bench/benchmark/summarizers/perf_batch.py`（`render_batch_perf_report`）、`ais_bench/benchmark/summarizers/templates/batch_perf_report.html.j2`（新增）
- 要点：
  - 签名 `render_batch_perf_report(rows, manifest, warnings, out_dir) -> Optional[Path]`；输出 `<work_dir>/batch_perf_report.html`，与 CSV 同目录
  - 首两行固定 `<!DOCTYPE html>` + `<!-- ais-bench-perf-render:v1 -->`；临时文件 + `os.replace` 原子替换、重复执行覆盖
  - Jinja2 `autoescape=True`（防自渲染 XSS）；`jinja2`/`plotly` **惰性导入**
  - plotly 图表用 `to_html(full_html=False, include_plotlyjs=False)` 片段嵌入，仅首图引 CDN（常量对齐 EvalScope `PLOTLY_CDN_URL`），单文件不内联 plotly.js
  - 分组键 `(stream, ttft_valid, use_timestamp, request_size, prefix_len)`，每组独立成图；组内按 `batch_size` 升序连线；颜色按 `model_abbr`/`dataset_abbr` 固定映射
  - 非流式组不渲染 TTFT/TPOT 图，单元格显示 `—`；`status=missing` 灰显、不进任何曲线；全部缺失仍生成报告并显示"无可用结果"空态
  - 章节：报告头 / 概览（汇总表与 CSV 一致 + 最佳配置双口径卡片 + 饱和判定）/ 容量曲线（吞吐、TTFT、TPOT/ITL、成功率 vs 并发）/ 逐组合折叠详情（manifest 参数表、指标卡、P50/P90/P95/P99、百分位曲线、请求明细）/ 口径与缺失（含运行期 WARNING 记录）
  - 逐组合百分位曲线与请求明细取自 `*_details.jsonl`，`time_points` 为 `{"__db_ref__": id}`，需经 `db_data/<db_name>.sqlite` 的 `numpy_store` 表还原（与 PerfViz 同规则）
  - 脱敏：不写 api_key/endpoint/权重路径
  - 异常（依赖缺失、模板/写盘失败）→ `logger.warning("Batch perf report failed, CSV unaffected")` 并返回 None，不影响 CSV 与退出码
- 依赖：T3.1
- 验收：N08、I09、E11、E17、E18、P09

### T3.3 挂载到 PerfViz 收尾
- 文件：`ais_bench/benchmark/summarizers/default_perf.py`（`summarize()` L421-487 末尾）
- 要点：在 `_output_to_screen(perf_tables)` 之后调用 `aggregate_batch_perf(work_dir, manifest)`；`manifest` 从 `<work_dir>/combos_manifest.json` 读取，不存在直接返回；不改 `DefaultPerfSummarizer` 既有指标计算逻辑
- 依赖：T3.1、T3.2
- 验收：N02、E05、E18（`--reuse latest` 走 perf_viz 也能重新聚合）

### T3.4 依赖声明
- 文件：`requirements/runtime.txt`（`plotly` 已存在，约 L23）
- 要点：新增 `jinja2`；保持惰性导入，缺依赖时仅报告降级
- 依赖：无
- 验收：E17

### T3.5 阶段 3 单测
- 文件：`tests/UT/summarizers/test_perf_batch.py`（新增）
- 覆盖：CSV 列/行序/missing/公式转义、HTML 同源数值与曲线点数、非流式不画 TTFT/TPOT、missing 不进曲线、全缺失空态、依赖缺失降级（桩模块抛异常）
- 依赖：T3.1-T3.3

---

## 阶段 4：回归与文档

### T4.1 全量回归
- 要点：第 5 章 N01~N11、E01~E18、I01~I09 全量执行；P05（Python 3.10/3.11/3.12）；P07（`ais_bench <cfg.py> --mode all` 行为不变）；另有既有单测套件回归（`tests/run_tests.py`）
- 依赖：阶段 1~3 全部完成

### T4.2 使用文档
- 要点：readthedocs 增加批量扫描章节（参数列表化、一一对应配对规则、并发窗口语义、manifest/CSV/HTML 产物、冷却与无人值守说明）
- 依赖：T4.1

### T4.3 真实服务实测
- 要点：P03（NPU vLLM 3 组合全链路，指标量级对齐基线）、P04（EvalScope 同参数对标，±15%）；产出实测报告
- 依赖：T4.1

---

## 依赖顺序（关键路径）

```
T1.1 → T1.2 → T1.3 → T1.4 → T1.5
                        ├→ T1.6 → T1.7
T2.1 ─→ T2.2 ─┐
        T2.3 ─┴→ T2.4 → T2.5 → T3.1 → T3.2 → T3.3 → T3.5 → T4.1 → T4.2/T4.3
T3.4 ─────────────────────────────┘
```

阶段 1 与阶段 2 的参数定义（T1.1 / T2.1）可并行开工，但校验（T2.2）依赖 T1.2 的配对结果，展开（T1.4）需兼容 T2.3 的新增字段覆盖。

---

## 验收测试编号 → 任务映射

| 用例 | 任务 | 用例 | 任务 |
| --- | --- | --- | --- |
| N01/N02/N03/N04 | T1.2-T1.5、T3.3 | N05/N06 | 无代码（无人值守/监控复用），T4.1 验证 |
| N07 | T2.4 | N08/N09/N10/N11 | T3.1、T3.2、T2.1、T2.3 |
| E01 | T1.2 | E02 | T1.1、T2.1、T2.2 |
| E03/E04 | 无代码（LocalRunner 既有失败隔离），T4.1 验证 | E05 | T3.1、T3.3 |
| E06/E07/E08 | T1.4、T1.2 | E09/E10 | T2.2 |
| E11 | T2.2（V06）、T3.2 | E12/E14/E15 | T2.2 |
| E16 | T1.2 | E17/E18 | T3.2 |
| I01/I02/I03 | T1.4、T1.6、T1.7 | I04 | T2.4 |
| I05/I09 | T3.1、T3.2 | I06/I07 | T1.2、T1.4、T1.7 |
| I08 | T2.3、T2.4 | P01 | T1.4（深拷贝展开 <1s） |
| P02 | T3.1（100 份 JSON 聚合 <5s） | P03/P04 | T4.3 |
| P05 | T4.1 | P06 | 无代码（复用），T4.1 验证 |
| P07 | T1.5 | P08 | T1.6 |
| P09 | T3.2 | — | — |

---

## 实现约束速查

1. `batch_size` 写入模型配置前必须归一为 int（进程数/信号量按 int 使用），列表只在配对阶段存在。
2. 展开顺序固定：`_apply_cli_api_model_overrides` → `expand_sweep_combinations` → `_fill_dataset_configs`，保证 `model_path` 派生基于最终 `path`。
3. 组合副本必须同时出现在顶层 `models`/`datasets` 与 `model_dataset_combinations`，否则 `Partitioner` 抛 `AISBenchConfigError`。
4. `abbr` 逐组合唯一（`-bs{N}` 幂等追加）是避免 perf 模式 `_merge_datasets`（合并键 = model abbr + 数据集 type + inferencer）把组合并成一个任务的核心手段。
5. `sweep_cooldown_s` 仅多组合写入、非 CLI、不进 manifest；语义为相邻任务（每次 perf run）之间冷却；并行执行不生效；仅在配置中存在该键时经 `workers.py` 的 `Infer.update_cfg` 透传进 runner 子树。
6. manifest 原子写、只读不改、脱敏（无 api_key/url/path）；单组合不生成。
7. CSV 与 HTML 严格同源（同一份 rows）；HTML 失败只 WARNING，不改 CSV 与退出码。
8. CSV 公式注入转义只加在 CSV 文本列，HTML 依赖 `autoescape` 不加前缀。
9. 新增 CLI 字段覆盖不要求配置已存在该键（与既有 `_apply_cli_api_model_overrides` 语义不同，勿复用其"仅覆盖已存在键"分支）。
