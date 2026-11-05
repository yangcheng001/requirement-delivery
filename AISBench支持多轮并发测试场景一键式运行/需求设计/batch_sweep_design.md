# AISBench支持多组合条件下批量用例的性能测试 软件设计文档

| 项    | 内容                                                                                         |
| ---- | ------------------------------------------------------------------------------------------ |
| 文档版本 | v2.1（按评审意见全文修订）                                                                            |
| 需求名称 | AISBench支持多组合条件下批量用例的性能测试                                                              |
| 涉及模块 | ais\_bench CLI（argument\_parser / config\_manager / workers）、partitioner、runner、summarizer |
| 适用范围 | vLLM 推理服务性能测试链路（vllm\_api 系列模型 + SyntheticDataset 系列数据集）                                   |

| 版本   | 日期         | 说明                                |
| ---- | ---------- | --------------------------------- |
| v1.0 | 2026-10-22 | 初稿                                |
| v2.0 | 2026-10-24 | 按评审模板重构：补充角色场景、DFX、扩展性、分层测试设计；图表化 |
| v2.1 | 2026-10-27 | 按评审意见全文修订：统一生效请求数口径、补 `--use-timestamp`/`StringConfig` 参数与校验、明确任务间冷却落点、新增 HTML 报告章节、对齐测试用例 |

***

## 1. 需求背景

### 1.1 用户与场景

| 用户        | 场景                                                                                                             |
| --------- | -------------------------------------------------------------------------------------------------------------- |
| 性能测试工程师   | 对 vLLM 推理服务（NPU/GPU 部署）做服务端性能压测，典型测试矩阵为"**并发梯度 × 输入规格**"：并发 1/8/16/32/64 × 输入 8k/16k/30k，一次测试计划涉及 15\~25 个参数组合 |
| CI/流水线维护者 | 夜间批量跑全量测试矩阵，次日早上拿汇总报告                                                                                          |

**痛点**：

1. **操作链路长**：当前每换一组参数需"改模型配置 py → 改数据集配置 py → 启动 → 事后汇总"4 步，25 个组合即 100 次人工操作；
2. **无人值守缺失**：多组合无法一次配置全部执行，夜间跑批必须人工接力。
3. **结果分散易用性差**：各组合结果散落在独立目录的 performances JSON 中，对比需人工拼接表格，对用户使用不友好；

### 1.2 业务与技术价值

| 价值  | 说明                                                              |
| --- | --------------------------------------------------------------- |
| 效率  | N 组合从 N×4 步人工操作 → 1 条命令；按 25 组合计，消除 \~100 次手工操作与 N 次任务启停等待      |
| 质量  | combos\_manifest 参数快照使"参数-结果"一一对应可追溯；默认串行执行，显式提高并行度时主动告警，避免静默失真 |
| 竞争力 | 补齐 AISBench 在复杂测试场景的易用性短板           |
| 可审计 | 每次批量测试自带完整参数档案，测试报告可复现                                          |

### 1.3 需求范围&约束

- 只做vLLM API 模型 + SyntheticDataset 数据集的性能压测场景；
- 多轮并发测试场景一键式执行，指的是并发数（`--batch-size`）× 每轮请求数（`--num-prompts`）可以组合展开与批量执行：两者必须**一一对应**（按位置配对，两侧取值个数必须一致，不支持单值广播）；`--batch-size` 是客户端最大并发请求数（并发窗口），请求完成后立即补位，**不存在固定波次**；仅当并发窗口大于生效请求数（生效请求数 = min(num\_prompts, RequestCount)，见 3.3）时输出 WARNING 提示窗口跑不满，不阻断执行（保证既有脚本可直接沿用）；
- 随机合成数据集侧参数（`--request-count`/`--tokenid-config-request-size`/`--tokenid-config-prefix-len`/`--string-config-input`/`--string-config-output`）**均为单值**，作用于唯一一份数据集配置；内部按组合复制仅为承载各自的 `reader_cfg.test_range`（对应 `--num-prompts`），其余字段完全一致；
- 配置字段与 CLI 参数 1:1 映射（模型 `abbr`/`stream`/`use_timestamp`/`path`；数据集 `abbr`/`RequestCount`/`RequestSize`/`PrefixLen`/`StringConfig`），不额外新增参数；
- 支持批量状态展示、独立结果管理、统一 perf 汇总；

<br />

***

## 2. 当前现状

### 2.1 现有架构与执行链路

AISBench 现有 perf 执行链路：

```mermaid
flowchart LR
    A["用户 CLI<br/>ais_bench --models ... --mode perf"] --> B["argument_parser<br/>参数解析与校验"]
    B --> C["config_manager<br/>加载模型/数据集配置<br/>+ CLI 单值覆盖(已有)"]
    C --> D["Partitioner<br/>任务划分<br/>(含 combinations 配对机制)"]
    D --> E["LocalRunner<br/>线程池执行<br/>(--max-num-workers 缺省 1，即串行)"]
    E --> F["InferTask / PerfViz<br/>推理→指标落盘"]
    E --> G["TasksMonitor<br/>终端/非终端状态表"]
    F --> H["performances/&lt;model&gt;/&lt;dataset&gt;.json"]
```

关键代码资产位置：

| 组件         | 位置                                                       | 现状                                                                             |
| ---------- | -------------------------------------------------------- | ------------------------------------------------------------------------------ |
| 模型侧 CLI 覆盖 | `cli/config_manager.py` `_apply_cli_api_model_overrides` | 已实现，覆盖 batch\_size/max\_out\_len/url/generation\_kwargs 等 12 项，仅覆盖配置中已存在的键     |
| 组合配对机制     | `partitioners/base.py` `model_dataset_combinations`      | 已实现按下标配对；`multi_task_synthetic_zh_cn.py` 配置为手工组合先例                             |
| 执行器        | `runners/local.py`                                       | `--max-num-workers` CLI 参数已存在，缺省 1（类默认 16，CLI 注入后实际为 1），即默认串行；单任务失败记 error 不中断 |
| 状态展示       | `runners/base.py` TasksMonitor                           | 终端 curses 表格 / 非终端状态文件双模式                                                      |
| perf 汇总    | `summarizers/default_perf.py` PerfViz                    | 单任务 performances JSON 落盘，**无跨任务汇总**                                            |

### 2.2 现有操作链路（以随机合成数据集压测为例）

```
对于每个参数组合（约 4 步 × N 组合）:
  1. 编辑 configs/models/vllm_api_*.py     # 改 batch_size / max_out_len / generation_kwargs
  2. 编辑 configs/datasets/synthetic/*.py  # 改 RequestCount / RequestSize / PrefixLen
  3. ais_bench --models ... --datasets ... --mode perf
  4. 等待完成, 记录结果目录
事后: 人工读取 N 个 performances JSON 拼对比表
```

参数在配置文件、组合在外部由人驱动——正是本需求要消除的链路。

### 2.3 业界差距分析

| 能力           | EvalScope                                                                                                             | AISBench 现状                                                        | 结论                                                                                                |
| ------------ | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| 多组合一键执行      | `--parallel`/`--number` 均先归一为列表（`_as_list_if_scalar`），再由 `zip` 按下标配对；**长度不等时静默截断**（以短的一侧为准），既无等长校验，也无标量广播                                  | `--batch-size` / `--num-prompts` 均为单值                              | **扩展实现**：两者列表化并严格一一对应；两侧取值个数不一致（含一侧列表一侧标量）时启动前报错（不静默截断、不支持标量广播）                                               |
| 可列表扫描的维度     | 仅 `--number` / `--parallel` / `--rate` 三个参数为 `nargs='+'`                                                              | 无                                                                  | **扩展实现**（`--batch-size`↔`--num-prompts` 配对）                                                       |
| 数据集参数 CLI 覆盖 | `--prefix-length`（仅 random 数据集）/ `--min/max-prompt-length` / `--warmup-num` 均有 CLI，但**均为单值**（`--warmup-num` 为 float），不能列表                 | synthetic 的 `RequestCount`/`RequestSize`/`PrefixLen` 无 CLI，只能改配置文件 | **扩展实现**：新增**单值** `--request-count`/`--tokenid-config-request-size`/`--tokenid-config-prefix-len` |
| 输入规格多档扫描     | **不支持**。`--prefix-length`/`--min/max-prompt-length` 为单值，多规格需外壳脚本循环 | 不支持                                                                | **不做**（与对标一致）：perf 模式会把同一模型下同 model abbr + `type` + inferencer 的数据集合并，单命令内多输入规格无法区分结果；多规格仍由外层脚本循环                                 |
| 组合间串行保证      | 单命令内逐组合串行，相邻两次 perf run 之间 `--sleep-interval`（默认 5s）                                                                                 | `--max-num-workers` 缺省 1，即默认串行；可显式调高                               | **复用**（显式并行时在 perf 模式下告警）                                                                         |
| 统一汇总         | 跨 run 生成单文件 `perf_report.html`（概览汇总表 + 容量曲线 + 逐 run 折叠详情）                                                          | 无跨任务汇总文件                                                           | **新增能力**：CSV（机器可读，CI 直接解析）+ HTML 报告（人读视图，结构与交互见 4.5.2/4.5.3）                     |
| warmup       | `--warmup-num`，<1 时表示占 `--number` 的比例                                                                                 | `--num-warmups` 仅整数条数，不支持比例                                        | **复用**（比例模式未对齐）                                                                                   |
| 失败隔离         | sweep 循环无 try/except，单档异常中断后续档                                                                                        | LocalRunner 失败记 error 不中断                                          | **复用**（优于对标）                                                                                      |
| 状态展示         | 无（纯日志）                                                                                                                | TasksMonitor 表格更强                                                  | **复用**                                                                                            |


***

## 3. 期望实现的功能内容

### 3.1 功能清单

| 编号 | 功能                                                                                                                                                                 | 需求来源           |
| -- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F1 | 并发数参数列表化：`--batch-size 1 8 16` 一次配置多轮并发                                                                                                                            | 需求 1(1)(2)     |
| F2 | 每轮请求数列表化：`--num-prompts 1 8 16` 与 `--batch-size` 一一对应（取值个数必须一致，不支持单值广播），直接决定每个组合的实际请求数；`batch_size` 为客户端并发窗口而非单批发送量，因此不做整除性/波次检查，仅当并发窗口大于生效请求数时告警（不阻断执行，兼容既有脚本）                                | 需求 1(1)(2)     |
| F3 | 基于已有配置（`--models/--datasets` 引用现有配置文件）增量生成组合任务，无需复制配置                                                                                                              | 需求 1(3)        |
| F4 | 一键启动全部组合，默认串行执行（显式并行时告警），单组合异常不中断                                                                                                                                  | 需求 2(1)(2)(3)  |
| F5 | 批量状态实时可见（终端表格/后台状态文件），每组独立结果 + 参数快照                                                                                                                                | 需求 3(1)(2)     |
| F6 | 统一 perf 汇总（batch\_perf\_summary.csv），支持并发-吞吐等对比分析                                                                                                                  | 需求 3(3)        |
| F7 | 无人值守：单命令 + nohup/tmux 全程无人工干预，结束后统一获取结果与状态                                                                                                                         | 需求 4           |
| F8 | 配置字段 1:1 CLI 化：模型 `abbr`/`stream`/`use_timestamp`/`path` 与数据集 `abbr`/`RequestCount`/`RequestSize`/`PrefixLen`/`StringConfig` 均有同名 CLI 参数；模型侧可列表（`batch_size`/`num_prompts`），数据集侧**全部单值**；逐字段定义覆盖、校验与快照规则 | 需求 1(3) / 3(1) |

### 3.2 目标使用形态

一条命令对应 一组 sweep（如 8192 输入 × 7 并发档）：

```bash
ais_bench --models vllm_api_stream_chat --datasets synthetic_tokenid --mode perf \
    --tokenid-config-request-size 8192 --tokenid-config-prefix-len 6554 \
    --batch-size 1 8 16 32 40 50 64 \
    --num-prompts 1 8 16 32 40 50 64 \
    --request-count 64 \
    --stream --model-abbr qwen3.8 \
    --max-out-len 1024 --num-warmups 16 \
    --generation-kwargs '{"ignore_eos":true}'
# 7 个并发档 = 7 个组合；--batch-size 与 --num-prompts 一一对应（取值个数一致），每档并发窗口 = 该档 batch_size
# 并发窗口是上限而非固定批次：请求完成后立即补位，无波次概念
# 仅当 --batch-size 大于生效请求数时 V01 告警（窗口跑不满），仍继续执行
# --request-count 为数据集侧单值（各组合共用），只决定样本池大小
```

多输入规格全矩阵：输入规格是数据集字段且只能单值，因此沿用外层循环逐规格调用，单次调用的组合维度仍是一次配置完成：

```bash
for spec in "8192 6554" "16384 13107" "29696 23757"; do
  read -r SIZE PREFIX <<< "$spec"
  ais_bench --models vllm_api_stream_chat --datasets synthetic_tokenid --mode perf \
      --tokenid-config-request-size "$SIZE" --tokenid-config-prefix-len "$PREFIX" \
      --batch-size 1 8 16 32 40 50 64 \
      --num-prompts 1 8 16 32 40 50 64 \
      --request-count 64 \
      --stream --model-abbr qwen3.8 --path /mnt/weight/Qwen3.8-27B-w8a8 \
      --max-out-len 1024 --num-warmups 16
done
# 每条命令 7 个并发组合；3 条命令 = 21 个组合，输入规格之间串行
# 数据集侧参数全部单值；展开器按组合复制时仅改 reader_cfg.test_range 以承载 num-prompts
```

### 3.3 关键语义定义

**"轮数 = 测试组合数"**（需求方澄清）：一轮 = 一个参数组合的完整测试；`--batch-size 1 8 16` + 单数据集 = 3 轮。"多轮并发测试"即"多组合并发批量测试"。

| 术语    | 定义                 | 对应参数                                                                                                                                                                                                            |
| ----- | ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 轮数    | 测试组合数              | len(--batch-size)（`--num-prompts` 与之取值个数一致、按位置一一对应）                                                                                                                                                                       |
| 并发数   | 单轮同时 in-flight 请求数上限 | `--batch-size`（每轮取一值，映射模型 `batch_size`）；是并发窗口而非"每次发送的个数"，请求完成后立即补位，无固定波次 |
| 每轮请求数 | 单轮实际发出的请求总数        | `--num-prompts`（每轮取一值，写入 `reader_cfg.test_range="[:N]"`）；与并发数一一对应（取值个数必须一致）。生效请求数：指定时为 min(N, RequestCount)，**未指定时默认对全量数据集评测，取数据集全部样本（RequestCount）**；生效请求数小于并发数时 V01 告警"窗口跑不满" |
| 输入规格组 | 输入总长度 / 共享前缀长度     | `--tokenid-config-request-size`（`RequestSize`）与 `--tokenid-config-prefix-len`（`PrefixLen`）**均为单值 int token 数**，一次运行只有一套；`--tokenid-config-prefix-len` 只接受整数 token 数（与配置字段 `PrefixLen` 同类型），**不接受小数/比例**（cache80 直接写 6554、cache0 写 0） |

***

## 4. 具体设计方案

### 4.1 设计原则

1. **参数 1:1 对应配置字段**：不引入与配置无关的新参数；配置文件里有、CLI 缺失的字段（模型与数据集的 `abbr`、`stream`、`use_timestamp`、`RequestCount`、`RequestSize`、`PrefixLen`、`StringConfig`）补齐同名参数，已有参数（`--batch-size` 等）只做列表化扩展；
2. **最小侵入**：新增逻辑集中在 CLI 配置管理层（唯一执行期改动是 LocalRunner 的任务间冷却钩子，见 2.3.1/4.3）；执行/状态/隔离复用既有机制；
3. **单值完全兼容**：所有扩展参数单值用法与改造前行为逐字节等价；新增的"并发窗口跑不满"检查只告警不阻断，老脚本可原样执行；
4. **perf 数据保真**：多组合默认串行执行；用户显式提高并行度时告警提示数据风险，不静默放行；
5. **聚焦 vLLM 链路**：设计、测试、文档聚焦 vllm\_api + synthetic；模型侧覆盖机制天然作用于全部 service 模型，不做人为收窄。

### 4.2 接口定义（B / 文档质量 e）

#### 4.2.1 配置参数 CLI 化改造

改造口径：**参数 1:1 对应配置字段**。配置文件中存在、但 CLI 缺失的字段补齐同名参数；已有参数只做列表化或语义澄清；结构性字段（决定协议、代码路径或数据构造语义）保持仅配置。第三列"改造分析"取值为 **不改造 / 改造CLI / 新增CLI** 三种：`不改造` 指无对应 CLI 参数（结构性字段）或既有 CLI 参数保持原样（如 `--path`），`改造CLI` 指已有 CLI 参数需要列表化或语义扩展，`新增CLI` 指配置有而 CLI 无、需新增同名参数。

**服务化推理后端**（`configs/models/vllm_api/*.py`，基线 [my\_model.py](ais_bench/benchmark/configs/models/my_model.py)）：

| 参数类型    | 对应配置字段                 | 改造分析  | CLI参数名称                                  | 说明                                                                                                                   |
| :------ | :--------------------- | :---- | :--------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| 服务化推理后端 | `attr`                 | 不改造   | —                                        | 固定 `service`，决定走 API 任务还是本地任务，结构性不可配置                                                                                |
| 服务化推理后端 | `type`                 | 不改造   | —                                        | API 类名（`VLLMCustomAPI` / `VLLMCustomAPIChat` / TGI 等），决定请求协议、SSE 解析与 URL 路径，结构性不可配置                                  |
| 服务化推理后端 | `path`                 | 不改造   | `--path`                                 | 单值广播；需模型路径的数据集（Synthetic/ShareGPT/MooncakeTrace）下必须非空且存在，展开期校验并据此派生数据集 `model_path`                                                         |
| 服务化推理后端 | `model` / `model_name` | 不改造   | `--model-name`                           | 按模型类构造器签名决定落 `model` 还是 `model_name`，即请求体中的模型标识                                                                      |
| 服务化推理后端 | `host_ip`              | 不改造   | `--host-ip`                              | 单值广播；`url` 为空时参与拼接 base url                                                                                          |
| 服务化推理后端 | `host_port`            | 不改造   | `--host-port`                            | 单值广播；`url` 为空时参与拼接 base url                                                                                          |
| 服务化推理后端 | `url`                  | 不改造   | `--url`                                  | 非空时优先于 host\_ip/host\_port；须为 base url，路径由模型类自行追加（如 `v1/completions`）                                                |
| 服务化推理后端 | `api_key`              | 不改造   | `--api-key`                              | 写入 `Authorization: Bearer` 请求头                                                                                       |
| 服务化推理后端 | `retry`                | 不改造   | `--retry`                                | 单请求失败重试次数                                                                                                            |
| 服务化推理后端 | `batch_size`           | 改造CLI | `--batch-size`                           | 已有参数列表化；并发维度，映射为模型 `batch_size`（inferencer 并发信号量上限；实现上每进程最多 500 并发、超出自动拆分为多个 worker 进程），不是组合任务数 |
| 服务化推理后端 | `request_rate`         | 不改造   | `--request-rate`                         | `0` = 不限速（closed-loop，受 `batch_size` 约束）；`>0` 为 open-loop RPS；与 `use_timestamp` 互斥，后者优先                              |
| 服务化推理后端 | `use_timestamp`        | 新增CLI | `--use-timestamp` / `--no-use-timestamp` | 按数据集 `timestamp` 字段调度发送；开启后 `request_rate` 失效且 `batch_size` 不再限制 in-flight，与 sweep 并发档语义冲突时告警；随机合成数据集无 `timestamp` 字段，显式开启按 V09 报错（避免运行期 `NO_TIMESTAMPS_ERROR`）                        |
| 服务化推理后端 | `traffic_cfg`          | 不改造   | —                                        | 仅 `request_rate>0` 时生效的 ramp-up/burstiness 参数；本期 sweep 固定 closed-loop，暂不 CLI 化（未来支持 open-loop 扫描时再补 `--traffic-cfg`） |
| 服务化推理后端 | `max_out_len`          | 不改造   | `--max-out-len`                          | 请求体 `max_tokens`                                                                                     |
| 服务化推理后端 | `generation_kwargs`    | 不改造   | `--generation-kwargs`                    | 整字典替换后写入请求体；禁止包含 `stream` 键（请用 `--stream`）                                                                           |
| 服务化推理后端 | `stream`               | 新增CLI | `--stream` / `--no-stream`               | 仅流式可统计 TTFT/TPOT；`False` + `--mode perf` 时告警并标注 `ttft_valid=false`                                                   |
| 服务化推理后端 | `abbr`                 | 新增CLI | `--model-abbr`                           | 作为全部模型副本的 abbr 前缀，展开时幂等追加 `-bs{N}`；逐组合唯一，避免 perf 模式 `_merge_datasets` 按 model\_abbr + type + inferencer 把组合合并        |
| 服务化推理后端 | `trust_remote_code`    | 不改造   | `--trust-remote-code`                    | 广播；同时写入数据集顶层 `trust_remote_code` 与 `config.TrustRemoteCode`                                                          |
| 服务化推理后端 | `pred_postprocessor`   | 不改造   | —                                        | 答案抽取后处理，属评测语义而非测试规格，结构性不可配置                                                                                          |
| 服务化推理后端 | `meta_template`        | 不改造   | —                                        | 对话角色与模板，决定请求体结构，结构性不可配置                                                                                              |
| 服务化推理后端 | `enable_ssl`           | 不改造   | —                                        | 连接层开关，出厂配置均未使用；HTTPS 场景在配置文件中开启即可                                                                                    |
| 服务化推理后端 | `verbose`              | 不改造   | —                                        | 模型级日志开关，与全局 `--debug` 语义重叠，不新增双开关                                                                                    |

**随机合成数据集**（`configs/datasets/synthetic/*.py`，基线 [synthetic\_gen\_tokenid.py](ais_bench/benchmark/configs/datasets/synthetic/synthetic_gen_tokenid.py)）：

字段来源分三层，下表按层排列：① `synthetic_config` 内用户可写键（`Type`/`RequestCount`/`TokenIdConfig` 或 `StringConfig`/`TrustRemoteCode`，由 [\_check\_synthetic\_config L138-168](ais_bench/benchmark/datasets/synthetic.py#L138-L168) 校验）；② 数据集条目级键（`type`/`abbr`/`reader_cfg`/`infer_cfg`/`eval_cfg`）；③ 加载期入参/注入（顶层 `model_path`/`trust_remote_code`，以及运行时注入的 `config.ModelPath`），不属于用户配置字段。本表参数**全部单值**：用户侧只提供一份随机合成数据集配置；展开器按组合复制时仅改 `reader_cfg.test_range`（承载 `--num-prompts`），其余字段逐组合一致。之所以不能提供多份参数不同的 synthetic 配置：perf 模式按 **model abbr + 数据集 `type` + inferencer** 合并数据集（[workers.py L187-206](ais_bench/benchmark/cli/workers.py#L187-L206) 的 `_merge_datasets`），同模型下的多个 synthetic 配置会被并成一个任务，参数与指标将无法区分（多组合展开时由 V07 校验；单档多合成数据集沿用既有行为）。

| 参数类型    | 对应配置字段                                           | 改造分析  | CLI参数名称                          | 说明                                                                                                                                                                                                                                      |
| :------ | :----------------------------------------------- | :---- | :------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 随机合成数据集 | `config.Type`                                    | 不改造   | —                                | `tokenid` / `string`，必填，由配置文件决定；本期 sweep 场景推荐 `tokenid`（`string` 模式实际输入长度不可控，无法与并发档构成可比矩阵），`string` 相关参数仍按 1:1 原则提供。`--tokenid-config-request-size`/`--tokenid-config-prefix-len` 仅 Type=tokenid 可用，`--string-config-input`/`--string-config-output` 仅 Type=string 可用，不匹配按 V09 报错 |
| 随机合成数据集 | `config.RequestCount`                            | 新增CLI | `--request-count`                | 必填，`1 ≤ v ≤ 2^20`；**单值**样本池大小；每轮实际请求数由 `--num-prompts` 切片决定（`min(v, num_prompts)`），`num_prompts > v` 时按 V02 告警                                                                                                                          |
| 随机合成数据集 | `config.TokenIdConfig.RequestSize`               | 新增CLI | `--tokenid-config-request-size`  | `Type=tokenid` 时必填，`1 ≤ v ≤ 2^20`；**单值**，一次运行只有一套输入规格；多规格由外层脚本循环                                                                                                                                                                        |
| 随机合成数据集 | `config.TokenIdConfig.PrefixLen`                 | 新增CLI | `--tokenid-config-prefix-len`    | 可选，默认 0；**单值整数 token 数**（与 `PrefixLen` 字段同类型，不接受小数/比例）；`0 ≤ v ≤ RequestSize`                                                                                                                                           |
| 随机合成数据集 | `config.StringConfig.input`                      | 新增CLI | `--string-config-input`（JSON）    | JSON 子对象，对应配置键 `Input`（大小写敏感），形如 `{"Method":"uniform","Params":{...}}`（`Method` 取 uniform/gaussian/zipf 之一）；仅 `Type=string` 可用；单值，按 `check_synthetic_string_config` 的规则校验 `Method`/`Params` 白名单                                                                |
| 随机合成数据集 | `config.StringConfig.output`                     | 新增CLI | `--string-config-output`（JSON）   | JSON 子对象，对应配置键 `Output`（大小写敏感），结构同 input；仅 `Type=string` 可用；单值，按 `check_synthetic_string_config` 的规则校验 `Output`                                                                                                                                   |
| 随机合成数据集 | `config.TrustRemoteCode`                         | 不改造   | `--trust-remote-code`            | 可选，不参与必填校验；与数据集顶层 `trust_remote_code` 取或（任一 True 即生效）                                                                                                                                                                                   |
| 随机合成数据集 | `abbr`                                           | 新增CLI | `--dataset-abbr`                 | 数据集条目级；**单值**，直接覆盖唯一数据集的 abbr，不追加后缀；与模型 abbr 的唯一性由 V03 校验                                                                                                                                                                               |
| 随机合成数据集 | `reader_cfg`                                     | 不改造   | —                                | 读取列定义，结构性不可配置                                                                                                                                                                                                                           |
| 随机合成数据集 | `infer_cfg`                                      | 不改造   | —                                | `PromptTemplate` / `ZeroRetriever` / `GenInferencer`；perf 链路的结构性组成，不可配置                                                                                                                                                                 |
| 随机合成数据集 | `eval_cfg`                                       | 不改造   | —                                | `--mode perf` 的 workflow 不包含 Eval，不参与性能链路                                                                                                                                                                                               |
| 随机合成数据集 | 顶层 `model_path` / `trust_remote_code`（`load` 入参） | 不改造   | `--path` / `--trust-remote-code` | 派生字段，不在 `synthetic_config` 内；展开期显式写入数据集顶层，保证与 `_fill_dataset_configs` 的自动回填结果一致                                                                                                                                                         |

> `config.ModelPath` 不列入本表：它不是用户配置字段，`load()` 一进入即用 `kwargs.model_path` 无条件覆盖（[synthetic.py L269-270](ais_bench/benchmark/datasets/synthetic.py#L269-L270)），用户即使写入也会被覆盖。

> 逐字段的展开行为、取值优先级见 4.2.2，启动前校验清单见 4.2.3；`traffic_cfg`/`enable_ssl`/`verbose`/`meta_template` 的"不改造"结论如与后续需求冲突，可直接按同名参数补入本表与 4.2.2。

#### 4.2.2 CLI 接口（对外，唯一用户入口）

| 参数                                           | 改造前        | 改造后                                                                                                                                                                                         | 兼容性说明                |
| -------------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `--batch-size`                               | 单 int，范围校验 | `nargs='+'` 接受 1..N 个 int，逐元素范围校验；解析后长度 1 归一为 int 再覆盖配置（保证 batch_size 为 int）；列表长度>1 时触发组合展开                                                                                                            | 单值 = 长度 1 列表→归一为 int，行为逐字节等价 |
| `--num-prompts`                              | 单 int      | `nargs='+'`；与 `--batch-size` **严格一一对应**（按位置配对，两侧取值个数必须一致；一侧列表一侧标量时直接报错，不支持单值广播；整体不传时各档均按全量数据集评测）；两侧取值个数不一致 → V01 启动前报错（不静默截断）；逐组合写入 `reader_cfg.test_range="[:N]"`；实际请求数 = min(N, `RequestCount`)；`batch_size` 为并发窗口而非单批发送量，请求完成即补位、无波次，故不做整除性检查；仅当并发窗口大于生效请求数时 V01 告警"窗口跑不满"、继续执行                                                     | 单值用法与改造前逐字节等价；`--batch-size` 为多值时必须提供相同个数的 `--num-prompts`；配置已显式设置 `test_range` 时沿用既有语义（告警并忽略本参数）        |
| `--request-count`（新增）                        | 无          | 单 int（**非列表**）；覆盖唯一随机合成数据集的 `RequestCount`，各组合共用同一值                                                                                                                                         | 不传时沿用配置文件值           |
| `--tokenid-config-request-size`（新增）          | 无          | 单 int（**非列表**）；覆盖 `RequestSize`，一次运行只有一套输入规格                                                                                                                                                | 不传时沿用配置文件值           |
| `--tokenid-config-prefix-len`（新增）            | 无          | 单 int（**非列表**）；覆盖 `PrefixLen`，绝对 token 数，不接受小数/比例（与配置字段同类型）；须 `0 ≤ v ≤ RequestSize`                                                                                                                   | 不传时沿用配置文件值           |
| `--string-config-input`（新增）                  | 无          | JSON 子对象（`type=json.loads`），单值；仅 `config.Type=string` 可用；结构 `{"Method":"uniform","Params":{...}}`（`Method` 取 uniform/gaussian/zipf 之一），按 `check_synthetic_string_config` 的 `Method`/`Params` 白名单规则校验 | 不传时沿用配置文件值           |
| `--string-config-output`（新增）                 | 无          | JSON 子对象，单值；与 input 同构，按同一规则校验 `Output`                                                                                                                                                     | 不传时沿用配置文件值           |
| `--model-abbr`（新增）                           | 无          | 单 str；覆盖全部模型副本的 abbr 前缀，展开时追加 `-bs{N}`（逐组合唯一，避免被 `_merge_datasets` 合并）                                                                                                                      | 不传时用配置文件值            |
| `--dataset-abbr`（新增）                         | 无          | 单 str；直接覆盖唯一数据集 abbr，不追加后缀；与模型 abbr 冲突由 V03 拦截                                                                                                                                              | 不传时用配置文件值            |
| `--stream` / `--no-stream`（新增）               | 无          | `BooleanOptionalAction`；广播到全部模型副本                                                                                                                                                           | 不传时用配置文件值（各配置自行设定，如 `vllm_api_stream_chat` 为 True、`my_model` 为 False；模型类缺省 False）   |
| `--use-timestamp` / `--no-use-timestamp`（新增） | 无          | `BooleanOptionalAction`；广播到全部模型副本；随机合成数据集无 `timestamp` 字段，显式开启按 V09 报错                                                                                                                  | 不传时用配置文件值（出厂配置均为 False）  |

> 未列出的既有参数（`--mode`/`--work-dir`/`--num-warmups`/`--path`/`--model-name`/`--host-ip`/`--host-port`/`--url`/`--api-key`/`--retry`/`--request-rate`/`--max-out-len`/`--generation-kwargs`/`--trust-remote-code` 等）语义完全不变，单值广播到全部模型副本（`--path` 唯一例外：展开期额外要求非空且目录存在，并据此派生数据集 `model_path`）。`--generation-kwargs` 禁止包含 `stream` 键（请用 `--stream`）。

> **仍不提供 CLI 的字段**仅限结构性/代码级字段：模型 `type`/`attr`/`pred_postprocessor`，数据集 `type`/`config.Type`/`reader_cfg`/`infer_cfg`/`eval_cfg`。它们决定协议、代码路径或数据构造语义而非可扫描的测试规格，开放 CLI 会允许非法组合（如用 TGI 类打 vLLM 服务）。`config.TokenIdConfig` 与 `config.StringConfig` 的子项已按字段 1:1 拆为 `--tokenid-config-request-size`/`--tokenid-config-prefix-len`/`--string-config-input`/`--string-config-output` 四个参数。

#### 4.2.3 内部模块接口

| 接口                          | 调用方 → 提供方                                    | 契约                                                                                                           |
| --------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `expand_sweep_combinations` | config\_manager 配置加载流程 → 展开函数                | 单值输入（含长度 1 列表解包为 int）仅应用新增字段覆盖（abbr/stream/use\_timestamp/RequestCount 等）后返回原对象（等价路径）；展开输入返回模型/数据集副本，不修改入参；用户侧只提供一份数据集配置                                     |
| `validate_pairing`          | `expand_sweep_combinations` → 校验函数           | 纯函数：一一对应配对（两侧取值个数必须一致）/ 数量不一致（含一侧列表一侧标量）报错；`batch_size` 为并发窗口，不做整除性/波次检查，仅当并发窗口大于生效请求数时返回 WARNING、不阻断；仅对 `--batch-size`↔`--num-prompts` 调用一次                                            |
| `validate_config_fields`    | `expand_sweep_combinations` → 校验函数           | 纯函数：执行 V01\~V10（配对、范围、abbr 唯一、path 存在、PrefixLen≤RequestSize、stream 告警、数据集数量、PrefixLen 整数类型、Type 匹配与 JSON 子配置合法性、`generation_kwargs` 禁含 `stream`），业务错误一次性汇总后抛错（V01 的"窗口跑不满"为非阻断 WARNING） |
| `max_num_workers` 并行提醒      | 展开函数 → 只读 `args.max_num_workers`/`args.mode` | 不修改配置、不注入；仅当**多任务并行（组合数>1 且该值 >1）且 mode 为 perf** 时输出 WARNING 提示数据可能失真（缺省 1 即串行；精度模式不告警）                      |
| `aggregate_batch_perf`      | PerfViz 收尾 → 批量汇总                            | manifest 不存在或组合数=1 时跳过（单组合零开销）；返回 CSV 路径与 HTML 报告路径（HTML 渲染失败时为 None，不影响 CSV）                                     |
| `render_batch_perf_report`  | `aggregate_batch_perf` → HTML 渲染              | 入参为与 CSV 同源的 rows + manifest + 运行期告警；输出 `batch_perf_report.html` 路径，渲染/依赖异常返回 None 且只 WARNING，不改 CSV 与退出码                    |

**运行前校验清单**（启动前 fail-fast，业务错误一次性汇总，避免压测跑到一半才发现；标注 WARNING 的项不阻断执行）。校验在配置加载阶段统一执行，与是否触发展开无关：单值命令同样执行 V01\~V10（仅不产生副本与 manifest），因此单值下的非法取值（如 `--tokenid-config-prefix-len 0.8`）也在启动前报错：

| 编号  | 校验                                                                                                                                                                                                                                                                      | 处理                                                                                                                     |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| V01 | 一一对应配对（仅 `--batch-size`↔`--num-prompts`）；两侧取值个数不一致（含一侧列表一侧标量）→ 报错，不支持单值广播。`batch_size` 为客户端最大并发请求数（并发窗口），请求完成即补位、不存在固定波次，因此**不做整除性/波数检查**。配对后按**生效请求数**判断：指定 `--num-prompts` 时为 `min(num_prompts, request_count)`，**未指定时默认对全量数据集评测，取数据集全部样本（`request_count`）**；当 `batch_size > 生效请求数` 时并发窗口跑不满 → WARNING 并继续；两者均未知、或配置已显式设置 `reader_cfg.test_range` 致 `--num-prompts` 被忽略时，跳过该检查                                                                                                            | 数量不一致报错，提示两侧个数与修复建议（每个 `--batch-size` 对应一个 `--num-prompts`）；窗口跑不满告警含 batch\_size、生效请求数与建议（`--num-prompts`/`--request-count` 不小于 `--batch-size`）；告警不阻断执行                                                       |
| V02 | `batch_size` / `num_prompts` 逐元素范围（`batch_size ≥ 1`、`num_prompts ≥ 1`）；`request_count` / `request_size` / `prefix_len` 单值类型与范围（`1 ≤ request_count ≤ 2^20`、`1 ≤ request_size ≤ 2^20`、`prefix_len ≥ 0`）；`num_prompts > request_count` 时样本池不足                                                                                                        | 越界报错并指明第几个值非法；`num_prompts > request_count` 给 WARNING（实际请求数退化为 `RequestCount`，并发窗口可能因此跑不满，V01 一并告警，提示同步调大 `--request-count`） |
| V03 | `abbr` 全局唯一（模型、数据集分别校验）；**仅多组合展开时生效**，单档/非 sweep 路径沿用既有的「同名数据集 abbr 由 `_merge_datasets` 合并为一个任务」行为                                                                                                                                                                                                                                                 | 冲突报错，列出冲突名与来源                                                                                                          |
| V04 | `path` 非空且目录存在（当数据集属于 `DATASETS_NEED_MODELS`，展开期据此派生数据集 `model_path`）                                                                                                                                                             | 报错并指明 `--path`；前置替代运行期 `UTILS-CFG-001`（path 为空）与 `SyntheticDataset` 的 `ModelPath does not exist`（目录不存在）                               |
| V05 | 数据集内部一致性：`PrefixLen ≤ RequestSize`（`RequestSize > 0` 与 `PrefixLen ≥ 0` 由 V02 保证）                                                                                                                                                                                                                             | 报错并给出合法区间，替代运行期 `check_range` 失败                                                                                                                     |
| V06 | `stream=False` + perf                                                                                                                                                                                                                                                   | WARNING + 标注 `ttft_valid=false`                                                                                        |
| V07 | 数据集数量：多组合展开时，用户侧 `--datasets` 只能指定一个随机合成数据集，配置内也只能存在一个 synthetic 条目（展开器按组合复制、仅改 `reader_cfg.test_range` 的副本不计）；**单档/配置文件路径沿用既有多合成数据集行为，不拦截** | 报错，提示多组合展开只支持一个随机合成数据集（多个会被 `_merge_datasets` 合并成 1 个任务、1 个报告组，结果不可区分；多规格请用外层循环）                                        |
| V08 | `--tokenid-config-prefix-len` 类型校验：必须为整数 token 数，不接受小数/比例写法（如 `0.8`）                                                                                                                                                                      | 报错并给出参数名，提示改为绝对 token 数（如 `--tokenid-config-prefix-len 6554`）                        |
| V09 | 新增参数与数据集 `config.Type` 匹配（tokenid 组与 string 组不可交叉使用）；string 子对象结构校验（`Input`/`Output` 的 `Method`/`Params` 键集合与白名单，复用 `check_synthetic_string_config`）；`--use-timestamp` 显式开启且数据集为随机合成                                                                                                                         | 报错并指出参数名、非法字段及期望结构；Type 不匹配直接报错；未知键/非法 Method 不静默忽略；合成数据集无 `timestamp` 字段，开启后会在运行期抛 `TINFER_CODES.NO_TIMESTAMPS_ERROR`，故前置报错提醒改用 `--request-rate`                                                                     |
| V10 | `--generation-kwargs` 不得包含 `stream` 键：该键会覆盖请求体中的 stream 标志，而客户端仍按模型级 `stream` 解析，导致服务端流式行为与客户端解析模式不一致                                                                                                                                                                     | 报错并提示改用 `--stream` / `--no-stream`                                                                                          |

### 4.3 总体架构与现有代码的关系

改动分层视图（★=本次修改/新增，其余为复用）：

```mermaid
flowchart TB
    subgraph layer1["接入层（改动集中区）"]
        direction LR
        AP["★ argument_parser<br/>batch-size / num-prompts<br/>nargs 列表化 + request-count / tokenid-config-request-size / tokenid-config-prefix-len / model-abbr / dataset-abbr / stream / use-timestamp / string-config-input / string-config-output 单值参数"]
        CM["★ config_manager<br/>expand_sweep_combinations 展开<br/>字段校验 V01~V10<br/>manifest 生成 / 冷却字段注入"]
    end
    subgraph layer2["调度层（复用 + 参数注入）"]
        direction LR
        PT["Partitioner<br/>combinations 配对展开"]
        LR["LocalRunner<br/>max_num_workers 缺省 1<br/>失败隔离 + 任务间冷却钩子"]
        TM["TasksMonitor<br/>双模式状态表"]
    end
    subgraph layer3["执行层（复用）"]
        direction LR
        IT["InferTask<br/>warmup→测量"]
        SD["SyntheticDataset<br/>RequestCount 按需生成"]
    end
    subgraph layer4["汇总层（扩展）"]
        direction LR
        PV["PerfViz<br/>单任务指标"]
        BS["★ BatchPerfSummarizer<br/>跨任务聚合 CSV<br/>+ HTML 性能报告"]
    end
    AP --> CM --> PT --> LR --> IT
    LR --> TM
    LR --> PV --> BS
    CM -.->|"manifest 参数快照"| BS
```

与现有架构的关系（A.a）：

| 改动文件                                      | 改动性质   | 与现有代码的关系                                                                                                                                                                                                                                                         |
| ----------------------------------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cli/argument_parser.py`                  | 修改     | 既有 `--batch-size`/`--num-prompts` 改 `nargs='+'`；新增单值 `--request-count`/`--tokenid-config-request-size`/`--tokenid-config-prefix-len`/`--model-abbr`/`--dataset-abbr`/`--stream`/`--use-timestamp`/`--string-config-input`/`--string-config-output`，均为配置字段 1:1 映射 |
| `cli/config_manager.py`                   | 修改+新增  | 新增 `expand_sweep_combinations`/`validate_pairing`/`validate_config_fields`（纯函数，无状态）；在既有 `_apply_cli_api_model_overrides` 之后、`_fill_dataset_configs` 之前调用（保证 `model_path` 派生基于最终 path）；新增字段（abbr/stream/use_timestamp 等）由展开器直接写入、**不要求配置中已存在该键**（与既有覆盖逻辑"仅覆盖已存在键"不同，否则未写 `stream` 的配置会让 `--stream` 静默失效）；`_apply_cli_api_model_overrides` 需接受列表形态的 `batch_size`（按组合取生效值，不直接写入配置）；`_fill_dataset_configs` 内的 `fill_test_range_use_num_prompts` 在 `num_prompts` 为列表时跳过（`test_range` 由展开器逐副本写入，避免把列表拼进 `test_range` 字符串）                                                                          |
| `cli/workers.py`                          | 修改（1 行透传） | `Infer.update_cfg` 已把 `--max-num-workers`（缺省 1）写入 runner；方案只读该值做告警，不修改。唯一改动为在既有 `runner_cfg` 赋值块后，仅当配置中存在 `sweep_cooldown_s` 时才写入 `runner_cfg['sweep_cooldown_s']`，把展开器写入的内部调度字段透传给 `LocalRunner`（`RUNNERS.build(cfg.infer.runner)` 只消费 runner 子树），无逻辑变更 |
| `summarizers/perf_batch.py`（新增）、`summarizers/templates/batch_perf_report.html.j2`（新增模板） | 新增     | `aggregate_batch_perf` 读 manifest + performances 聚合 CSV，并以同源 rows 渲染 HTML 报告；注册为 PerfViz 收尾的批量汇总入口（与 `default_perf.py` 并列，不改其既有逻辑）                                                                                                                                                                                                          |
| `partitioners/base.py`                    | **不改** | `model_dataset_combinations` 配对展开与成员校验已存在，展开器只需保证副本同时出现在顶层 `models`/`datasets` 列表中                                                                                                                                                                                                  |
| `runners/local.py`                        | 修改（约 10 行） | 串行执行（`max_num_workers=1`）时读取展开器写入的内部调度字段 `sweep_cooldown_s`（非 CLI、不进 manifest），从第 2 个任务起在相邻任务之间 `sleep`，实现任务间冷却；并行执行时不生效                                                                                                                                                                                                  |

### 4.4 代码与类设计（A.b）

新增代码集中于两处，均为无状态纯函数/轻量类，可独立单测：

```mermaid
classDiagram
    class CombinationSpec {
        +int index
        +int batch_size
        +int num_prompts
        +int request_count
        +int request_size
        +int prefix_len
        +str model_abbr
        +str dataset_abbr
    }
    class SweepResult {
        +List~dict~ models
        +List~dict~ datasets
        +List~tuple~ combinations
        +dict manifest
    }
    class validate_pairing {
        <<function>>
        +pair(bs_list, np_list) List~Tuple~int,int~~
    }
    class validate_config_fields {
        <<function>>
        +check(models, datasets, cli_args) List~str~
    }
    class expand_sweep_combinations {
        <<function>>
        +expand(models, datasets, cli_args) SweepResult
        -_build_manifest(specs, cli_args) dict
    }
    class aggregate_batch_perf {
        <<function>>
        +aggregate(work_dir, manifest) BatchPerfArtifacts
        -_load_perf_json(path) dict
    }
    class render_batch_perf_report {
        <<function>>
        +render(rows, manifest, warnings, out_dir) Optional~Path~
        -_build_charts(rows) List~Figure~
    }
    class BatchPerfArtifacts {
        +Path csv_path
        +Optional~Path~ html_path
    }
    class validate_pairing {
        +pair(bs, np) List~Tuple~int,int~~
    }
    expand_sweep_combinations ..> validate_pairing : 调用
    expand_sweep_combinations ..> validate_config_fields : 调用
    expand_sweep_combinations ..> CombinationSpec : 生成
    expand_sweep_combinations ..> SweepResult : 返回
    aggregate_batch_perf ..> CombinationSpec : 读取manifest
    aggregate_batch_perf ..> render_batch_perf_report : 调用（CSV 落盘后）
    aggregate_batch_perf ..> BatchPerfArtifacts : 返回
    render_batch_perf_report ..> BatchPerfArtifacts : html_path
```

核心签名：

```python
# cli/config_manager.py 新增（伪代码，实现风格对齐模块内既有函数）

def validate_pairing(left: Union[int, List[int]],
                     right: Union[int, List[int]]) -> Tuple[List[Tuple[int, int]], List[str]]:
    """配对校验（仅用于 `--batch-size`↔`--num-prompts` 一组）。
    - 入参已归一：长度 1 的列表由调用方先解包为 int，此处只区分标量/多元素列表
    - 双列表等长  → 按下标一一配对 [(bs1,np1), (bs2,np2)...]
    - 一侧列表一侧标量 → raise UsageError（不支持广播，必须一一对应）
    - 双列表不等长 → raise UsageError（提示每个 --batch-size 需对应一个 --num-prompts）
    - batch_size 是客户端最大并发请求数（并发窗口），请求完成后立即补位、不存在固定波次，
      因此不做整除性检查；仅当 batch_size > 生效请求数（指定 np 时取 min(np, request_count)，
      未指定 np 时默认全量评测、取 request_count）即并发窗口跑不满时 → WARNING 并继续
    - 返回配对结果与告警列表
    """

def expand_sweep_combinations(models: List[dict], datasets: List[dict],
                              cli_args: dict) -> SweepResult:
    """组合展开。
    - 单值归一：`--batch-size`/`--num-prompts` 解析结果恒为 list，长度 1 时先解包为 int 再走既有
      config_manager 单值覆盖路径，保证写入模型配置的 batch_size 始终是 int（进程数/信号量按 int 使用）
    - 组合 = `--batch-size` 列表逐项（`--num-prompts` 一一对应，取值个数必须一致），一档并发即一个组合；
      每个组合的 batch_size 即该轮的并发窗口（上限）；生效请求数：指定 num_prompts 时为
      min(num_prompts, RequestCount)，未指定时默认全量评测（取 RequestCount）；两者之间不存在整除/波次约束
    - 深拷贝模型配置：写入 batch_size 与 num_prompts 的生效值；
      abbr = (--model-abbr 或配置值) 幂等追加 `-bs{N}`（逐组合唯一，避免被 perf 模式 `_merge_datasets`
      按 model_abbr + type + inferencer 合并）；
      stream 取 --stream/--no-stream 或配置值（模型类缺省 False）；
      use_timestamp 取 --use-timestamp 或配置值（缺省 False）；
      path/max_out_len/generation_kwargs 等按 CLI 广播
    - 数据集参数全部单值，原样写入唯一数据集配置；再按组合复制 dataset cfg，仅把 `reader_cfg.test_range` 置为 `[:num_prompts]`，
      并与对应 model 副本一一配对（model_abbr 逐组合唯一，perf 模式合并键不重复，不会被 `_merge_datasets` 合并）；
      若唯一数据集配置已显式设置 `reader_cfg.test_range`，沿用既有语义：告警并忽略 `--num-prompts`（不覆盖），
      此时跳过多余的并发窗口检查，manifest 的 `num_prompts` 记 null；
      对 DATASETS_NEED_MODELS 类型写入顶层 model_path/trust_remote_code
    - 副本回填：模型/数据集副本除写入 `model_dataset_combinations` 外，同时并入顶层 `models`/`datasets` 列表
      （Partitioner 要求 combinations 成员必须存在于顶层列表，否则抛 AISBenchConfigError）
    - 构建 model_dataset_combinations 按下标配对（M 份模型副本 ↔ M 份数据集副本）
    - 执行校验清单 V01~V10（见 4.2.3），业务错误一次性汇总后抛错；WARNING 项汇总输出后继续
    - 生成 manifest（不含 api_key 等敏感字段）
    - 写入内部调度字段 `sweep_cooldown_s`（仅在多组合时，供 LocalRunner 串行冷却；非 CLI、不进 manifest）
    全部为单值（含长度 1 列表解包）时走等价路径：新增字段覆盖（abbr/stream/use_timestamp/RequestCount 等）照常生效，
    但不产生副本、不生成 manifest、不写冷却字段。
    """

# summarizers/perf_batch.py（新增）
def aggregate_batch_perf(work_dir: Path, manifest: dict) -> BatchPerfArtifacts:
    """聚合 performances/*.json → batch_perf_summary.csv，随后以同源 rows 渲染
    batch_perf_report.html。
    个别组合结果缺失时该行标记 fail，不阻塞其余行（亦不进入 HTML 曲线）。
    HTML 依赖缺失或渲染异常 → warning 且 html_path=None，CSV 正常返回。"""
```

设计要点：

- **配对规则内置**：`--batch-size` 与 `--num-prompts` 严格一一对应，规则简单且唯一，直接在 `validate_pairing` 内实现，不额外抽象策略类（避免为单条规则过度建模）；
- **展开为纯函数**：输入输出全部显式（无全局状态读写，manifest 落盘由调用方执行），保证可单测与幂等；
- **汇总不新增类**：架构图中的 `BatchPerfSummarizer` 指 `summarizers/perf_batch.py` 模块，落地为 `aggregate_batch_perf` + `render_batch_perf_report` 两个模块级函数；
- **不引入新类层次**：展开逻辑放 config\_manager 模块级函数，与该模块既有组织方式一致，避免为一期需求过度建模。

### 4.5 数据结构与产物设计（文档质量 c）

#### 4.5.1 combos\_manifest.json（组合参数快照，一次写入不再修改）

```json
{
  "schema_version": 1,
  "ais_bench_version": "x.y.z",
  "created_at": "2026-10-24T12:00:00",
  "cli_args": {"max_out_len": 1024, "num_warmups": 16,
               "generation_kwargs": {"ignore_eos": true},
               "batch_size": [1, 16], "num_prompts": [1, 16],
               "request_count": 64,
               "request_size": 8192, "prefix_len": 6554},
  "combos": [
    {
      "index": 0,
      "model_abbr": "qwen3.8-bs1",
      "dataset_abbr": "synthetic",
      "batch_size": 1,
      "num_prompts": 1,
      "request_count": 64,
      "model_config": {"abbr": "qwen3.8", "model_name": "Qwen3.8-27B",
                       "stream": true, "ttft_valid": true,
                       "use_timestamp": false, "max_out_len": 1024},
      "dataset_config": {"Type": "tokenid", "RequestSize": 8192, "PrefixLen": 6554}
    },
    {
      "index": 1,
      "model_abbr": "qwen3.8-bs16",
      "dataset_abbr": "synthetic",
      "batch_size": 16,
      "num_prompts": 16,
      "request_count": 64,
      "model_config": {"abbr": "qwen3.8", "model_name": "Qwen3.8-27B",
                       "stream": true, "ttft_valid": true,
                       "use_timestamp": false, "max_out_len": 1024},
      "dataset_config": {"Type": "tokenid", "RequestSize": 8192, "PrefixLen": 6554}
    }
  ]
}
```

要点：**不含 api\_key、权重路径等敏感/内部信息**（见 4.5.3）；`schema_version` 支撑未来向前兼容读取（见 4.10.3）；`stream`/`ttft_valid` 保证指标口径可追溯（非流式组合的 TTFT/TPOT 不可比）；`dataset_config` 记录生效的输入构成（`RequestSize`/`PrefixLen` 为 CLI 覆盖后的值），便于复现；`batch_size` 为该档并发窗口（上限），请求完成即补位、不存在波次，因此**不记录波数**。

#### 4.5.2 batch\_perf\_summary.csv（统一汇总）

与单任务 `<model_abbr>/<dataset_abbr>.csv` 保持**同一"指标行"结构**：每个组合展开为若干指标行（E2EL、TTFT、TPOT、ITL、InputTokens、OutputTokens、OutputTokenThroughput、PrefillTokenThroughput 等），统计列沿用单任务口径（Average/Min/Max/Median/P75/P90/P99/N），指标值原样复制、不做二次格式化，保证与单任务结果逐个单元格可对账。

身份列在**每个指标行重复填充**，不出现空单元格：表格软件里可直接筛选、排序、做透视，CI 侧也无需向下填充即可按行定位组合。表头使用可读名称（`Model Abbr` / `Dataset Abbr` / `Batch Size` / `Num Prompts` / `Task Status`），内部字段名仅在代码与 manifest/HTML 中沿用。

**synthetic.json 汇总区**：全部组合的指标行写完后，**空一行**追加一个独立小表——第一行是该区自己的列名（身份列不变，指标列直接用 `synthetic.json` 里的指标名：Benchmark Duration / Total·Failed·Success Requests / Concurrency / Max Concurrency / Request Throughput / Total Input·Generated Tokens / Input·Output·Total Token Throughput），第二行起**每个组合一行**，取值原样复制 JSON 中的文本、**保留原单位**（与上方指标区一致）；结果缺失的组合只填身份列并标记 `Task Status=fail`。空行使两个分区在 Excel 中自然隔开。

| 列                                                             | 来源                   | 说明                                                                              |
| ------------------------------------------------------------- | -------------------- | ------------------------------------------------------------------------------- |
| Model Abbr / Dataset Abbr                                     | manifest             | 组合标识（模型 abbr 含 `-bs{N}` 后缀，可追溯）；逐行填充                                           |
| Batch Size / Num Prompts                                      | manifest             | 轮次参数（并发窗口上限 / 生效请求数：指定时 `min(num_prompts, RequestCount)`，未指定时默认全量评测取 `RequestCount`） |
| Task Status                                                   | 聚合器                  | success / **fail**（缺失组合只写一行标识 + 空指标，不阻塞其余组合）                                        |
| Performance Parameters / Stage                                | performances csv     | 指标名与统计阶段（原样复制）                                                                  |
| Average / Min / Max / Median / P75 / P90 / P99 / N            | performances csv     | 统计值（含单位，原样复制）                                                                   |

同一次 sweep 内 `stream`/`ttft_valid`/`prefix_len`/`request_size`/`output_len` 通常各档一致，属于"整表常量"，因此**不进入 CSV**（口径信息仍完整保存在 manifest 与 HTML 概览表，`ttft_valid=false` 时 CSV 中 TTFT/TPOT/ITL 仍只保留指标名、统计值置空）。

组合按 batch\_size 升序排列，"并发-吞吐曲线"可直接从表读出；面向人读的宽表视图见 4.5.3 的概览表。

#### 4.5.3 batch\_perf\_report.html（性能基准测试报告）

CSV 面向 CI 机器读取，但不适合人看趋势。汇总器在 CSV 落盘后追加生成一份**单文件、离线可开、图表可交互**的 HTML 报告。

**生成约定**

| 项      | 设计                                                                                                                          |
| ------ | --------------------------------------------------------------------------------------------------------------------------- |
| 触发时机   | `aggregate_batch_perf` 聚合完成后立即渲染；触发条件与 CSV 相同（manifest 存在且组合数 > 1），单组合直接跳过                                                      |
| 输出位置   | `<work_dir>/batch_perf_report.html`，与 `batch_perf_summary.csv` 同目录，便于一并归档                                                       |
| 数据来源   | 与 CSV 共用同一份内存 rows（`performances/*.json` 只解析一次，不二次读盘）；逐组合请求明细取自该组合的 `*_details.jsonl`，其中 `time_points` 为 `{"__db_ref__": id}` 引用，需按同目录 `db_data/<db_name>` 的 `numpy_store` 表还原时间戳数组（与 PerfViz 读明细同一规则）                                        |
| 报告标识   | 首两行为 `<!DOCTYPE html>` + `<!-- ais-bench-perf-render:v1 -->`，用于识别旧报告与幂等覆盖                     |
| 写入方式   | 临时文件 + `os.replace` 原子替换；重复执行覆盖同一路径，不产生副本（4.7 manifest 原子性同规则）                                                             |
| 失败降级   | jinja2/plotly 缺失、模板渲染或写盘异常 → `logger.warning` 并返回 None；CSV、状态表与进程退出码完全不受影响                                                      |
| 依赖     | plotly 已在 `requirements/runtime.txt` 中（`summarize_plot.py` 已用 `write_html(include_plotlyjs="cdn")`），直接复用；**jinja2 为新增依赖**，写入同一 requirements 并在汇总链路惰性导入（与 `default_perf` 惰性引入 plotly 的做法一致）。图表片段经 `to_html(full_html=False, include_plotlyjs=False)` 嵌入，仅首图引 CDN，单文件不含内联 JS——CDN 不可达时表格与参数仍可读，仅图表降级为空 |

**报告章节**

| 章节     | 内容                                                                                                                                   |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| 报告头    | 模型名（manifest `model_config.model_name`，缺省回退 abbr）/ 数据集 abbr、stream/ttft\_valid/use\_timestamp、RequestSize/PrefixLen/output\_len/RequestCount、组合数、生成时间、ais\_bench 版本与 manifest `schema_version` |
| 概览     | Basic Information（Model Name / Model Abbr / Dataset Abbr / Dataset Type + 各组合合计的 Total·Success Requests / Total Test Time / Total Output Tokens）+ 全组合汇总宽表（一组合一行：Batch Size / Num Prompts / RPS / Avg·P99 Lat. / Avg·P99 TTFT / Avg·P99 TPOT / Gen. tok/s / Success Rate / Task Status，便于横向比较）、**最佳配置**卡片（"最高输出吞吐"与"最低平均 TTFT"两个口径分别标注，不做单一排序）、结论与建议（按吞吐-并发曲线拐点给出"未饱和 / 接近饱和 / 已过载"判定）                                     |
| 容量曲线   | 两组 Tab 图：Latency Analysis（Avg/P99 端到端延迟、Avg/P99 TTFT、Avg/P99 TPOT）与 Throughput Analysis（Request 吞吐、Token 吞吐〔输出实线 + 输入+输出虚线〕、成功率）；同一可比性分组内按 `batch_size` 升序连线                                                          |
| 逐组合详情  | 每组合一张折叠卡：Run Summary 指标卡（请求数/并发/耗时/吞吐/延迟/成功率）+ 指标统计表（与单任务 `*.csv` 同源同列：Average/Min/Max/Median/P75/P90/P99/N）+ 请求明细表（延迟/TTFT/TPOT/输入输出 token/成功标记，最多展示 200 条）； |
| 口径与缺失  | 指标定义与单位、可比性分组规则、fail 行灰显说明、运行期 WARNING 记录（并发窗口跑不满、非流式）                                                                         |

**可比性规则（避免把不可比的点连成一条线）**

- 曲线按 `(stream, ttft_valid, use_timestamp, request_size, prefix_len)` 分组，每组独立成图与图例；不同输入规格、不同缓存/时间戳模式下不混画；
- 非流式组（`stream=false` 或 `ttft_valid=false`）不渲染 TTFT/TPOT 图，对应单元格渲染为 `—`（与 CSV 置空口径一致，不填 0）；
- `Task Status=fail` 的组合在汇总表灰显，不进入任何曲线；全部为 fail 时仍产出报告，以空态提示"无可用结果"；
- 线序按 `batch_size` 升序，颜色按 `model_abbr`/`dataset_abbr` 固定映射，多规格并排时色彩稳定可对照。

**安全与口径一致性**

- **同源同口径**：HTML 与 CSV 复用同一份 rows、同一套公式与单位（tok/s、ms），数值逐单元格一致（测试项 I09 同表校验）；
- **脱敏**：不写 api\_key、endpoint 与权重路径等敏感/内部信息（与 4.5.1 同规则）；
- **模板转义**：Jinja2 `autoescape=True`，abbr 与参数值转义后输出，避免外部配置文本造成自渲染 XSS；CSV 公式注入转义（4.9.3）仅作用于 CSV 文本列，HTML 表格靠转义不加前缀。

**实现落点**

```python
# summarizers/perf_batch.py（新增）
def render_batch_perf_report(rows: List[dict], manifest: dict,
                             warnings: List[str], out_dir: Path) -> Optional[Path]:
    """rows（与 CSV 同源）+ manifest + 运行期告警 → batch_perf_report.html。
    - 模板：templates/batch_perf_report.html.j2（Jinja2，autoescape=True）
    - 图表：plotly Figure 逐图 to_html(full_html=False, include_plotlyjs=False) 片段嵌入，
      首图引 CDN（模块常量）
    - 分组：按 (stream, ttft_valid, use_timestamp, request_size, prefix_len) 分图，
      非流式组不画 TTFT/TPOT，fail 行不参与绘图
    - 异常：jinja2/plotly 缺失或渲染失败 → logger.warning 并返回 None（不影响 CSV 与退出码）
    """
```

> 报告为**可选增强**：`aggregate_batch_perf` 先落 CSV 再渲染 HTML，HTML 失败不改变 CSV 结果与命令退出码。跨多次运行的**对比报告**不在本期范围（见 4.10.4 T+3\~4）。

#### 4.5.4 数据流图

```mermaid
flowchart LR
    A["CLI 列表参数"] -->|解析+逐元素校验+长度1归一| B["config_manager<br/>单值覆盖(已有)"]
    B -->|深拷贝模型+abbr后缀| C["N 份模型副本 + N 份数据集副本<br/>仅 reader_cfg.test_range 不同"]
    C --> D[("combos_manifest.json<br/>参数快照")]
    C --> E["Partitioner combinations 配对展开"]
    E -->|max_num_workers 缺省 1| F["LocalRunner 串行调度"]
    F --> G[("performances/*.json<br/>每组合独立")]
    F --> H["TasksMonitor<br/>终端表格/状态文件"]
    G --> I["BatchPerfSummarizer"]
    D -->|参数列| I
    I --> J[("batch_perf_summary.csv")]
    I --> K[("batch_perf_report.html")]
```

数据在模块间只经两个落盘文件衔接（manifest 进，CSV/HTML 出），组合展开与结果聚合完全解耦——任一组合结果缺失不影响其他行（fail 标记），重跑补齐后重新聚合即可。HTML 与 CSV 同源同批写出，仅作可读性增强，缺失或渲染失败不回写 CSV。

### 4.6 关键流程（文档质量 d）

#### 4.6.1 端到端时序

```mermaid
sequenceDiagram
    participant U as 用户/CI
    participant AP as argument_parser
    participant CM as config_manager
    participant SE as expand_sweep(新增)
    participant PT as Partitioner
    participant R as LocalRunner
    participant TM as TasksMonitor
    participant PV as PerfViz+批量汇总(新增)

    U->>AP: --batch-size 1 8 16 --num-prompts 1 8 16 --request-count 64 --mode perf
    AP->>AP: 列表解析, 逐元素范围校验, 长度 1 归一为 int
    AP->>CM: cli_args
    CM->>CM: 加载 --models/--datasets 配置
    CM->>CM: 单值覆盖(已有路径)
    CM->>SE: 展开(列表长度>1 触发；单值时仅做字段覆盖)
    SE->>SE: validate_config_fields 执行 V01~V10(与是否展开无关)
    SE->>SE: validate_pairing 一一对应配对/个数不一致报错 + 并发窗口跑不满告警(不阻断)
    SE-->>CM: N份模型副本 + N份数据集副本 + combinations + manifest + sweep_cooldown_s
    CM->>CM: 多组合 & max_num_workers>1 & mode=perf → WARNING（不修改配置）
    CM->>PT: 配置
    PT->>PT: combinations 配对展开(既有机制)
    PT->>R: 任务列表
    loop 每个组合任务(串行)
        R->>TM: running
        opt 第 2 个任务起且存在 sweep_cooldown_s
            R->>R: sleep(sweep_cooldown_s) 任务间冷却
        end
        R->>R: warmup(--num-warmups) → 正式测量
        alt 任务异常
            R->>TM: error 记录(不中断)
        else 正常
            R->>TM: finished
        end
    end
    R->>PV: 全部任务结束
    PV->>PV: 逐任务指标落盘 + 检测manifest→聚合 CSV→同源渲染 HTML
    PV-->>U: batch_perf_summary.csv + batch_perf_report.html 路径 + 各组合状态表
```

#### 4.6.2 组合任务状态机

```mermaid
stateDiagram-v2
    [*] --> pending: 展开完成,写入manifest
    pending --> running: runner 串行调度
    running --> success: 指标落盘performances
    running --> failed: 推理异常/服务不可达
    success --> [*]: 状态表绿色/CSV行 success
    failed --> [*]: 状态表红色/CSV行 fail
```

状态由 TasksMonitor 承载（复用），终态在收尾状态表与 CSV 两处对齐呈现——满足"所有任务执行结束后明确展示每组成功/失败/异常"。

### 4.7 性能设计（A.d）

| 关注点          | 分析                                                                | 设计                                       |
| ------------ | ----------------------------------------------------------------- | ---------------------------------------- |
| 展开开销         | 深拷贝 N 份模型配置 + N 份数据集副本（差异仅 `test_range`），N≤100 时 < 1s 量级（dict 拷贝） | 不优化；测试项 P01 设阈值看门                        |
| 串行总时长        | N 个任务串行是**数据保真**的必要代价（并行压测互相污染）；另有 (N-1)×`sweep_cooldown_s`（默认 5s）的任务间冷却开销 | 接受；`--max-num-workers` 缺省 1 即串行，显式提高时仅告警；冷却仅在串行且多组合时生效 |
| manifest 原子性 | 展开中途崩溃产生残缺 manifest 会误导聚合                                         | 临时文件 + rename 原子写                        |
| 汇总开销         | 逐 JSON 读取聚合，N≤100 时 < 5s                                          | 不优化；P02 阈值看门                             |
| 报告渲染开销       | Jinja2 渲染 + N 个 plotly 图，N≤100 时 < 3s、单文件 < 5MB（CDN 不内联 JS）      | 不优化；P08 阈值看门；渲染失败降级为无报告，不拖累 CSV            |
| 内存           | 模型/数据集副本均为 KB 级 dict × N                                          | 忽略不计                                     |

### 4.8 易用性设计（B）

1. **命令演进符合直觉**：`--batch-size 16` → `--batch-size 1 8 16`，用户从单值到列表零学习成本；
2. **错误信息可操作**：所有校验错误给出下一步动作，例如两侧取值个数不一致时报错文案为 *"batch-size 取值个数(3)与 num-prompts 取值个数(2)不一致：请为每个 batch-size 提供一个 num-prompts（一一对应）"*；并发窗口大于生效请求数时改为告警文案 *"batch\_size=16 大于生效请求数 8：并发窗口无法跑满，实际并发不会超过 8，建议 num\_prompts/request\_count 不小于 batch\_size，本次继续执行"*，告警不阻断；
3. **默认值即最佳实践**：`--max-num-workers` 缺省 1，多组合天然串行，无需用户知道"并行会污染数据"这个坑；仅在 perf 模式下多任务并行时于告警里解释原因；
4. **结果自解释**：manifest 使结果目录脱离当次命令上下文仍可解读；CSV 列含全部参数维度，无需回查日志；HTML 报告把"并发-吞吐/延迟"曲线、最佳配置与逐组合明细直接呈现，无需再开 Notebook 画图（可直接作为交付/评审附件）；
5. **单值零破坏**：老命令、老脚本、老 CI 调用一字不改照常工作；新增的"并发窗口跑不满"检查只告警不阻断，不会因新增校验让既有脚本失败。

### 4.9 DFX 设计（C）

#### 4.9.1 可观测性

**日志**（复用 ais\_bench 既有 logger 格式：`时间戳 级别 模块 消息`，无结构化改造需求）：

| 事件                | 级别      | 示例内容                                                                                                                               |
| ----------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| 组合展开完成            | INFO    | `Sweep expanded: 7 combinations (7 batch_size)`                                                                                    |
| 并行风险提示（仅 perf 模式） | WARNING | `Multiple combinations detected with max_num_workers=8: perf data may be polluted, use --max-num-workers 1 for valid measurements` |
| 并发窗口跑不满告警      | WARNING | `batch_size=16 > effective requests 8: concurrency window cannot be saturated, continuing`                                        |
| manifest 落盘       | INFO    | `Combos manifest written: <path>`                                                                                                  |
| 单组合失败             | ERROR   | 复用 LocalRunner 既有错误日志（含异常栈与日志文件指引）                                                                                                 |
| 汇总完成              | INFO    | `Batch perf summary: <csv_path> (7 rows, 0 fail)`                                                                                  |
| HTML 报告生成         | INFO    | `Batch perf report: <html_path> (7 combos, 3 comparable groups)`                                                                   |
| HTML 报告跳过         | INFO    | `Batch perf report skipped: single combination`（或 manifest 缺失）                                                                    |
| HTML 报告失败         | WARNING | `Batch perf report failed, CSV unaffected: jinja2/plotly unavailable`                                                              |

**脱敏**：api\_key 不写入 manifest、不打印日志、不进 CSV/HTML 报告（manifest 设计已排除敏感字段，见 4.5.1；报告与 CSV 均只含 abbr/参数/指标，不含 endpoint、api\_key 与权重路径）。

**Metrics**：batch\_perf\_summary.csv 即指标产物（工具型短生命周期进程，无常驻监控面，不接 Prometheus）；CSV 可被 CI 直接解析，是事实上的指标导出接口；HTML 报告仅为人读视图（与 CSV 同源，不构成第二个数据源）。

**Tracing**：**不涉及**。原因：单进程 CLI 工具，无跨服务调用链路；引入 OpenTelemetry 的成本与收益不成比例。若未来 ais\_bench 演进为调度服务再立项。

#### 4.9.2 可维护性

- **部署**：随 ais\_bench 主干 pip 包发布，无独立部署单元；升级 = `pip install -U`，回滚 = 安装旧版本 wheel。**滚动升级/回滚方案不涉及**——原因：无常驻服务进程，无多实例滚动概念；
- **健康检查**：**不适用**——原因：CLI 工具无常驻服务可供探活。等价机制：既有 perf 链路的任务级异常捕获与本文的状态表/fail 标记，使命令退出码（全部成功 0 / 有失败非 0）成为 CI 可依赖的"健康信号"；
- **运维手册**：使用说明进入 ais\_bench readthedocs（extended\_benchmark/performance 章节），含命令样例、错误排查表、无人值守配方（nohup/tmux）。

#### 4.9.3 安全性（ICSL 合规）

| 维度       | 结论         | 说明                                                               |
| -------- | ---------- | ---------------------------------------------------------------- |
| 认证/授权    | **不涉及**    | 本地单用户 CLI 工具，无多用户访问界面；对远端服务的鉴权凭据由既有 `api_key` 机制承载               |
| 数据加密（传输） | 不涉及新设计     | HTTPS 由用户经 `--url` 自行配置；工具不引入新传输通道                               |
| 数据加密（存储） | 不涉及        | 产物为测试指标 JSON/CSV/HTML，非敏感数据，无加密需求                               |
| SQL 注入   | **不涉及**    | 无 SQL 数据库；产物为文件型 JSON/CSV/HTML                                   |
| XSS      | **涉及，已防御** | HTML 报告为本地静态文件、无服务端与用户会话；模板 `autoescape=True`，abbr/参数值全部转义后再写入，配置里的文本无法注入脚本 |
| CSV 公式注入 | **涉及，已防御** | 汇总器对以 `=` `+` `-` `@` 开头的**文本型**单元格前置 `'` 转义（abbr/参数值可能进入 Excel 被解析为公式）；HTML 单元格依赖 `autoescape` 转义即可，**不加** `'` 前缀（避免污染展示值） |
| 敏感信息泄露   | **涉及，已设计** | api\_key 不入 manifest/日志/CSV/HTML；报告与 CSV 不含 endpoint 与权重路径（见 4.9.1、4.5.3） |
| 审计       | **涉及，已设计** | combos\_manifest.json（时间戳 + 全参数快照 + 版本号）即每次批量测试的审计记录             |

**ICSL 送检说明**：本需求为研发内部测试工具能力增强，不直接对外交付、不采集个人数据、不新增网络监听面，**不属于 ICSL 送检范围**。若宿主产品（ais\_bench 发行包）整体送检，上述脱敏与注入防御设计已满足安全基线要求，无新增攻击面（纯客户端文件读写）。

### 4.10 方案扩展性（D）

#### 4.10.1 约束与假设

| # | 约束/假设                                               | 若假设变化的应对                                                                                                                              |
| - | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| 1 | "轮数=组合数"（需求方澄清）                                     | 若未来需要"整组重复 N 次取平均"：组合间本就独立，外层多次调用同一命令即可；如需内建，在展开层加 repeats 维度，manifest/CSV 增加 run 序号列，聚合器已按行聚合天然支持                                    |
| 2 | perf 场景为主，精度批量暂不实现                                  | 汇总器接口与 manifest 不绑定 perf 指标字段；精度模式复用 manifest + 换聚合函数即可                                                                               |
| 3 | 服务端容量/就绪性由部署方保证                                     | 工具侧以 success\_rate/延迟分位暴露过载；服务端探活预检列入未来规划                                                                                             |
| 4 | tokenid 反解码重分词会带来约 ~5.4% 的输入 token 膨胀，工具侧不做长度预检 | 实际超限由服务端报错暴露；膨胀率与 tokenizer 相关，不在工具侧硬编码折算 |
| 5 | 参数 1:1 对应配置字段（需求约束：不引入配置外的新参数）                      | 新增参数仅覆盖已存在的配置字段（模型 `abbr`/`stream`/`use_timestamp`；数据集 `abbr`/`RequestCount`/`RequestSize`/`PrefixLen`/`StringConfig.Input`/`StringConfig.Output`）；若未来配置新增可测参数，按同一规则补同名 CLI 参数，展开机制无需变动        |

#### 4.10.2 设计模式

- **配对一一对应**：`--batch-size` 与 `--num-prompts` 按位置严格一一对应，规则唯一，直接内置于 `validate_pairing`；未来若需更灵活的编排（如 yaml 显式 pairs、随机采样），可在此函数内扩展，不影响展开主流程；
- **配置驱动**：展开逻辑的输入是 cli\_args 字典，未来 sweep.yaml 编排文件可经同一入口喂入（见未来规划），展开/配对/manifest 代码零改动；
- **快照不可变**：manifest 一次写入不再修改（追加型状态走 TasksMonitor 既有文件），聚合器永远读一致快照，避免读写竞争。

#### 4.10.3 兼容性承诺

- **向前兼容（旧命令跑新版本）**：
  1. 单值 = 长度 1 列表，行为逐字节等价（含配置文件模式组合使用的场景）——测试项 I01 用 performances JSON diff 验证；
  2. 新增的"并发窗口跑不满"检查只输出 WARNING、不阻断执行：既有脚本显式传入 `batch_size` 大于请求数的组合（如 `--batch-size 8 --num-prompts 4`）仍照常运行，不会被新增校验拒绝；
  3. 既有参数（`--batch-size` 等）只扩展 nargs，不删除、不重命名、不改默认值；新增参数（`--model-abbr`/`--dataset-abbr`/`--stream`/`--use-timestamp`/`--request-count`/`--tokenid-config-request-size`/`--tokenid-config-prefix-len`/`--string-config-input`/`--string-config-output`）均有同名配置字段，未传时行为与改造前完全一致；
  4. manifest、CSV 与 HTML 报告均为**新增**产物文件，不改变任何既有文件路径与格式。
- **向后兼容（新命令跑旧版本）**：**不承诺**。原因：CLI 工具天然整版本部署（无客户端/服务端分离），不存在"新客户端调旧服务"的部署形态；
- **数据格式版本管理**：manifest 携带 `schema_version` 与 `ais_bench_version`，聚合器按 schema\_version 分支解析，未来字段演进保证旧 manifest 可读。

#### 4.10.4 未来规划（一年演进路线）

| 阶段        | 方向                                     | 说明                                                                                                                                         |
| --------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| T+1 季度    | `--seed` 随机种子、APC 服务端预检、精度模式批量汇总       | seed 入口需新增参数或复用现有（评估后定）；APC 预检针对服务端前缀缓存开/关未显式声明导致的口径歧义；                                      |
| T+2 季度    | sweep.yaml 外层编排、warmup 无栅栏共槽优化         | 多输入规格+多模型+服务端模式切换（如缓存开/关重建容器）的一键矩阵，经 config\_manager 同一入口喂入（4.10.2 配置驱动铺垫）； |
| T+3\~4 季度 | CI 集成、跨运行对比报告、PerfViz 可视化打通、SLA 自动调优 | CSV 即导出接口；单次运行的 HTML 报告本期已具备（4.5.3），后续扩展为**多次运行横向对比**（复用同一模板与同源 rows，仅增加 run 维度）；                                                |

***

## 5. 测试方案

### 5.1 测试策略总览

四层设计：单测（展开/配对/校验/聚合/报告纯函数）→ 不变量（等价性与隔离性）→ 异常边界 → 端到端（真实服务 + 无人值守 + 对标）。单测进 `tests/UT/cli/`（展开、配对、校验）与 `tests/UT/summarizers/`（聚合、HTML 渲染与降级），端到端对部署在 NPU 上的真实 vLLM 服务执行。

### 5.2 正常场景

| 用例                        | 内容                                                                                                                                       | 预期                                                                                |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| N01 单组合回归                 | `--batch-size 16 --num-prompts 64`（单值）                                                                                                   | 与改造前 performances JSON 逐字段一致（除时间戳）；无 manifest/CSV/HTML 产物                              |
| N02 三组合并发扫描（验收核心）         | `--batch-size 1 8 16 --num-prompts 1 8 16 --request-count 64`                                                                            | 3 任务、3 份独立结果、manifest 3 条、CSV 3 行 ok；每组合 num\_prompts 分别为 1/8/16                  |
| N03 请求数逐档指定             | `--batch-size 1 8 16 --num-prompts 16 32 64 --request-count 64`                                                                                | 3 组合，生效请求数分别为 16/32/64，各档并发窗口分别为 1/8/16（均小于生效请求数，无告警），继续执行；manifest 各记 batch_size=1/8/16、num_prompts=16/32/64                    |
| N04 单数据集 + 多档并发 + 数据集字段单值 | `--datasets synthetic_tokenid --batch-size 1 8 16 --request-count 64 --tokenid-config-request-size 8192 --tokenid-config-prefix-len 6554` | 3 任务（仅 1 份数据集配置、参数全部单值，内部副本仅 test\_range 不同），abbr 互不冲突；performances 目录 3 份结果不互相覆盖 |
| N05 无人值守全流程               | nohup 后台跑 N02 全矩阵 + 运行中主动断开 SSH 验证                                                                                                                | 状态文件持续更新；重连后进程仍在；结束后 CSV/manifest/HTML 完整                                                      |
| N06 tmux 交互               | tmux 内跑 N02                                                                                                                              | TasksMonitor 表逐组合呈现 3 行，终态明确                                                      |
| N07 manifest 完整性          | N04 后检查 manifest                                                                                                                         | 每条含全部参数维度；无 api\_key 字段                                                           |
| N08 汇总与报告正确性              | N02 后核对 CSV 与 HTML 报告                                                                                                                       | 每行数值与对应 performances JSON 一致；行序按 batch\_size；`batch_perf_report.html` 与 CSV 同目录、单文件可双击打开，概览表数值与 CSV 逐单元格一致，曲线点数 == ok 行数，无 api\_key 字符串；以 `=`/`+`/`-`/`@` 开头的 abbr 在 CSV 中被前置 `'`、HTML 中不加前缀 |
| N09 模型字段广播                | `--model-abbr qwen3.8 --stream --no-use-timestamp --path ... --max-out-len 1024 --generation-kwargs '{"ignore_eos":true}'` + 3 档并发       | 每个模型副本均生效；manifest.model\_config 记录 abbr/stream/use\_timestamp/max\_out\_len（path 为内部信息，不入快照，见 4.5.1） |
| N10 输入规格单值                | `--tokenid-config-request-size 16384 --tokenid-config-prefix-len 13107` + `--batch-size 8 16`                                              | 2 组合；RequestSize=16384、PrefixLen=13107（整数 token 数，非比例），各组合相同；abbr 只含 `-bs`                 |
| N11 参数全开                  | `--batch-size 8 16 --num-prompts 8 16 --request-count 128 --tokenid-config-request-size 8192 --tokenid-config-prefix-len 6554`            | 2 组合；num\_prompts 分别为 8/16，request\_count 恒为 128；参数写入与 manifest 一致                |

### 5.3 异常与边界场景

| 用例           | 内容                                                                                                                                       | 预期                                                                       |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| E01 列表长度不等   | `--batch-size 1 8 16 --num-prompts 1 8`                                                                                                  | 启动前 V01 报错，文案含两侧长度与修复建议；不产生任何任务                                          |
| E02 元素越界     | `--batch-size 0 8` / `--num-prompts 0 8` / `--request-count 0` / `--tokenid-config-request-size -1` / `--tokenid-config-prefix-len -1` | 逐元素校验报错，指明第几个值非法（数据集侧参数为单值，直接报出非法值）                                      |
| E03 单组合失败隔离  | 3 组合中第 2 组指向坏 URL（`--url` 覆盖为不可达地址）                                                                                                      | 第 2 组 failed，1/3 组照常 success；收尾状态表如实标注；CSV 第 2 组 Task Status=fail；进程退出码非 0        |
| E04 服务端全程不可达 | `--url` 全部不可达                                                                                                                            | 全部组合 failed、各自有 error 记录与日志；进程正常收尾不挂死                                    |
| E05 结果缺失聚合   | 手工删除一份 performances JSON 后执行 `--reuse latest`（perf 模式走 perf_viz，仅重新聚合）                                                                                                           | 对应行 Task Status=fail，其余行正常，聚合不抛异常                                                 |
| E06 大组合数     | `--batch-size` 50 个档位展开                                                                                                                  | 展开 < 1s；manifest/CSV 行数正确                                                |
| E07 中断后补跑    | 全矩阵中途 kill，缩小列表只补缺失组合                                                                                                                    | 已有结果不被覆盖（abbr 隔离）；补跑组合结果独立落盘                                             |
| E08 空/单元素列表  | `--batch-size 16`（长度 1）                                                                                                                  | 等价单值路径，无展开副作用                                                            |
| E09 空 path   | 模型 `path=""` + tokenid 数据集 + 多档并发                                                                                                        | 启动前 V04 报错（提示配置 path 或传 `--path`），不产生任务                                  |
| E10 输入规格非法   | `--tokenid-config-request-size 1024 --tokenid-config-prefix-len 2000` / `--tokenid-config-request-size 0`                                | 前者启动前 V05 报错（PrefixLen > RequestSize）；后者 V02 报错（RequestSize ≥ 1）；均指明数据集 abbr 与字段                                                |
| E11 非流式组合    | `--no-stream`（或模型配置 `stream=False`）+ `--mode perf`                                                                                       | 启动前 WARNING；CSV 的 stream=false、TTFT/TPOT 列留空，HTML 报告中该组不渲染 TTFT/TPOT 图、单元格显示 `—`；总延迟/吞吐正常输出                  |
| E12 abbr 冲突  | `--models a b`（两个 `abbr` 相同的模型配置）+ `--model-abbr same` + 多档并发                                                                            | 启动前 V03 报错，列出冲突名与来源文件                                                    |
| E14 多数据集     | `--datasets a b --batch-size 8 16 --tokenid-config-request-size 8192`                                                                    | 启动前 V07 报错，提示多组合展开只支持一个随机合成数据集（多个会被合并，结果不可区分）；单档 `--batch-size 8` 不拦截            |
| E15 PrefixLen 取值边界   | `--tokenid-config-prefix-len 0` / `6554` / `0.8` / `-1`                                                                                 | 0=无前缀；6554=绝对 token 数；`0.8`（小数/比例写法）→ V08 报错并提示改用整数 token 数；`-1` → V02 报错（`0 ≤ PrefixLen ≤ RequestSize`） |
| E16 并发窗口跑不满 | `--batch-size 16 --num-prompts 8 --request-count 64`；`--batch-size 8 16 --num-prompts 10 8 --request-count 64`                                                                | 启动前 V01 WARNING（16>8、16>8，并发窗口大于生效请求数，提示 `--num-prompts`/`--request-count` 不小于 `--batch-size`）；继续执行，manifest 照常记录 2 条组合 |
| E17 报告渲染降级 | 卸载/隐藏 jinja2 或 plotly（或用桩模块抛异常）后跑 N02                                                                                                 | `Batch perf report failed, CSV unaffected` WARNING；CSV 正常完整、退出码与无报告时一致；进程不因报告失败中断                                     |
| E18 报告部分与全缺失 | 手工删除一份 performances JSON 后执行 `--reuse latest` 重新聚合；再删除全部后重复                                                                                                | 部分缺失：对应行灰显 fail 且不进曲线，其余点正常；全缺失：CSV 全 fail、HTML 仍生成并显示"无可用结果"空态，不抛异常                                     |

### 5.4 多参数组合与不变量测试

| 用例                  | 不变量                                                                                  | 验证方法                                             |
| ------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------ |
| I01 单值等价            | 改造前后任意单值命令产物一致                                                                       | 同配置分别用新旧代码跑，performances JSON diff（剔除时间戳）        |
| I02 abbr 唯一性        | 任意两组合的 model\_abbr/dataset\_abbr 不冲突                                                 | N04 场景断言 performances 目录无覆盖（文件数 == 任务数）          |
| I03 串行时序            | 多组合任务执行时间区间互不重叠                                                                      | 日志时间戳区间断言（任务 i 结束时间 ≤ 任务 i+1 开始时间）               |
| I04 manifest-结果一一对应 | manifest 每条 combo 都有（且仅有）一份结果文件                                                      | 遍历比对                                             |
| I05 CSV 数值一致性       | CSV 每行数值 == 对应 JSON 原值                                                               | 逐单元格断言（无聚合加工的字段必须原样）                             |
| I06 配对穷举            | 一一对应配对/个数不一致报错/并发窗口跑不满告警对并发档两侧（`--batch-size`/`--num-prompts`）{列表, 标量} 的全组合                  | 单测参数化穷举 4 种输入形态（两侧各 列表/标量）：双列表等长配对成功、一侧列表一侧标量报错、双列表不等长报错；窗口跑不满样本（16/8、16/4）断言返回 WARNING 且继续 |
| I07 abbr 幂等         | 重复展开或 `--reuse` 补跑不产生 `-bs1-bs1` 类叠加后缀                                               | 对同一输入连续调用展开函数两次，产物 abbr 集合相等                     |
| I08 字段快照一致性         | manifest 记录的 stream/use\_timestamp/RequestSize/PrefixLen/request\_count == 运行目录 dump 配置中的实际生效值 | 展开后读取 `outputs/<ts>/configs/*.py` 逐字段比对          |
| I09 报告与 CSV 同源       | HTML 汇总表数值 == CSV 同列数值；曲线点数 == ok 行数；不可比组合不会被连成同一条线                    | 解析 HTML 内嵌数据与 CSV 逐单元格比对；按分组键断言每条曲线的点集来源           |

### 5.5 性能、兼容性与周边协作测试

| 用例               | 内容                                          | 预期                                                                       |
| ---------------- | ------------------------------------------- | ------------------------------------------------------------------------ |
| P01 展开性能         | 100 组合深拷贝展开                                 | < 1s                                                                     |
| P02 聚合性能         | 100 份 performances JSON 聚合                  | < 5s                                                                     |
| P03 真实服务端到端      | 对 NPU vLLM（Qwen3.8-27B-w8a8, TP=2）跑 3 组合全链路 | 指标量级符合已有基线（如 8k 输入并发 16 吞吐 \~190 tok/s 量级）；高并发档过载形态（TTFT 尖刺）能在 CSV 分位列识别 |
| P04 Python 版本兼容  | 支持矩阵内 Python 版本（3.10/3.11/3.12，`setup.py` 要求 `>=3.10.0`）   | 单测与冒烟全过                                         |
| P05 无人值守协作       | nohup / tmux 两形态                            | 非终端模式状态文件输出；tmux 交互表正常；SSH 断开不影响                                         |
| P06 配置文件模式       | `ais_bench <cfg.py> --mode all`（既有用法）       | 不经过展开逻辑，行为与改造前一致（I01 的配置文件版）                                             |
| P07 任务间冷却        | 3 组合全链路，断言日志时间戳                             | 相邻任务开始时间间隔 ≥ 5s（默认冷却）；且满足 I03 串行不重叠             |
| P08 报告渲染性能       | 100 组合结果渲染 HTML 报告                       | < 3s；单文件 < 5MB（图表走 CDN，不内联 plotly.js）                                   |

### 5.6 不涉及的测试维度及原因

| 维度         | 原因                                      |
| ---------- | --------------------------------------- |
| GUI 自动化测试  | 无 GUI（范围界定见 1.3）                        |
| 多租户/并发安全测试 | 单用户本地工具，无共享状态与竞争面                       |
| 长稳（7×24）测试 | 单次批量运行为小时级有限生命周期，无常驻进程                  |
| 安全渗透测试     | 无新增网络面与鉴权面（见 4.9.3）；CSV 注入与脱敏已列入 E/N 用例 |

***

## 6. 验收标准映射

| 验收项                | 设计覆盖                                                                 | 关键测试                      |
| ------------------ | -------------------------------------------------------------------- | ------------------------- |
| 1.(1) 不改配置文件完成组合配置 | 4.2.1（并发/请求数/输出/warmup/请求参数全 CLI 化；轮数=--batch-size 长度）               | N02/N03                   |
| 1.(1) 配置字段覆盖关系明确   | 4.2.1（逐字段改造分析）+ 4.2.3（V01\~V10 启动前校验 + manifest 快照；并发窗口与请求数的匹配由 V01 检查，窗口跑不满仅告警不阻断） | N09\~N11/E09\~E16/I07/I08 |
| 1.(2) 一键启动全部任务     | 4.6.1（单命令展开→串行执行→汇总）                                                 | N02                       |
| 2. ≥3 组合自动执行       | 4.4（列表无上限，轮数=组合数）                                                    | N02/N04/E06               |
| 3.(1) 单任务异常不影响其他   | 4.6.2 + LocalRunner 失败隔离                                             | E03/E04                   |
| 3.(2) 明确展示各组状态     | 4.6.2（TasksMonitor 双模式 + 收尾状态表 + CSV Task Status 列）                       | N06/E03                   |
| 4.(1) 独立结果与参数      | 4.5.1/4.5.2（abbr 隔离 + manifest 快照）                                   | N04/N07/I02/I04           |
| 4.(2) 统一查看状态与结果    | 4.5.2（batch\_perf\_summary.csv）+ 4.5.3（batch\_perf\_report.html 曲线/最佳配置/逐组合明细） | N08/I05/I09               |
| 4. 无人值守            | 4.8/4.9.2（nohup/tmux 适配 + 退出码信号）                                     | N05/P04                   |

***

## 7. 实施计划

| 阶段 | 内容                                                                                                                                                                                                              | 交付验证                                              |
| -- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 1  | `--batch-size`/`--num-prompts` 列表化（长度 1 归一为 int）+ 一一对应配对 + 模型/数据集副本构建 + 并发窗口跑不满告警 + 多组合并行告警 + LocalRunner 任务间冷却钩子（`sweep_cooldown_s`）                                                                                                                          | N02/N03/E08/E16/I01/I03/P07 通过                                    |
| 2  | 新增单值 `--request-count`/`--tokenid-config-request-size`/`--tokenid-config-prefix-len` + 字段校验 V01\~V10 + `--model-abbr`/`--dataset-abbr`/`--stream`/`--use-timestamp` 覆盖 + abbr 幂等/唯一 + model\_path 派生 + manifest | E01/E02/E09\~E15/I01/I06/I07/I08 通过；覆盖结果与手改配置文件一致 |
| 3  | BatchPerfSummarizer 自动聚合 CSV + 同源渲染 HTML 性能报告（Jinja2 + plotly，失败降级）                                                                                                                                                                                        | N08/I05/I09/E05/E17/E18/P08 通过                    |
| 4  | 回归 + 文档（readthedocs 章节）                                                                                                                                                                                         | 第 5 章全量用例通过；P03 实测报告                          |
