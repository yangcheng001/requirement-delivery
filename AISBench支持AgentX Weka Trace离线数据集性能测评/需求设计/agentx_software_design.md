# AISBench 支持 AgentX Weka Trace 离线数据集性能测评

- 文档版本：V1.0
- 文档状态：目标设计稿；
- 适用模块：`ais_bench --mode agentx`
- 目标 Harness：`agentx-harness==1.0.13`

***

# 1. 需求背景

## 1.1 业务背景

AgentX 用于测量推理服务在 Agentic 负载下的性能。其 Weka Trace 不是扁平请求列表，而是包含以下特征的真实会话回放负载：

- 多轮会话及会话树 DAG；
- SPAWN/JOIN 等子代理拓扑；
- Trace 原始轮间时延；
- 前缀复用关系；
- warmup 与 profiling 两阶段调度；
- closed-loop trajectory/session-tree lane 并发语义。

AISBench 现有 perf 链路主要面向 `dataset → inferencer → request details → metric calculator` 的单轮或扁平请求模型。若将 AgentX Trace 展开成普通 Prompt，会破坏其核心负载特征，所得结果不能与 AgentX/InferenceX 结果直接比较。

因此，本需求不是新增一个普通数据集类型，而是在 AISBench 中增加一条**外部场景 Harness 适配链路**。

## 1.2 建设目标

- 用户无需修改 AISBench 源码即可安装并运行 AgentX。
- 用户可选择纯 CLI 或配置文件，二者语义一致。
- 非法参数在下载大语料或执行长任务之前被发现。
- AISBench 不改变正式 AgentX 的默认负载口径。
- 屏幕、日志、JSON、CSV 结果一致且可溯源。
- 失败、取消、结果无效时仍保留足够诊断证据。
- 正常 AgentX 功能不影响 AISBench 现有 infer/perf/viz 模式。


***

# 2. 当前现状

## 2.1 AgentX 现状

### 2.1.1 CLI 与 Scenario

`agentx` 是对内置 fork 版 AIPerf 的品牌化封装，当前最新的版本是 `1.0.13`。`profile` 子命令且未显式指定 scenario/config 时，入口自动补充：

```text
--scenario agentx
```

`agentx` preset 的关键默认值包括：

| 配置                       |     当前默认值 |
| ------------------------ | --------: |
| profiling duration       |    3600 秒 |
| 最短正式 duration            |     900 秒 |
| random seed              |        42 |
| 每 lane warmup 请求数        |        10 |
| trajectory start ratio   | 0.25～0.75 |
| streaming                |    `True` |
| use server token count   |    `True` |
| failed request threshold |      0.10 |
| stats interval           |      30 秒 |
| time slice               |       1 秒 |

Scenario 还要求 Agentic Replay、ignore EOS、保留 Trace delays、禁止输入截断、首轮 prefix cache-bust 及指标时间覆盖率等约束。

### 2.1.2 安装依赖

AgentX 源项目要求 Python `>=3.11,<3.14`。发行构建会将 distribution 改为 `agentx-harness`、入口改为 `agentx`，但 wheel 内仍包含顶层 Python package `aiperf`。

与 AISBench 当前依赖存在直接冲突：

| 依赖       | AgentX 发行包       | AISBench 当前锁定              |
| -------- | ---------------- | -------------------------- |
| datasets | 发行构建要求 `>=4.7.0` | `>=2.12.0,<=3.6.0`         |
| Pillow   | `~=12.3.0`       | `==11.2.1`                 |
| numpy    | `>=1.26.4,<3`    | `<2.0.0`                   |
| pyarrow  | `>=18`           | `<26.0.0`，并与 datasets 联合约束 |

因此：

- 不能与 AISBench 主环境直接混装；
- 不能与上游 PyPI `aiperf` 安装在同一环境；
- 不能通过安装顺序或放宽 AISBench 锁定来规避。

### 2.1.3 原始产物

AgentX 单次运行默认生成以下产物：

| 文件                                        | 内容                        |
| ----------------------------------------- | ------------------------- |
| `profile_export_aiperf.json`              | 结果汇总 json                 |
| `profile_export_aiperf.csv`               | 结果汇总 csv                  |
| `profile_export.jsonl`                    | 请求级 records               |
| `profile_export_console.txt`              | 控制台结果文本  txt                 |
| `profile_export_aiperf_timeslices.json`   | 按时间片聚合的指标 JSON            |
| `profile_export_aiperf_timeslices.csv`    | 按时间片聚合的指标 csv             |
| `server_metrics_export.json`              | 服务端指标采集结果  json            |
| `server_metrics_export.csv`               | 服务端指标采集结果 csv            |
| `logs/aiperf.log`                         | Harness 运行日志              |

原始 payload、GPU telemetry 等产物仅在显式开启对应采集项时生成。

Summary JSON 当前 `schema_version=1.4`，指标作为顶层动态字段存在。典型指标块为：

```json
{
  "unit": "ms",
  "avg": 123.0,
  "min": 10.0,
  "max": 500.0,
  "std": 30.0,
  "p50": 120.0,
  "p90": 200.0,
  "p99": 400.0,
  "count": 100
}
```

### 2.1.4 返回码与有效性

以下维度必须独立判断：

| 场景                    | 返回码 | 产物          | submission                   |
| --------------------- | ----: | ----------- | ---------------------------- |
| 正常完成且校验通过             |     0 | 完整          | 可为 true                      |
| unsafe override 后完成   |     0 | 完整          | false                        |
| context overflow 超过阈值 |     0 | 完整          | false                        |
| 第一次 Ctrl+C 后完成清理和导出   | 可能为 0 | partial     | false，且 `was_cancelled=True` |
| 请求失败率超过阈值             |    非零 | 可能为 partial | 无有效正式结果                      |
| 首条 warmup 请求失败        |    非零 | 常无正式摘要      | 无有效正式结果                      |
| coverage 不达标          |    非零 | 可尽力导出       | false                        |

所以，AISBench 不得仅以返回码判断结果是否有效，也不得因返回码非零而删除全部 partial artifacts。

## 2.2 原始 AISBench 与本需求目标的差距

以未接入 AgentX 的原始 AISBench 为现状基线，需要补齐的能力如下：

| 领域    | 原始 AISBench 现状                                               | 本需求目标                               |
| ----- | ------------------------------------------------------------ | ----------------------------------- |
| 运行模式  | 无 `agentx` 工作流                                    | 新增 AgentX 执行与运行末尾汇总链路                 |
| CLI   | 无 AgentX 参数及其并发、Tokenizer、数据集语义                              | 复用通用参数并补充 AgentX 专用参数，统一 CLI/配置优先级  |
| 配置模型  | 无 AgentX 模型、数据集和运行政策配置                                       | 建立规范化配置、适用性检查和跨字段校验                 |
| 负载执行  | 普通 inferencer 面向扁平请求，不能保持 Session Tree DAG 回放                | 通过独立 Harness 子进程执行原始 Agentic Replay |
| 安装环境  | 无 AgentX Harness 独立环境和入口管理                                   | 提供独立安装、版本检查及主环境隔离                   |
| 数据集   | 无 Weka full/256k 注册、revision、hash 和离线溯源契约                    | 建立公共/本地数据集解析和分级验证机制                 |
| 进程与日志 | 无 Harness 进程树、实时日志、取消和 partial artifacts 管理                  | 建立 run ID、进程监督、日志双写和异常回收            |
| 结果契约  | 普通 perf 结果不含 Harness 版本、submission、coverage、branch stats 等字段 | 新增 AgentX 运行事实判定 Schema，指标本体经 performances 直接透传 |
| 指标    | 无归一化交互性、effective/active、replay lag 等 AgentX 指标              | 上游指标零映射透传，宽表直接引用原始指标名          |
| 输出    | 普通 perf CSV/打屏不能直接表达 AgentX 运行状态和特有指标                        | 生成同源屏幕表格、摘要 JSON、摘要 CSV 和逐档位 manifest   |
| 测试    | 无 AgentX 参数、产物和真实 Harness 验收体系                               | 建立 UT、假 Harness IT、真实 smoke 和正式验收矩阵 |

***

# 3. 期望实现的功能内容

## 3.1 设计功能

本需求采用“宿主框架 + 外部负载执行器”的职责划分：

```text
AISBench CLI / 配置
        ↓
参数校验、数据集解析、版本检查
        ↓
启动 AgentX Harness 子进程
        ↓
读取 AgentX 结果数据
        ↓
生成 AISBench 摘要并打屏、落盘
```

具体分工：

1. 在 AISBench 中独立安装 AgentX 模块；
2. 通过 AISBench CLI 或配置文件传递参数，并建立明确的 AISBench ↔ AgentX 参数对应关系；
3. 由 AISBench 整合 AgentX 性能数据，以 AISBench 自有形式打屏、记录日志、保存 JSON 和 CSV；
4. 压测固定使用 `agentx-harness==1.0.13` 与 `agentx` scenario，运行环境独立于 AISBench 主环境（独立 Conda/venv 或预集成镜像）；
5. 单次 AISBench 运行按并发档位串行执行，每档独立 Harness 进程和全新输出目录；进程组回收、run ID、状态与日志契约由 AISBench 负责。

## 3.2 用户角色与主流程

### 3.2.1 安装者

1. 选择独立 Python 环境（推荐 Conda，也支持 venv）或预集成 `-agentx` 镜像；
2. Conda/venv 方式准备 Python 3.11～3.13 并安装 `requirements/agentx.txt`，镜像方式跳过安装；
3. 通过 `--agentx-python` 或 `AISBENCH_AGENTX_PYTHON` 显式提供 Harness Python 路径，镜像使用内置路径；
4. 执行版本自检，不修改 AISBench 主环境依赖。

### 3.2.2 测评执行者

1. 启动被测推理服务并确认模型、上下文和 prefix caching 配置；
2. 选择 CLI 或配置文件；
3. 指定 URL、model、path、batch-size 并发档位和数据集；
4. 执行 `--mode agentx`；
5. 查看实时日志和最终屏幕表格；
6. 获取逐档位 manifest、摘要 CSV 及上游原始产物。

## 3.3 功能需求列表

| 编号    | 功能       | 验收要点                                                           |
| ----- | -------- | -------------------------------------------------------------- |
| FR-01 | 独立安装     | AISBench 主环境的 datasets/Pillow/numpy/pyarrow 不被修改               |
| FR-02 | 环境预检     | Python、distribution、版本、入口、依赖冲突均有明确结果                           |
| FR-03 | 纯 CLI 运行 | 无配置文件可构造完整 AgentX 配置                                           |
| FR-04 | 配置文件运行   | 与 CLI 使用同一校验和命令生成器                                             |
| FR-05 | 参数映射     | `--batch-size`、`--path` 等映射符合第 4.5 节                           |
| FR-06 | 前置校验     | 在数据下载和 Harness 启动前报告全部可静态发现的问题                                 |
| FR-07 | 并发档位     | 支持一档或多档 batch-size；多档逐档串行执行，每档独立 Harness 进程和全新输出目录；每档为正整数且不得重复 |
| FR-08 | 正式口径保护   | benchmark 不允许覆盖 scenario、3600 秒、seed、warmup 和 Trace 约束         |
| FR-09 | 数据集管理    | full/256k、本地/公共来源、revision、hash 和验证方式可溯源                       |
| FR-10 | 子进程管理    | 日志实时保存；取消、异常和超时能回收进程树                                          |
| FR-11 | 原始产物保存   | 不覆盖旧结果，不读取其他 run 的 summary                                     |
| FR-12 | 指标透传     | 指标本体经 performances 零加工透传；判定结果记录状态、错误和有效性                     |
| FR-13 | 屏幕输出     | 核心指标、状态、单位清晰；缺失不伪造                                             |
| FR-14 | CSV 落盘   | 摘要宽表和逐档位 manifest 均可程序消费                                          |
| FR-15 | 日志落盘     | Harness 输出和适配器事件均保存，敏感信息脱敏                                     |
| FR-17 | dry-run  | 只输出校验结果和脱敏执行计划，不发请求、不启动 Harness                                |
| FR-19 | 错误诊断     | 配置、环境、执行、取消、解析和无效提交可区分                                         |
| FR-20 | 结果一致性    | 同一 manifest + summary 驱动屏幕、JSON 和 CSV                              |
| FR-21 | 显式解释器选择  | 通过 CLI、配置字段或环境变量提供 Harness Python 路径                           |
| FR-22 | 预集成镜像    | `-agentx` 镜像无需安装 Harness                |

## 3.4 CLI 使用示例

### 3.4.1 正式公共数据集运行

```bash
ais_bench --mode agentx \
  --url http://127.0.0.1:8000 \
  --model-name qwen3.8 \
  --path /mnt/weight/Qwen3.8-27B-w8a8 \
  --batch-size 8 \
  --agentx-python ~/miniconda3/envs/agentx113/bin/python \
  --agentx-dataset-variant full \
  --work-dir outputs/agentx
```

### 3.4.2 本地已校验语料运行

```bash
ais_bench --mode agentx \
  --url http://127.0.0.1:8000 \
  --model-name qwen3.8 \
  --path /mnt/weight/Qwen3.8-27B-w8a8 \
  --batch-size 8 \
  --agentx-python ~/miniconda3/envs/agentx113/bin/python \
  --agentx-dataset-variant full \
  --agentx-dataset-path /data/agentx/full
```

本地模式仍执行正式时长和严格 hash 校验，但 AgentX 1.0.13 会将未固定公共身份的 local Weka 输入判为不可提交。结果可用于内部回归，不得标记为官方榜单有效。

### 3.4.3 仅检查执行计划

```bash
ais_bench --mode agentx \
  --url http://127.0.0.1:8000 \
  --model-name qwen3.8 \
  --path /mnt/weight/Qwen3.8-27B-w8a8 \
  --batch-size 8 \
  --agentx-python ~/miniconda3/envs/agentx113/bin/python \
  --agentx-dataset-variant full \
  --dry-run
```

`dry-run` 不启动 Harness，不发送模型请求，不写正式指标结果。

## 3.5 配置文件示例

```python
models = [
    dict(
        abbr='qwen3_8',
        model='qwen3.8',
        url='http://127.0.0.1:8000',
        path='/mnt/weight/Qwen3.8-27B-w8a8',
        trust_remote_code=False,
        api_key=None,
    )
]

datasets = [
    dict(
        abbr='agentx-weka-full',
        args=dict(
            run_mode='benchmark',
            concurrency=8,
            variant='full',
            dataset_path=None,
            agentx_python='~/miniconda3/envs/agentx113/bin/python',
            env={},
            extra_args=None,
        ),
    )
]

summarizer = dict()
```

配置中的 `concurrency` 是 dataset args 的内部字段；CLI 统一使用 `--batch-size`，不再增加第二个并发参数。

***

# 4. 具体的设计方案

## 4.1 总体设计原则

1. **负载真实性优先：** 任何便利功能不得改变 AgentX Trace 和 preset 语义。
2. **单一配置事实源：** CLI/配置文件先归一化，再校验，再生成命令。
3. **单一结果事实源：** 原始 JSON 只由结果适配器解析一次，所有报告从 manifest 与 performances summary 生成。
4. **原始与派生分离：** 不覆盖 Harness 原始字段，不把 AISBench 派生值伪装成上游值。
5. **失败可见：** 不静默忽略不适用参数、版本不符、单位未知、结果缺失或 submission invalid。
6. **主环境零污染：** Harness 依赖仅存在于独立环境或子进程路径。
7. **最小侵入：** 复用 AISBench Worker/Task/Summarizer，不修改普通 perf 负载模型。

## 4.2 总体架构

```text
┌─────────────────────────────────────────────────────────────┐
│                       AISBench CLI                          │
│  --url --model-name --path --batch-size --agentx-*          │
└──────────────────────────────┬──────────────────────────────┘
                               │
                     或读取 Python 配置文件
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│              AgentXConfigNormalizer + Validator             │
│  参数合并 / 适用性检查 / benchmark-smoke 政策 / 数据政策    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                    AgentXRun / AgentXTask                   │
│  环境预检 → 数据解析 → run 目录 → 命令计划 → 进程监督       │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│          独立环境中的 agentx-harness==1.0.13 子进程          │
│  Weka Trace / DAG / warmup / profiling / 原始指标与日志     │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 AgentXResultAdapter v1.0.13                 │
│  schema 校验 / 指标保留 / 单位与状态 / provenance / 派生值  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│            Normalized AgentX Result（唯一事实源）           │
└───────────────┬──────────────────────┬──────────────────────┘
                │                      │
                ▼                      ▼
       AgentXSummarizer            原始产物归档
                │
      ┌─────────┼──────────┬─────────────┐
      ▼         ▼          ▼             ▼
    屏幕表格   摘要 JSON   摘要 CSV   逐档位 manifest
```

### 4.2.1 架构关系图

```mermaid
flowchart TB
    CLI[AISBench CLI / 配置文件] --> CFG[AgentXConfigNormalizer + Validator<br/>配置归一化与校验]
    CFG --> TASK[AgentXRun / AgentXTask<br/>环境预检·数据解析·命令生成·进程监督]
    TASK --> H[agentx-harness==1.0.13 子进程<br/>独立 Conda/venv 环境]
    H --> RAW[原始产物<br/>profile_export_aiperf.json/csv<br/>profile_export.jsonl · aiperf.log]
    RAW --> AD[AgentXResultAdapter v1.0.13<br/>schema 校验·有效性判定]
    AD --> MAN[manifest.json<br/>逐档位唯一运行事实]
    AD --> SUM[performances/run_id/agentx_summary.json / csv]
    MAN --> OUT[屏幕表格 / agentx_summary.log / 失败诊断]
    SUM --> OUT
    TASK -.进程树回收 / 取消 / 超时.-> H
```

图中四层职责与 4.3 模块划分一一对应：配置层只做归一化，任务层只负责编排与进程生命周期，适配层只判定运行事实，汇总层只从 manifest 与 summary 生成输出。

## 4.3 模块职责划分

| 模块                      | 目标职责                                                              | 不负责            |
| ----------------------- | ----------------------------------------------------------------- | -------------- |
| `argument_parser.py`    | 声明 CLI、基础词法解析                                                     | 不生成 Harness 命令 |
| `config_manager.py`     | AgentX 模式识别、CLI/配置合并与覆盖、配置快照、work_dir 生命周期路由                      | 不复制结果解析逻辑      |
| `agentx_task.py`        | 参数与跨字段校验、数据集 variant/hash 与 trace 解析、Harness 环境探测、命令生成、进程树与日志、逐档串行编排 | 不加工指标本体        |
| `agentx_result.py`      | 1.0.13/schema 1.4 运行事实判定与原子写 JSON                                 | 不修改原始 JSON     |
| `summarizers/agentx.py` | 摘要 JSON/CSV 与 manifest 落盘、屏幕汇总表格、逐档位 summary 日志                      | 不重新推断请求级指标     |
| `workers.py`            | AgentXRun/AgentXViz 生命周期                                         | 不改变普通 perf 工作流 |

实际实现将配置、数据集、进程与编排集中在 `agentx_task.py`，运行事实判定集中在 `agentx_result.py`，汇总与落盘集中在 `summarizers/agentx.py`；若后续再拆分文件，应保持上述职责边界，避免配置、进程和结果逻辑相互复制。

## 4.4 独立安装与运行环境设计

### 4.4.1 推荐方式：独立 Conda/venv 环境

推荐使用独立 Conda 环境：

```bash
conda create -n agentx113 python=3.11 -y
conda run -n agentx113 python -m pip install -r requirements/agentx.txt
```

也可使用独立 venv：

```bash
python3.11 -m venv ~/venvs/agentx113
~/venvs/agentx113/bin/pip install -r requirements/agentx.txt
```

`requirements/agentx.txt` 锁定 `agentx-harness==1.0.13`。Conda 和 venv 的运行方式相同，均通过 `--agentx-python`、配置字段 `agentx_python` 或 `AISBENCH_AGENTX_PYTHON` 显式提供对应环境的解释器路径，例如 `--agentx-python ~/miniconda3/envs/agentx113/bin/python`。Conda 实际路径可通过 `conda run -n agentx113 which python` 查询；AISBench 不负责发现或创建 Python 环境。

### 4.4.2 预集成 AgentX 镜像

`docker/agentx/build_agentx.sh` 以已构建的同 TAG/OS/Python 版本普通镜像为 `BASE_IMAGE`，通过 `docker/agentx/Dockerfile.agentx` 创建独立变体，不修改 `docker/build_image.sh`。支持 `ubuntu24.04/py312` 和 `openeuler24.03/py311`，其他组合在构建前报错；基础镜像不存在时直接提示先构建普通镜像。

镜像在 `/opt/venvs/agentx113` 安装 Harness，并设置 `AISBENCH_AGENTX_PYTHON` 指向该解释器；不向 AISBench 主 Python 安装 Harness，也不把 venv 的 `bin` 前置到 PATH。构建时执行 `pip check`、严格版本、上游 `aiperf` 冲突、`agentx --help`、主环境隔离和零环境参数 dry-run 检查。

镜像及离线包在 `py_version` 后增加 `-agentx`，例如：

```text
{hub_repo}:{TAG}-ubuntu24.04-py312-agentx-{arch}
ais_bench_benchmark_image_{TAG}-ubuntu24.04-py312-agentx-{arch}.tar.gz
```

GHCR 推送、多架构 manifest 和 OBS 上传复用普通镜像发布链路；普通镜像名称和内容不变。

### 4.4.3 解释器选择与入口一致性

解释器选择顺序固定为：`agentx_python` → `AISBENCH_AGENTX_PYTHON` → 镜像 `/opt/venvs/agentx113/bin/python` → 当前解释器。

显式 Python 不存在、不可执行或版本错误时立即失败，禁止静默回退。未显式设置 `agentx_bin` 时，只使用所选解释器同目录的 `agentx` 入口，不存在则使用该解释器的 `python -m agentx_cli`，不得借用 PATH 中另一环境的入口。

### 4.4.4 环境预检

预检顺序：

1. Harness Python 可执行且版本为 3.11～3.13；
2. 目标环境可查询 `agentx-harness` distribution；
3. 实际版本严格等于 `1.0.13`；
4. `agentx` 入口存在，或能以已验证的模块入口启动；
5. 目标环境未同时安装上游 PyPI `aiperf`；
6. 执行一个轻量 `agentx --help`/入口自检；
7. 记录 Python、distribution、版本、入口和平台信息。

错误示例：

```text
AgentX environment error:
required agentx-harness==1.0.13, found 1.0.12.
Interpreter: /path/to/python
No benchmark process was started.
```

版本只记录但不校验不满足本需求；正式 `benchmark_valid` 必须以实际版本检查为前提。

### 4.4.5 安装职责边界

- 安装是部署步骤，不在正式测评任务中隐式联网创建环境或修改依赖；
- AISBench 提供依赖文件、配置入口和明确错误；
- 内网安装可使用镜像或代理，但不因此放宽版本 pin；
- 主 AISBench 可继续使用其支持的 Python 版本；只有 Harness 独立环境必须满足 3.11～3.13。

## 4.5 参数对应关系

### 4.5.1 核心参数

| 参数类型 | AISBench CLI               | 配置文件字段                         | AgentX 参数/行为                                                                         | 说明                                                                                                                                 |
| ---- | -------------------------- | ------------------------------ | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| 复用   | `--url`                    | `models[0].url`                | `--url <base-url>`                                                                   | 只输入服务 base URL，不包含 Chat Completions 路径                                                                                             |
| 复用   | `--model-name`             | `models[0].model`              | `--model`                                                                            | 服务端模型名，必填                                                                                                                          |
| 复用   | `--path`                   | `models[0].path`               | `--tokenizer`                                                                        | 本地目录或 HF repo；统一模型/Tokenizer 路径                                                                                                    |
| 复用   | `--trust-remote-code`      | `models[0].trust_remote_code`  | `--tokenizer-trust-remote-code`                                                      | 显式开启才传递                                                                                                                            |
| 复用   | `--batch-size`             | `datasets[0].args.concurrency` | `--concurrency`                                                                      | session-tree lane 并发，不是普通请求 batch                                                                                                  |
| 复用   | `--api-key`                | `models[0].api_key`            | `--api-key` 或已验证的安全传递方式                                                              | 不落盘明文                                                                                                                              |
| 复用   | `--model-abbr`             | `models[0].abbr`               | 不传递                                                                                  | AISBench 输出身份                                                                                                                      |
| 复用   | `--dataset-abbr`           | `datasets[0].abbr`             | 不传递                                                                                  | AISBench 输出身份                                                                                                                      |
| 新增   | `--agentx-run-mode`        | `args.run_mode`                | 不直接传递；smoke 下自动追加 `--unsafe-override`、`--benchmark-duration`、`--num-dataset-entries` | 执行政策，`benchmark`（默认）/`smoke`；AISBench 自有参数，Harness 无此模式；smoke 供快速联调，结果永远 `benchmark_valid=False`、`comparison_scope=smoke`，详见 4.5.3 |
| 新增   | `--endpoint`               | `models[0].endpoint`           | `--endpoint`                                                                         | 追加到 base URL 的路径，默认 `/v1/chat/completions`；与 `url` 同属服务参数                                                                          |
| 新增   | `--agentx-dataset-variant` | `args.variant`                 | `--public-dataset <alias>`                                                           | 必填；                                                                                                                                |
| 新增   | `--agentx-dataset-path`    | `args.dataset_path`            | local Weka 输入参数                                                                      | 本地镜像/离线语料，与公共数据集互斥                                                                                                                 |

公共数据集 alias：

| variant | AgentX public alias                       |
| ------- | ----------------------------------------- |
| `full`  | `semianalysis_cc_traces_weka_062126`      |
| `256k`  | `semianalysis_cc_traces_weka_062126_256k` |

`--agentx-dataset-variant` 必须显式指定 `full` 或 `256k`，AISBench 不按模型名自动推断。官方 `inferencex-e2e` 使用榜单内部的 `MODEL_PREFIX` 选择语料，与服务端实际模型名可能不一致；因此正式运行要求用户显式选择，并把结果写入配置快照、日志和结果。

### 4.5.2 环境与扩展参数

| 参数类型 | AISBench CLI             | 配置字段                 | AgentX 参数/行为                                  | 用途                                                                     |
| ---- | ------------------------ | -------------------- | -------------------------------------------- | ---------------------------------------------------------------------- |
| 新增   | `--agentx-python`        | `args.agentx_python` | 不传递                      | 显式 agentx 解释器，优先级最高                                                   |
| 新增   | `--agentx-bin`           | `args.agentx_bin`    | 不传递                        | 显式 agentx 入口；未指定时只使用所选 Python 同环境入口                                   |
| 新增   | `--agentx-env KEY=VALUE` | `args.env`           | 注入子进程环境变量                                    | 网络、HF 缓存等受控环境变量；与配置文件 `env` 按键合并：CLI 同名键覆盖，未指定的键保留配置值 |
| 新增   | `--agentx-duration`      | `args.duration`      | `--benchmark-duration <秒>`                   | profiling 时长（秒）；benchmark 缺省沿用 preset 3600，显式设置须 ≥900；smoke 缺省 60      |
| 新增   | `--agentx-trace-limit`   | `args.trace_limit`   | `--num-dataset-entries <条数>`                 | trace 条数上限；仅 smoke 可用，缺省 4，benchmark 下禁止传入                             |
| 新增   | `--agentx-extra-arg ARGS` | `args.extra_args`    | 原样追加到 agentx 命令行末尾；与已有参数重名时覆盖已有值       | 直接写 agentx 原始参数的一段字符串，不做参数解析或白名单校验；shell 侧整段须用单引号包裹 |
| 新增   | `--cooldown`             | 仅 CLI，不读取配置文件        | 不传递，仅控制并发档位启动间隔                              | 相邻两次测试任务之间的等待秒数，默认 5，0 表示不等待；AgentX 用于并发档位间隔，普通模式注入 `sweep_cooldown_s` |

`--models`、`--datasets`、`--num-prompts`、普通 perf 的 rate/open-loop/warmup 等参数不属于 AgentX CLI 入口。显式传入不适用参数时应报错，不允许“接受但静默忽略”。`--mode agentx_raw` 下命令完全由 `--agentx-extra-arg` 描述，因此只接受 `--agentx-python/--agentx-bin/--agentx-env/--agentx-extra-arg` 以及 AISBench 自身运行控制参数（`--work-dir/--reuse/--dry-run/--debug/--summarizer/--search`）；其余参数（含 `--agentx-run-mode`）在启动阶段直接报错退出，不进入 Harness 调用。
`--agentx-extra-arg` 是通用上游参数入口：用户直接写成 agentx 原始参数的一段字符串（例如 `--agentx-extra-arg '{ --concurrency 1 --model Qwen }'`），AISBench 只按 shell 规则分词后追加到组合好的命令末尾，不解析参数含义、不做白名单或保留参数校验。shell 侧必须用单引号包住整段，否则空格会把它拆成多个 AISBench 参数并报 `unrecognized arguments`；段内可用双引号，值本身含单引号时用 `'"'"'` 拼接，不支持中文弯引号。extra args 优先级最高：若其中出现与其他来源参数同名的选项，基础命令中的同名选项（及其值）会被移除，最终只保留 extra args 中的值。若通过它覆盖上表中的口径参数（duration、seed、warmup、scenario 等），生效值以上游解析结果为准，AISBench 只负责把最终 argv 记录到结果中，用户需自行保证结果可横向对比。

### 4.5.3 smoke 参数设计

为满足快速联调，目标设计增加明确的 `run_mode=smoke`；CLI 可对应 `--agentx-run-mode smoke`。smoke 与 benchmark 使用不同政策：

| 参数                | benchmark                                | smoke                                 |
| ----------------- | ---------------------------------------- | ------------------------------------- |
| 官方 scenario       | 默认 `agentx`                              | 默认 `agentx`                           |
| duration          | preset 3600 秒；`--agentx-duration` 显式设置须 ≥900 秒 | 默认 60 秒；`--agentx-duration` 可覆盖，无下限要求 |
| trace entries     | preset（393 条），不显式传递 | 默认 4 条；`--agentx-trace-limit` 可覆盖    |
| `--unsafe-override` | 仅使用本地语料时追加                 | 总是追加                                  |
| seed              | 默认继承 preset 42                           | 默认继承 preset 42                         |
| 本地非官方 hash        | 禁止启动                                     | 允许，但必须记录实际 hash                        |
| 结果有效性             | 按 `benchmark_valid` 规则判定                 | 永远 `benchmark_valid=False`             |
| 结果范围标识            | 官方语料成功为 `official_agentx`，本地语料为 `internal_only` | 固定 `comparison_scope=smoke`           |
| 屏幕/CSV 标识         | benchmark                                |  smoke                           |


## 4.6 配置优先级与统一校验

### 4.6.1 配置优先级

```text
内置默认值
  < 配置文件 models/datasets
  < 显式 CLI 覆盖
  < benchmark/smoke 政策校验
```

原则：

- 只有用户显式传入的 CLI 参数才覆盖配置；
- `None`、空列表、空字典不覆盖已有配置；
- bool 参数必须能区分“未指定”和“显式 False”；
- `--path` 覆盖 `models[*].path`；
- `--trust-remote-code` 覆盖 `models[*].trust_remote_code`；
- `--batch-size` 覆盖 AgentX dataset 的 `concurrency`；
- 其余 `--agentx-*` 按同一规则合并，不允许只在无配置 CLI 路径生效。

### 4.6.2 校验顺序

```text
词法解析
  → 字段类型/枚举
  → CLI 与配置合并
  → 参数适用性
  → 跨字段约束
  → 数据集和 tokenizer 本地检查
  → Harness 环境预检
  → 输出目录与磁盘检查
  → 可选服务端预检
  → 打印脱敏执行计划
  → 启动 Harness
```

尽量一次报告同一阶段的所有错误，避免用户每修一个参数才发现下一个错误。

### 4.6.3 校验矩阵

| 类别              | 规则                                                                                    |
| --------------- | ------------------------------------------------------------------------------------- |
| model           | 非空字符串，不允许仅空白                                                                          |
| URL             | 仅 http/https；有 host；禁止 userinfo/query/fragment；只接收 base URL，拒绝完整 Chat Completions URL |
| endpoint        | 必须是 `/` 开头的绝对路径；禁止 query/fragment/空白；缺省 `/v1/chat/completions`                        |
| path            | 非空字符串；本地路径存在性按本地/HF 名称分别处理                                                            |
| batch-size      | 归一化为正整数档位列表；允许一档或多档，档位不得重复；0、负数、浮点、bool 均报错                                           |
| cooldown        | 非负有限数（秒）；缺省 5；bool、负数、非数值、inf/nan 均报错                                                 |
| variant         | 仅 `full/256k`                                                                         |
| run\_mode       | 仅 `benchmark/smoke`                                                                   |
| dataset         | public 与 local 互斥；本地目录及要求文件必须存在                                                       |
| hash mismatch   | benchmark 不允许；smoke 自动允许但结果无效化                                                        |
| env             | 合法 key、字符串 value；敏感值不写日志；benchmark 禁止改变 Harness 负载的变量                                 |
| extra args      | 一段原始参数字符串；仅拒绝空字符串，分词后追加，重名参数以 extra args 为准。shell 侧必须用单引号包住整段（`--agentx-extra-arg '{ --concurrency 2 }'`），否则会被 shell 拆分并报 unrecognized arguments；段内可用双引号，值含单引号时用 `'"'"'` 拼接，不支持中文弯引号 |
| agentx paths    | python/bin/pythonpath 若是本地路径则必须存在且类型正确                                                |
| output          | 每次运行目录唯一；拒绝意外复用非空 artifact dir                                                        |
| smoke overrides | trace\_limit 只允许 smoke；duration 两模式均可但 benchmark 须 ≥900 秒；正数、有限值；短跑不得冒充正式结果           |

## 4.7 数据集与语料溯源设计

### 4.7.1 数据集注册信息

AISBench 维护受版本控制的注册表：

```text
variant
public alias
HF repo
完整 revision
官方 traces 文件 SHA256
loader 类型
峰值上下文信息
```

注册表与 Harness 版本共同进入结果元数据。

### 4.7.2 公共数据集

1. AISBench 选择固定 public alias；
2. 可联网时查询固定 revision 的文件元数据并记录；
3. Harness 负责下载、加载和 mmap 缓存；
4. 结果同时保存 AISBench 预期 provenance 和 Harness 实际 provenance；
5. 区分以下验证状态：
   - `repo_verified`；
   - `revision_verified`；
   - `hf_metadata_hash_verified`；
   - `local_content_hash_verified`；
   - `not_verified`；
6. 未实际读取并校验内容时，不得写 `local_content_hash_verified=True`。

### 4.7.3 本地数据集

使用 `--agentx-dataset-path <dataset-dir>` 指向包含 `traces.jsonl` 的本地目录，与公共语料走同一加载和解析路径：

```text
--agentx-dataset-path <dataset-dir>
```

1. AISBench 流式计算实际 SHA256，避免一次性读入 GB 级文件；
2. benchmark 要求 hash 与所选官方 variant 完全匹配；
3. smoke 允许不匹配（无需额外开关），但必须保存 expected/actual 和 mismatch 原因；

### 4.7.4 本地模式的有效性边界

AgentX 1.0.13 源码明确将 local `--hf-weka-dataset` 视为“格式兼容但 corpus identity 未固定”，不能据此产生 `submission_valid=True`。若必须借助 `--unsafe-override` 运行：

- Harness 原始 `submission_valid=False` 原样保存；
- `unsafe_override` 等原因原样保存；
- AISBench 不执行镜像重判；
- 即使 AISBench 已独立校验官方 hash，也将结果标记为 `comparison_scope=internal_only`；
- 只有其余负载政策均满足时，才可作为内部同条件回归数据；
- 不得在屏幕或 CSV 中显示为官方榜单有效。

## 4.8 命令生成与落盘

### 4.8.1 命令组装

命令生成器将“已通过校验的规范化配置”，组装成AgentX执行命令并执行，形如：
```text
agentx profile
  --scenario agentx
  --url <base-url>
  --endpoint <endpoint-path>   # 默认 /v1/chat/completions
  --model <model>
  --concurrency <batch-size>   # 每个并发档位执行一次；多档逐档串行
  --tokenizer <model-path>
  [--tokenizer-trust-remote-code]
  [--api-key <secret>]
  --public-dataset <resolved-alias>
  --output-artifact-dir <fresh-run-artifact-dir>
```

### 4.8.2 计划落盘

命令正式执行前或使用`--dry-run`参数时，会将组装好的命令计划保存到 `performances/<run_id>/execution_plan.redacted.json` 中。
```json
{
  "run_id": "agentx_256k_batchsize_8",
  "argv": ["agentx", "profile", "..."],
  "env": {"HF_HUB_OFFLINE": "1"},
  "cwd": "/controlled/work/dir",
  "artifact_dir": "/fresh/run/artifacts",
  "summary_path": "/fresh/run/artifacts/profile_export_aiperf.json",
  "log_path": "/fresh/run/logs/agentx.log"
}
```

## 4.10 子进程、日志与取消设计

### 4.10.1 进程启动

- 使用独立 Harness 解释器/入口；
- `stderr` 合并到 `stdout`，按行读取；
- 使用独立 process group/session，保证进程组和进程树可完整回收；
- 环境变量采用 `os.environ` 的必要子集加显式覆盖，避免无关变量改变负载；
- 禁止 shell 字符串拼接执行，使用 argv 数组，降低注入风险；
- 所有异常路径进入统一 `finally` 清理。

### 4.10.2 日志双写

每条 Harness 输出：

1. 脱敏后写终端；
2. 写入当前 run 的 Harness 日志并适时 flush；
3. 关键阶段由 AISBench 添加结构化事件，如启动、warmup、profiling、导出、退出。

适配器另记录：

- run ID、PID、命令计划路径；
- start/end time、return code；
- 数据校验、环境预检和产物路径；
- 取消、terminate、kill 和超时事件；
- 结果解析和 CSV/JSON 写入结果。

屏幕汇总与各档位 `agentx_summary.log` 出自同一 rows，屏幕上看到的结果在产物中可追踪。

### 4.10.3 取消与超时

建议状态机：

```text
RUNNING
  ├─ 正常退出 → EXPORTING → COMPLETED/FAILED
  ├─ 用户取消 → INTERRUPTING → GRACEFUL_WAIT
  │                  ├─ 已退出 → CANCELLED + 尝试解析 partial
  │                  └─ 超时 → TERMINATING → KILLING → CANCELLED
  ├─ 进程启动失败 → START_FAILED
  └─ 监督异常 → 清理进程树 → FAILED
```

### 4.10.4 端到端时序

```mermaid
sequenceDiagram
    participant U as 用户
    participant CLI as AISBench CLI
    participant T as AgentXTask
    participant H as Harness 子进程
    participant R as ResultAdapter
    participant S as Summarizer

    U->>CLI: ais_bench --mode agentx（CLI 或配置）
    CLI->>T: 规范化配置 + 前置校验
    T->>T: 环境预检 / 数据集 hash / 输出目录检查
    T->>H: Popen(argv, env, 全新 artifact dir)
    H-->>T: stdout/stderr 日志流（按行脱敏）
    H-->>T: 退出码
    T->>R: 解析 profile_export_aiperf.json
    R->>S: manifest.result + performances 摘要
    S-->>CLI: 该档位屏幕表格 + agentx_summary.log
    CLI-->>U: 逐档结果、benchmark_valid 与无效原因
    Note over T,H: Ctrl+C 先 graceful wait；超时后终止进程树，partial 产物保留
```

时序说明：正常路径与取消路径共用同一监督循环，差异只在退出阶段；屏幕与日志均由 manifest + summary 的同一份 rows 生成，不二次计算。

要求：

- 第一次中断优先给 Harness 清理和导出机会；
- 超时后升级终止整个进程树，而非仅直接子进程；
- 第二次强制中断不保证完整产物；
- 即使 return code 为 0，只要 `was_cancelled=True`，状态仍为 cancelled；
- 长任务以日志心跳和 Harness 状态判断活动，不设置短于合法长请求的固定无输出超时；
- 配置、启动、运行、取消、结果无效使用不同错误码。

## 4.11 结果有效性模型

### 4.11.1 状态字段

| 字段                         | 取值&含义                                                         |
| -------------------------- | ---------------------------------------------------------- |
| `run_status`               | `completed/failed/cancelled/start_failed`                  |
| `parse_status`             | `success/missing/invalid_json/unsupported_schema/io_error` |
| `data_status`              | `complete/partial/unavailable`，表示指标数据可用程度                  |
| `run_mode`                 | `benchmark/smoke`                                          |
| `harness_submission_valid` | 原始 `metadata.submission_valid`，缺失为 null                    |
| `harness_invalid_reasons`  | 原始无效原因列表                                                   |
| `benchmark_valid`          | AISBench 按正式政策计算的最终有效性                                     |
| `comparison_scope`         | `official_agentx/internal_only/smoke/invalid`              |

### 4.11.2 `benchmark_valid` 必要条件

至少同时满足：

1. `run_mode=benchmark`；
2. `run_status=completed`；
3. `parse_status=success`；
4. `data_status=complete`（指标数据可用；partial/unavailable 一律无效，数据不可用时 `comparison_scope` 不得为 `official_agentx`）；
5. `was_cancelled` 不为 true；
6. Harness 版本和原始 schema 受支持；
7. `harness_submission_valid=True`；
8. 原始 invalid reasons 为空；
9. 数据集政策通过，来源和验证方式已记录（`verification` 列表含 `*_verified` 状态标记，`not_verified` 属于显式记录的状态）；
10. 正式时长不低于 900 秒（显式覆盖也须满足），seed、warmup 和负载参数未被覆盖；
11. 结果绑定当前 run ID，无旧产物混入。

任一条件不满足，`benchmark_valid=False`，但完整指标仍可按 `data_status` 展示和保存。

无效原因对外只报一条根因，其余根因保存供审计：

- `validity.primary_invalid_reason` 与 manifest 的 `result.invalid_reasons`（单元素列表）只包含一条根因；
- `validity.all_invalid_reasons` 与 `result.all_invalid_reasons` 保存全部根因（上游 `submission_invalid_reasons` + AISBench 政策原因，去重保序）；
- 根因优先级：执行失败/取消/解析失败 → Harness 版本与 schema → smoke 口径（`run_mode_not_benchmark`）或上游提交原因 → 数据可用性（`data_status:partial/unavailable`）→ 数据集来源与 hash；
- `validity.harness_invalid_reasons` 与 `validity.aisbench_invalid_reasons` 分别保留两侧的完整原因列表。

### 4.11.3 进程退出与结果有效性的关系

- 进程非零：通常 AISBench 命令最终非零，但仍保留可解析的 partial 数据；
- 进程零但 submission invalid：AISBench 可完成汇总，屏幕明确 warning，`benchmark_valid=False`；
- 进程零但 summary 缺失/损坏：执行链失败，不能生成“成功”空表；
- 自动化系统必须同时检查退出状态和 manifest/CSV 的有效性字段（`benchmark_valid`、`aisbench_invalid_reasons`），不能只看其中一个。

## 4.12 运行结果落盘

### 4.12.1 结果落盘

结果适配器产出运行事实判定，最终写入 `manifest.json` 的 `result` 块。

```json
{
  "schema_version": "aisbench_agentx_result/v1",
  "run": {
    "run_id": "...",
    "mode": "benchmark",
    "status": "completed",
    "parse_status": "success",
    "data_status": "complete",
    "comparison_scope": "official_agentx",
    "benchmark_valid": true,
    "start_time": "...",
    "end_time": "...",
    "return_code": 0,
    "was_cancelled": false
  },
  "identity": {
    "model": "qwen3.8",
    "model_abbr": "qwen3_8",
    "dataset_abbr": "agentx-weka-full",
    "variant": "full",
    "concurrency": 8
  },
  "harness": {
    "distribution": "agentx-harness",
    "version": "1.0.13",
    "raw_schema_version": "1.4",
    "python_version": "3.11.x",
    "command": ["<redacted>"]
  },
  "dataset": {
    "source": "public",
    "alias": "semianalysis_cc_traces_weka_062126",
    "repo": "semianalysisai/cc-traces-weka-062126",
    "revision": "<full-revision>",
    "expected_sha256": "...",
    "actual_sha256": null,
    "verification": ["repo_verified", "hf_metadata_hash_verified"]
  },
  "validity": {
    "harness_submission_valid": true,
    "harness_invalid_reasons": [],
    "aisbench_invalid_reasons": [],
    "primary_invalid_reason": null,
    "all_invalid_reasons": []
  },
  "artifacts": {
    "raw_summary": "...",
    "raw_csv": "...",
    "raw_records": "...",
    "raw_artifacts": "...",
    "harness_log": "...",
    "adapter_log": "...",
    "execution_plan": "...",
    "manifest": "..."
  },
  "errors": []
}
```

### 4.12.2 与 manifest 的关系

- `run`/`validity`/`errors` 的判定结论写入逐档位 `manifest.json` 的 `result` 块；
- 指标本体不在判定结果中出现，唯一事实源是 `performances/<run_id>/agentx_summary.json|csv`；
- 判定所需的指标检查（`data_status` 判空）只读上游 summary 顶层是否满足指标块契约，不提取、不复制指标数值；
- 非有限值、缺失值按原始语义处理，JSON 序列化禁止非标准 NaN/Infinity。

### 4.12.3 结果数据流图

```mermaid
flowchart LR
    U[用户 CLI / 配置] -->|参数| C[config_manager<br/>归一化·优先级合并]
    C -->|规范化配置| T[agentx_task<br/>校验·数据解析·命令生成]
    T -->|public alias / 本地路径| D[(Weka Trace 数据)]
    T -->|argv + env| H[Harness 子进程]
    H -->|profile_export_aiperf.json<br/>profile_export.jsonl| A[(performances/run_id/agentx_raw)]
    A --> R[agentx_result<br/>解析·有效性判定]
    R -->|逐字节复制| S[(agentx_summary.json / csv)]
    R -->|运行事实| M[(manifest.json)]
    S --> P[summarizers/agentx]
    M --> P
    P -->|同源 rows| O[屏幕表格 / agentx_summary.log / Viz 刷新]
```

数据只向一个方向流动：上游原始产物不被改写，manifest 只记录判定事实，指标本体仅存在于 `agentx_summary.json|csv`，屏幕、日志与 Viz 均从同一份数据派生，避免多份结果互相不一致。

## 4.13 性能指标

### 4.13.1 核心指标

- 指标本体以 `performances/<run_id>/agentx_summary.json|csv` 为唯一事实源，逐字节等于上游 `profile_export_aiperf.json|csv`，保留原始指标名、原始单位和全部分位统计；

宽表引用的核心指标：

| 指标类型 | 上游指标                       | 宽表列                                                | 说明                             |
| ------ | ----------------------------- | --------------------------------------------------- | ------------------------------ |
| 请求计数  | `request_count`               | `request_count`                                      | 按上游成功请求语义保留，不与总响应数混用           |
| 请求计数  | `error_request_count`         | `error_request_count`                                | 单独展示，不与成功数合并                   |
| 吞吐    | `request_throughput`          | `request_throughput`                                  | 保留原始单位                         |
| 吞吐    | `output_token_throughput`     | `output_token_throughput`                             | 保留原始单位                         |
| 时延    | `time_to_first_token`         | `time_to_first_token_p90`                            | p90 原始值和原始单位；缺 p90 留空           |
| 时延    | `inter_token_latency`         | `inter_token_latency_p90`                            | 不未经确认就等同 TPOT                  |
| 时延    | `request_latency`            | `request_latency_p90`                                 | p90 原始值和原始单位                   |
| 并发    | `args.concurrency`           | `concurrency`                                       | 明确为 session-tree lane 配置值       |
| 并发    | `effective_concurrency`      | `effective_concurrency`                              | 作为实测扩展指标，不能由配置值代替              |
| 错误率   | `request_error_rate`          | `request_error_rate`                                 | 保留原始定义和单位                      |
| 运行信息  | run/start/end 及上游相应字段          | `status`、`benchmark_valid`、`comparison_scope`         | 区分 wall-clock 与 profiling 统计区间 |

### 4.13.2 上游扩展指标

以下扩展指标同样随 `performances/` 拷贝原样保留；宽表仅引用其中核心项，其余指标读 performances JSON 获取：

| 指标类型   | 上游指标                                                  | 说明                             |
| ------ | --------------------------------------------------------- | ------------------------------ |
| 单用户体验  | `output_token_throughput_per_user`                        | decode-only 单用户体验，进宽表           |
| 归一化交互性 | `e2e_normalized_interactivity_p75/p90`                    | 包含 prefill 等待的 InferenceX 特有口径，进宽表 |
| 时间加权吞吐 | `effective_decode/prefill/total_throughput`               | 避免简单平均掩盖负载阶段变化，核心项进宽表          |
| 活跃阶段吞吐 | `active_decode/prefill/total_throughput`                  | 仅在对应阶段有请求时统计                   |
| 有效并发   | `effective_decode_concurrency` 等                          | 区分配置 lane 与实际在飞状态               |
| 在飞 token | `tokens_in_flight`                                        | 观察系统负载                         |
| 前缀复用   | `theoretical_prefix_cache_hit`、服务端实测 prefix 指标             | 区分理论值与实测值                      |
| 上下文溢出  | `context_overflow_count`、`skipped_context_overflow_count` | 核心项进宽表；防止漏计或重复计数               |
| 回放质量   | `replay_send_schedule_offset`、`replay_sched_lag_*`        | 判断 Trace 是否按计划回放               |
| 指标覆盖   | `metadata.metric_duration_coverage`                       | 仅派生 `metric_coverage_passed` 判定列 |
| DAG 编排  | `branch_stats`                                            | 子代理 spawn/join、suspend/resume 等计数 |
| warmup | `warmup_metrics`                                          | 与 profiling 一起完整保留在 performances 拷贝 |

### 4.13.3 指标处理边界

- `e2e_normalized_interactivity_p75/p90` 是 run-scoped 指标名，不再将其误读为普通指标块内的 p75/p90 统计；
- `branch_stats` 不是完整 per-session 汇总，不据此伪造 session latency；
- `theoretical_prefix_cache_hit` 不是服务端实测 hit rate；
- `request_count + error_request_count + skipped_context_overflow_count` 等派生总分母只有在上游语义明确时才计算，并标记公式；
- 不从 run 级 `submission_valid` 推导请求级成功/失败数；
- 不重算 sweep-line、effective/active 等上游指标，直接使用原始导出值；
- 原始 records 和 timeslice 产物保留，本期不要求把所有请求级数据复制进摘要 CSV。

## 4.14 屏幕、JSON、CSV 与日志输出

### 4.14.1 屏幕摘要

屏幕采用 AISBench 表格风格，默认只展示状态列：

```text
Model | Dataset | Conc. | Scope | Status | Valid
```

其中 Model 为模型实际名称（`manifest.model.name`），Dataset 为数据集注册别名
（`manifest.dataset.registry_alias`，如 `semianalysis_cc_traces_weka_062126_256k`），
而非配置里的缩写。

另打印：

- run ID；
- invalid reasons；
- 原始 summary、CSV 和 manifest 路径。

规则：

- 时延列沿用上游原始单位，不做秒到毫秒换算；
- 缺失显示 `N/A`；
- 原始值只在展示阶段按明确精度格式化；
- smoke、cancelled、partial、internal\_only 必须醒目标识；
- 屏幕数值与各档位 `agentx_summary.log` 来自同一 rows，不分别计算。

### 4.14.2 逐档位摘要

档位结束后立即在 `performances/<run_id>/` 落盘：

- `agentx_summary.json|csv`：上游 `profile_export_aiperf.json|csv` 的逐字节副本；
- `manifest.json`：本档位唯一运行事实记录。

不再在时间戳根目录生成跨档位 `agentx_summary.json`。Viz 重新生成时只读取这些文件并刷新 `logs/<run_id>/agentx_summary.log`，不修改 Harness 原始产物和逐档位 `manifest.json`。

### 4.14.3 屏幕逐档位打印

每个并发档位跑完、`manifest.json` 落盘后立即在控制台打印该档位一行宽表（标题 `Summarizing AgentX performance results...`），不等待全部档位结束；表格后紧跟与 `agentx_summary.log` 完全一致的明细：`invalid reasons`、`run_id`、`manifest_path`、`raw_summary_path`、`summary_csv_path`。`agentx_summary.log` 在明细之后追加 `raw_artifact_dir` 下 `profile_export_console.txt`（harness 1.0.13 实际产物）的全文，去掉控制台回显中的 `NVIDIA AIPerf |` 品牌前缀并按 `agentx_stdout.log` 同一脱敏规则处理；原始文件不改。

```text
model,dataset,concurrency,status,benchmark_valid,comparison_scope
```

`--reuse` 在 AgentX 模式下只复用产物目录：沿用 `--work-dir` 下已有（或 `latest`）时间戳目录重新执行 Harness，产物覆盖原结果，不改变工作流，也不放宽 url/model-name/dataset-variant 等启动参数。末尾汇总步骤只做完备性校验并刷新各档位 summary 日志，屏幕表格由各档位跑完时打印。`--reuse` 与 `--dry-run` 互斥，组合会在配置期直接报错（reuse 要写入覆盖，dry-run 要求零写入）。

`model` 取 `manifest.model.name`，`dataset` 取 `manifest.dataset.registry_alias`
（缺失时回退 `dataset.abbr`）。

要求：

- 列名带单位的，值必须已完成对应转换；
- 缺统计值显示 `N/A`，不回退 avg；
- 状态列必须保留，失败 run 也占一行，指标为 `N/A`；
- 档位 summary 载入失败或未归档时，该行降级为 `data_status=unavailable`、`benchmark_valid=False`，`comparison_scope` 不再为 `official_agentx`，并记录 `summary_load_failed/summary_missing/summary_empty` 根因；原始产物不改动；
- 档位目录有产物（`agentx_raw/` 非空，或 `execution_plan.redacted.json` 中 `artifact_dir` 指向的覆盖目录非空）但 `manifest.json` 未写成时，汇总生成 `manifest_missing` 降级行并计入错误，档位不会在复用汇总中静默消失；只有计划、没有产物的 dry-run 档位不计入；
- 路径使用实验目录相对路径，便于迁移；
- 屏幕表格与各档位 `agentx_summary.log` 出自同一 rows，不分别计算；汇总重建时若渲染内容与现有日志一致则不重写（避免无意义覆盖）。

### 4.14.4 逐档位 manifest.json

文件：`performances/<run_id>/manifest.json`（每个并发档位一份，档位结束后立即落盘）

manifest 是本次档位的唯一运行事实记录，取代独立的 run JSON。顶层固定字段：

```text
schema_version, run_id, created_at,
upstream, run_params, agentx_command, dataset, model, engine, test_params, result
```

- `upstream`：framework、harness 版本、aiperf 版本、Python 版本、platform；
- `run_params`：run_mode、benchmark_id、脱敏 command（最终 argv）、command_note、开始/结束时间；
- `agentx_command`：`parameters`（从最终 argv 还原的选项实际取值）、`extra_args`（用户经 `--agentx-extra-arg` 传入并脱敏后的 token 列表）；参数是否被 extra args 覆盖，以 `parameters` 为准；
- `dataset`：variant、source、registry_alias、repo、revision、expected/actual sha256、sha256_mismatch、trace_file、file_size、num_dataset_entries；
- `model`：name、abbr、path；
- `engine`：type、version、served_model、max_model_len、base_url、endpoint、probe、collected_at；
- `test_params`：batch_size、benchmark_duration_s、warmup_requests_per_lane、random_seed、scenario、trace_limit；
- `result`：status、parse_status、data_status、benchmark_valid、comparison_scope、return_code、was_cancelled、harness_submission_valid、invalid_reasons（单条根因）、all_invalid_reasons（全部根因）、aisbench_invalid_reasons、errors、summary_json、summary_csv、raw_artifacts。

规则：

- 不复制指标本体，指标以 `performances/<run_id>/agentx_summary.json` 为准；
- `test_params` 的 duration/seed/warmup 从 extra args 覆盖后的最终生效 argv 推导，与 `agentx_command.parameters` 口径一致；argv 未显式给出时回退上游 summary 报告的实际值，再回退 preset 默认；`test_params.batch_size` 记录 AISBench 配置的档位值，若 extra args 覆盖了 `--concurrency`，实际执行值以 `agentx_command.parameters["--concurrency"]` 为准；
- `result.summary_json/summary_csv/raw_artifacts` 使用相对档位目录的路径；
- engine 探测只读 `GET /version` 与 `GET /v1/models`，失败写 null 并记录 errors，不中断测评；
- 档位内落盘失败直接抛出，不吞异常。

### 4.14.5 CSV 一致性与写入安全

- `performances/<run_id>/agentx_summary.csv` 为上游产物逐字节副本，AISBench 不改写、不重新转义；
- `manifest.json`、`agentx_summary.log` 使用 UTF-8、统一换行；
- 文本落盘先写同目录临时文件，`os.replace` 原子替换；
- 部分 run 损坏不应导致其他 run 的已有结果丢失；
- 屏幕表格和各档位 `agentx_summary.log` 从同一 manifest + summary rows 生成。

### 4.14.6 日志文件

每次运行至少保存：

| 日志                                        | 内容                            |
| ----------------------------------------- | ----------------------------- |
| `logs/<run_id>/agentx_stdout.log`          | 子进程 stdout/stderr、关键运行事件      |
| `logs/<run_id>/agentx_adapter.log`         | 参数校验、环境、数据校验、run ID、PID、状态和异常 |
| `logs/<run_id>/agentx_summary.log`         | 本档位汇总表格、无效原因和关键产物路径           |
| `performances/<run_id>/agentx_raw/logs/aiperf.log` | 原始组件日志，作为上游证据保留               |

所有 AISBench 写出的命令、配置和日志均脱敏。上游原始日志若可能包含敏感内容，应在交付说明中标记访问控制要求，不默认对外发布。

## 4.15 输出目录与 run ID

```text
<work_dir>/
├── configs/
│   └── <cfg_time>_<pid>.py
├── logs/
│   └── agentx_<variant>_batchsize_<N>/
│       ├── agentx_stdout.log
│       ├── agentx_adapter.log
│       └── agentx_summary.log
└── performances/
    └── agentx_<variant>_batchsize_<N>/
        ├── agentx_raw/
        │   ├── profile_export_aiperf.json
        │   ├── profile_export_aiperf.csv
        │   ├── profile_export.jsonl
        │   ├── profile_export_console.txt
        │   ├── server_metrics_export.json
        │   └── logs/aiperf.log
        ├── agentx_summary.json
        ├── agentx_summary.csv
        ├── execution_plan.redacted.json
        └── manifest.json
```

时间戳根目录只包含框架级 `configs/`、`logs/` 和 `performances/` 三个目录，档位以 run ID 分子目录；命令计划随档位落在 `performances/<run_id>/`。

`performances/<run_id>/agentx_summary.json|csv` 与 Harness 原始 `profile_export_aiperf.json|csv` 逐字节一致。

run ID 固定为 `agentx_<variant>_batchsize_<N>`。要求：

- 防路径穿越和非法文件名字符；
- 每个档位使用全新目录和全新 artifact dir；
- 启动前记录预期 summary 绝对路径；
- 发现预期路径以外多个 summary 时不自动选择“最后一个”；
- reuse 沿用已有时间戳目录并覆盖原结果，不另起新目录；
- 配置、日志和 manifest 均包含 run ID，便于串联。

## 4.16 模式与生命周期语义

| 操作                                       | 目标行为                            |
| ---------------------------------------- | ------------------------------- |
| `--mode agentx`                          | 新运行；校验、启动 Harness、判定落盘、汇总        |
| `--reuse [latest\|时间戳]`                  | 沿用已有时间戳目录重跑并覆盖原结果；工作流和启动参数校验保持不变 |
| `--debug`                                | 增强前台日志和异常栈；仍真实执行；不改变负载          |
| `--dry-run`                              | 完成离线可做的校验，打印脱敏计划；禁止 Popen 和模型请求 |
| 汇总结果缺失                                 | 明确失败或结构化错误；不生成貌似成功的空表           |
| 汇总部分结果损坏                               | 保留其他 run，汇总中记录失败项，最终返回可机器识别的状态  |

dry-run 的在线服务检查默认不执行；若未来支持在线预检，应使用独立显式选项，避免“dry-run 却发请求”的歧义。

## 4.17 安全设计

### 4.17.1 敏感信息

- API key、Authorization、Proxy-Authorization、X-API-Key、X-Auth-Token 等统一脱敏；`--agentx-extra-arg` 传入的敏感选项取值（如 `--api-key`）与 `models[*].api_key` 一样进入脱敏名单，上游按 `api-key=` 等非标准形式回显时也由名单兜底；
- `agentx_summary.log` 引用的上游控制台内容与 `agentx_stdout.log` 使用同一脱敏函数，上游原始 `profile_export_console.txt` 保持原样不改；
- 配置快照 `configs/<cfg_time>_<pid>.py` 中的 `cli_args.api_key` 和 `models[*].api_key` 不得明文落盘；
- 命令计划、manifest/汇总 JSON、CSV、屏幕和 AISBench 日志均使用脱敏值；
- 支持从受控环境变量读取 AISBench 侧 secret，减少主命令行暴露；
- 若 Harness 1.0.13 已验证支持安全环境变量传递，则优先使用；未验证前不得声称 argv 风险已消除；
- 不默认开启原始请求/响应 payload 导出，避免 Trace、Prompt 和响应内容扩散。

### 4.17.2 命令与环境注入

- 使用 argv 数组，不经过 shell；
- env key 校验，value 仅作为子进程环境，不做 shell 展开；
- extra args 仅校验非空字符串，分词后追加且重名时覆盖基础命令中的同名选项，与上游 agentx 的修改能力保持一致；
- URL 禁止 userinfo，避免凭据进入日志；
- model/dataset abbr 和 run ID 安全化，防路径穿越；
- dataset 和 tokenizer 路径由用户显式提供，结果中使用规范化路径。

### 4.17.3 文件与数据安全

- 官方数据注册表固定 repo、revision 和 hash；
- benchmark 只接受与官方注册 hash 完全一致的本地语料；
- 文件原子写入，避免半文件被 Viz 读取；
- 原始产物和判定结果保留访问控制要求；
- 不将敏感环境变量全量写入结果，只记录允许公开的非敏感键值或键名。

### 4.17.4 ICSL 合规说明

| 维度 | 结论 | 说明 |
| --- | --- | --- |
| 认证 / 授权 | 不涉及 | 本地单用户 CLI，无多用户入口；访问被测服务的凭据由既有 `api_key` 机制承载，不新增账号与角色体系 |
| 传输加密 | 不新增设计 | 与被测服务之间由用户配置 `--url` 决定 http/https；本适配层不新增监听端口或网络服务 |
| 存储加密 | 不涉及 | 落盘内容为运行元数据与性能指标；`api_key` 等敏感字段不写入配置快照、命令计划、日志与结果 |
| SQL 注入 | 不涉及 | 无数据库访问，数据载体为 JSON/JSONL/CSV 文件 |
| 命令注入 | 已防御 | 子进程使用 argv 数组、不经过 shell；env key 校验，value 不做 shell 展开；URL 禁止 userinfo |
| XSS / CSV 注入 | 不涉及 / 已防御 | 不渲染 HTML；CSV 为上游产物逐字节副本，不接收外部文本列，不改写转义 |
| 审计 | 已设计 | `manifest.json`、`execution_plan.redacted.json` 与 `agentx_adapter.log` 记录 run ID、最终 argv、状态、返回码与产物路径，可回溯每次运行 |

**ICSL 送检说明**：本需求为 AISBench 本地测评能力增强，不对外交付、不采集个人数据、不新增网络监听面，不属于 ICSL 送检范围；若宿主产品（AISBench 发行包）整体送检，上述脱敏、注入防御与审计设计已满足安全基线要求，无新增攻击面。

## 4.18 兼容性设计

### 4.18.1 AISBench 兼容性

- 新增独立 AgentX 工作流，不改变普通 perf/infer 数据格式；
- 复用通用 `--batch-size`，但在 AgentX 模式下明确其 session-tree 语义；
- 复用 `--path`，模型配置统一为 `models[0].path`；
- 模型/Tokenizer 路径统一放在 `models[0].path`，不在 dataset args 中另设平行入口；
- 不放宽 AISBench 的 numpy/datasets/Pillow 等核心依赖锁定；
- AgentX 的 summary CSV 与 perf 长表分开，不让 perf 聚合器误读。

### 4.18.2 Harness 版本兼容性

- 当前只正式支持 `agentx-harness==1.0.13`；
- 结果适配器绑定 Harness 版本和原始 schema 1.4；
- 对额外指标前向保留，但对必需字段、单位和状态字段显式校验；
- 未知 schema 可做 best-effort 诊断，但 `parse_status=unsupported_schema` 且 `benchmark_valid=False`；
- 升级 Harness 时新增独立适配器/golden fixture，不直接假设字段不变；
- 记录实际版本，而不是仅记录 requirements 中的期望值；
- 结果与 manifest 使用 `schema_version` 管理：新增字段只增不改，旧 manifest 保持可读；接口参数只新增、不重命名、不改变既有默认值，保证旧脚本与旧报告在新版本下继续可用。

### 4.18.3 平台兼容性

- 目标平台为 Linux / Linux aarch64；
- 进程组、信号和进程树回收基于 POSIX 实现；
- target 安装方式要求宿主解释器同时满足 Harness Python 版本；独立 venv 则无此耦合；
- aarch64 缺少 wheel 时允许部署阶段使用构建工具链，但不在测评运行时隐式编译。

## 4.19 DFX 设计

### 4.19.1 可观测性

- 全链路 run ID；
- 参数、环境、数据、命令、PID、返回码、状态和产物路径可追踪；
- 记录 Harness 版本、Python 版本、原始 schema 和 AISBench 结果 schema；
- 保存 start/end、wall-clock、数据校验耗时和结果解析耗时；
- 保留 invalid reasons 和 error summary；
- 输出原始 artifact 文件清单，关键文件可记录大小和 hash；
- Tracing 不涉及：本地 CLI 无跨服务调用链，run ID 已贯穿配置、日志与产物，可满足单机定位需求；若后续演进为调度服务再引入 OpenTelemetry。

### 4.19.2 可诊断性

建议错误分类：

```text
AGENTX_CONFIG_INVALID
AGENTX_ENV_INVALID
AGENTX_VERSION_UNSUPPORTED
AGENTX_DATASET_INVALID
AGENTX_DATASET_HASH_MISMATCH
AGENTX_SERVER_PREFLIGHT_FAILED
AGENTX_PROCESS_START_FAILED
AGENTX_PROCESS_FAILED
AGENTX_PROCESS_TIMEOUT
AGENTX_CANCELLED
AGENTX_RESULT_MISSING
AGENTX_RESULT_INVALID
AGENTX_RESULT_SCHEMA_UNSUPPORTED
AGENTX_SUBMISSION_INVALID
AGENTX_OUTPUT_WRITE_FAILED
```

错误信息包含：run ID、失败阶段、关键参数、日志路径、建议处理；不得只打印“No profile results to export”而没有上游日志定位。

`AGENTX_PROCESS_TIMEOUT` 由看门狗触发：设置环境变量 `AGENTX_PROCESS_TIMEOUT=<秒>`（或经 `--agentx-env` 注入）后，单档位 Harness 超时未退出即回收进程组并记为 failed；未设置时不启用。取值非数字、非有限数或小于等于 0 时属于配置错误，在启动 Harness 之前按 `AGENTX_CONFIG_INVALID` 报错，不会记成 `AGENTX_PROCESS_START_FAILED`。取消路径（`AGENTX_CANCELLED`）不重复记 `AGENTX_PROCESS_FAILED`，因为该退出码来自我方 kill。

### 4.19.3 可恢复性

- `agentx --reuse` 复用已有时间戳目录重跑，该目录下的旧产物被覆盖；
- 原子写避免中断留下半个 CSV/JSON；
- 单 run 损坏不污染其他 run；
- 已存在旧 artifact 不参与新运行解析；
- 失败 run 的日志和 partial artifacts 不自动删除；
- 非 reuse 运行必须新建 run ID，不覆盖旧证据；reuse 是唯一复用并覆盖同一时间戳目录的入口。

### 4.19.4 可维护性

- 参数政策、命令生成、进程管理和结果适配分离；
- 指标零映射，宽表列直接引用上游指标名，新增指标无需改代码；
- 使用真实 1.0.13 产物 fixture 和命令 golden test；
- 上游版本升级只扩展版本适配层，不扩散到普通 perf；
- 对“缺失、未知、无效、零值”使用不同内部表示。

## 4.20 性能与资源设计

本需求性能设计关注 AISBench 适配层开销，不能影响被测服务性能：

1. Harness 保持独立进程，AISBench 主进程不执行 Trace 重编码和请求回放；
2. 日志按行流式读取，不累计完整 stdout 到内存；
3. GB 级 traces 使用分块 hash，不一次性加载；
4. 正式指标只解析 run 级 summary JSON，不默认将大型 records JSONL 全量读入内存；
5. 指标本体只保存在 `performances/<run_id>/agentx_summary.json|csv`，manifest 不复制指标，避免重复膨胀；
6. 不在每次屏幕刷新时重复读取和解析所有原始产物；
7. 日志写入避免成为子进程管道瓶颈，必要时使用有界队列，并记录丢弃/阻塞事件；
8. 启动前检查 artifact 所在磁盘可用空间，原始 records/timeslice 较大时给出明确错误；
9. dry-run/viz 不启动 Harness，不产生模型服务负载。

数据 hash 和原始产物写盘是必要成本，不能为缩短准备时间而跳过正式校验或删除证据。

## 4.21 可靠性与异常处理矩阵

| 异常                   | 检测时机 | 行为                              | 产物                      |
| -------------------- | ---- | ------------------------------- | ----------------------- |
| 重复 batch-size        | 参数阶段 | 直接报错，不启动                        | 配置/错误日志                 |
| Harness 版本错误         | 环境预检 | 直接报错                            | 环境诊断                    |
| 本地 hash 不匹配          | 启动前  | benchmark 失败；smoke 自动继续并记录 hash | hash 证据                 |
| 输出目录非空               | 启动前  | 拒绝复用                            | 错误日志                    |
| Popen 失败             | 启动时  | start\_failed，无非分空表             | adapter 日志、manifest     |
| Harness 非零           | 运行结束 | failed，尝试解析 partial             | 原始日志、可能的 summary        |
| 用户取消                 | 运行中  | 进程树分级回收，cancelled               | partial + 取消事件          |
| return 0 且 cancelled | 解析时  | cancelled，benchmark invalid     | 完整状态记录                  |
| summary 缺失           | 解析时  | missing，不猜旧文件                   | 原始日志、错误结果               |
| JSON 损坏              | 解析时  | invalid\_json                   | 原文件保留                   |
| schema 不支持           | 解析时  | best-effort 诊断，正式无效             | 原文件和错误                  |
| submission invalid   | 解析后  | 保留指标，显著 warning                 | 完整 CSV/JSON，valid=false |
| 某指标缺 p90             | 汇总时  | 对应单元格空                          | 不用 avg 替代               |
| 未知 unit              | 汇总时  | 原值保留；需转换的展示列为空并 warning         | 不静默换算                   |
| CSV 写失败              | 落盘时  | 明确输出错误，保留 JSON/原始结果             | 临时文件清理                  |
| Viz 部分文件损坏           | 汇总时  | 其他 run 正常汇总，记录坏项                | 汇总含错误状态                 |

## 4.22 明确不涉及的约束

| 项目                | 不涉及理由                                                            |
| ----------------- | ---------------------------------------------------------------- |
| 数据库 schema/迁移     | AgentX 以 traces、原始 JSON/JSONL 和 AISBench 文件结果为数据载体，不新增数据库        |
| 模型 Agent 正确率      | 本需求只测推理服务性能，不评估 Agent 任务成功率或答案质量                                 |
| 多用户权限体系           | AISBench 本地 CLI 不新增账号、角色或权限系统；敏感文件依赖部署环境访问控制                     |
| 被测服务自动部署          | 当前输入是已有 OpenAI 兼容服务；服务部署由外部编排负责                                  |
| 普通 perf HTML 全量复用 | 其输入依赖扁平请求/SQLite 数据模型，强行复用会改变语义；本期复用屏幕/CSV/JSON 工程能力             |
| 自研 per-session 指标 | 上游当前无完整 per-session 汇总，本期保留 records 和 branch stats，不在无明确公式时新增伪指标 |

## 4.23 建议实施顺序

| 阶段 | 内容                                        | 出口条件                      |
| -- | ----------------------------------------- | ------------------------- |
| P0 | 独立环境、统一配置、并发档位、正式 preset、run ID、进程日志      | 能可靠执行一次公共数据集 benchmark    |
| P0 | 1.0.13 结果适配、逐档位 manifest、核心屏幕和单 CSV         | 数值、单位、状态和有效性通过 fixture 测试 |
| P0 | dry-run、reuse 目录复用、失败传播和旧产物隔离      | 生命周期测试通过                  |
| P1 | 本地数据强校验、离线缓存检查、internal\_only 口径          | 本地 smoke/内部回归证据完整         |
| P1 | AgentX 扩展指标、coverage、branch stats 的 performances 透传 | 屏幕/CSV 与 performances 拷贝一致  |
| P1 | 进程树回收、DFX 完善                              | 故障注入和取消测试通过               |
| P2 | 真实服务三轮验收、报告易用性和性能开销优化                     | 满足第 5 章验收标准               |

## 4.24 约束、假设与未来演进

### 4.24.1 关键约束与假设

| # | 约束 / 假设 | 假设变化时的应对 |
| --- | --- | --- |
| 1 | 仅正式支持 `agentx-harness==1.0.13` 与原始 schema 1.4 | 新增独立适配器与对应 golden fixture，旧版本适配代码保留，不假设字段不变 |
| 2 | Harness 运行在独立 Conda/venv 或预集成镜像，不与 AISBench 主环境混装 | 升级仅替换解释器路径或镜像内 venv，主环境依赖锁定不变 |
| 3 | 本地 Weka 语料视为 corpus identity 未固定，不能产生官方 submission | 官方对比以公共 alias + revision + hash 为准；本地语料仅用于内部回归，并标记 `internal_only` |
| 4 | 被测服务为已部署的 OpenAI 兼容服务，本需求不负责部署 | 服务形态变化不影响适配链路；如需托管部署或自动伸缩，另行立项 |
| 5 | 目标平台为 Linux / Linux aarch64，依赖 POSIX 进程组与信号 | 其他平台需补进程树回收实现，作为独立适配任务，不改变现有接口 |

### 4.24.2 后续演进方向（一年）

- 短期（1 季度）：支持 Harness 小版本升级的适配器并行验证，补充未知 schema 字段的诊断信息，降低升级阻塞。
- 中期（2–3 季度）：扩展批量维度（多数据集、多服务参数档位），与 AISBench 现有 sweep 能力对齐；补齐取消与超时场景的自动化回归。
- 长期（4 季度）：接入 CI 每日回归与历史结果横向对比视图；manifest 与 summary schema 保持向前兼容，旧产物可直接被新版本读取。

***

# 5. 测试方案

## 5.1 测试目标与分层

测试分为四层：

| 层级               | 目标                            | 是否依赖真实服务   |
| ---------------- | ----------------------------- | ---------- |
| UT               | 配置、命令、解析、CSV、状态和工具函数          | 否          |
| 假 Harness 集成     | 验证 AISBench 全链路、进程、日志和产物      | 否          |
| 真实 Harness smoke | 验证 1.0.13 实际命令、数据加载和结果 schema | 是，短时，结果无效化 |
| 正式口径验收           | 验证负载未改变、结果可复现、性能开销和交付完整性      | 是，正式时长     |

原则：

- UT 不下载真实大模型和大语料；
- 假 Harness 测试不能替代真实 Harness 兼容性验证；
- smoke 不能作为正式榜单对比结果；
- 性能结果不能通过手写符合预期的 JSON 来验收，必须有真实产物 fixture 和真实运行证据。

## 5.2 测试数据与 fixture

建立以下受控 fixture：

1. AgentX 1.0.13 真实 `profile_export_aiperf.json` 成功样例；
2. submission invalid 各原因样例；
3. cancelled + return code 0 的 partial 样例；
4. warmup\_metrics、coverage、branch\_stats、error\_summary 完整样例；
5. 缺 p90、缺 unit、未知 unit、null、未知新增指标样例；
6. 非标准/损坏 JSON、错误顶层类型、未知 schema 样例；
7. full/256k 小型本地 Weka 测试语料及预计算 hash；
8. 含逗号、引号、换行和公式前缀的模型/路径字符串，用于 CSV 安全测试。

真实 fixture 需记录来源 Harness 版本和生成时间，不使用旧版 AIPerf 0.12 的产物冒充 1.0.13。

## 5.3 单元测试矩阵

### 5.3.1 CLI 与配置

| 用例           | 输入                           | 预期                                          |
| ------------ | ---------------------------- | ------------------------------------------- |
| 最小 CLI       | url/model/path/batch-size    | 构造合法单模型单数据集配置                               |
| 缺 URL        | 无 url                        | 启动前明确报错                                     |
| 缺 model      | 无 model-name                 | 启动前明确报错                                     |
| 单档并发         | `--batch-size 8`             | `--concurrency 8`                           |
| 多档并发         | `--batch-size 1 8`           | 逐档串行生成两次 `agentx profile`，各自独立 run ID 和输出目录 |
| 非法并发         | 0、负数、浮点、bool、重复值             | 按规则报错或规范化，不静默执行                             |
| path 映射      | `--path /model`              | 写入 model.path，生成 `--tokenizer`              |
| trust remote | 显式 true/false/未指定            | 优先级和 flag 正确                                |
| variant      | full/256k/非法值                | alias 正确或报错                                 |
| variant 缺失   | 未传 variant                   | 启动前报错，不自动推断                                 |
| CLI 覆盖配置     | 配置和 CLI 不同                   | 仅显式 CLI 覆盖                                  |
| 配置文件等价       | CLI 与配置表达相同参数                | 生成相同脱敏命令计划                                  |
| 不适用参数        | num-prompts/rate/open-loop 等 | 明确拒绝，不静默忽略                                  |
| secret 快照    | api-key 存在                   | 临时配置快照无明文，产物目录不含快照文件                           |

### 5.3.2 命令 golden tests

固定 1.0.13 的命令快照，验证：

- scenario 只有一个且为 `agentx`；
- base URL 校验与末尾斜杠规范化；`--endpoint` 必须是绝对路径，默认 `/v1/chat/completions`；
- batch-size 到 concurrency 映射；
- path 到 tokenizer 映射；
- public/local 数据参数互斥；
- artifact dir 是当前 run 的新目录；
- benchmark 命令默认不包含 duration 覆盖，显式设置时须 ≥900 秒；warmup/seed 不覆盖；
- smoke 专用参数只在 smoke 出现；
- extra args 仅校验非空字符串，重名参数以 extra args 为准，最终 argv 中每个选项只保留一份；
- 展示命令与实际命令来自同一计划；
- 保存命令已脱敏。

### 5.3.3 环境测试

- Python 3.10 明确拒绝；
- Python 3.11～3.13 进入后续检查；
- Harness 缺失、版本过低/过高、入口缺失；
- 同时存在上游 `aiperf` 的冲突诊断；
- 主进程 import datasets/Pillow/numpy/pyarrow 版本在安装和运行前后不变；
- 版本实测值写入结果。

### 5.3.4 数据集测试

- full/256k 注册信息完整；
- 本地文件不存在、目录布局错误；
- hash 匹配、不匹配、空文件、大文件分块读取；
- benchmark 禁止 mismatch；
- smoke mismatch 保留 expected/actual 且结果无效（无需额外开关）；
- public 与 local 同时提供报错；
- metadata 验证不冒充内容 hash 验证；
- local 模式保留 Harness invalid 原判；
- 离线时分别模拟 HF、Tokenizer、mmap 缓存缺失。

### 5.3.5 结果解析与指标测试

- 所有带 unit 的原始指标完整保留；
- avg/min/max/std/p1～p99/count/sum 不丢失；
- warmup 与 profiling 分离；
- raw schema 和 Harness 版本记录；
- `submission_valid`、reasons、cancelled 独立保存；
- context overflow 不重复计数；
- TTFT/ITL/E2EL 直接透传上游 p90 原始值和原始单位，不做秒到毫秒换算；
- p90 缺失保持空，不回退 avg；
- 0 值保持 0，不当作缺失；
- 未知单位不静默转换；
- 未知新增指标在 `performances/<run_id>/agentx_summary.json` 中完整保留；
- branch stats 不变成伪造 session 指标。

### 5.3.6 屏幕、JSON、CSV 测试

- 同一输入生成的屏幕表格与各档位 summary 日志数值一致；
- manifest 中运行事实与 performances 指标一致；
- 表头 schema 稳定，单位列正确；
- 缺失、null、失败 run 的写法正确；
- invalid reasons 的展示稳定；
- NaN/Infinity 不写非法 JSON；
- 原子写入中途失败不破坏旧文件；
- Viz 重算不会修改原始产物；
- summary log 包含屏幕结果和产物路径。

### 5.3.7 生命周期与错误测试

- WORK\_FLOW 包含 agentx（AgentXRun + AgentXViz），不提供独立 agentx\_viz 模式；
- reuse 不改变工作流，仍调用 Popen 重跑并覆盖同一时间戳目录；
- dry-run 不调用 Popen、不发模型请求；
- debug 真实执行且增强日志；
- Popen 启动失败写结构化错误；
- 非零退出仍尝试解析 partial；
- return 0 + was\_cancelled 仍为 cancelled；
- 缺 summary 不读取旧 run 文件；
- 多 summary 产生歧义错误；
- Viz 全缺结果返回明确失败；
- 部分结果损坏不阻塞其他结果；
- logger 失败分支不掩盖原始异常。

## 5.4 假 Harness 集成测试

实现临时可执行 fake harness，仅用于测试 AISBench 适配层，模拟：

1. 成功输出日志和真实结构 summary；
2. 启动失败；
3. 运行中非零退出；
4. return 0 + submission invalid；
5. return 0 + cancelled；
6. summary 缺失/损坏；
7. 慢日志输出和长行；
8. 忽略首次 terminate，验证 kill 升级；
9. 创建孙进程，验证进程树回收；
10. 大量日志，验证父进程不阻塞管道、不无限增长内存。

端到端断言：

```text
CLI → ConfigManager → AgentXRun → fake harness
→ 原始 artifacts → normalized result
→ AgentXViz → 屏幕 + 各档位 summary 日志
```

同时验证 run ID 贯穿配置、日志、结果和 CSV。

## 5.5 真实 Harness smoke 测试

### 5.5.1 环境

- Python 3.11～3.13 独立环境；
- `agentx-harness==1.0.13`；
- 可控 OpenAI Chat Completions 服务；
- 支持流式及服务所需请求参数；
- 小规模或官方 smoke 语料；
- 可用的本地 Tokenizer。

### 5.5.2 验证点

1. 真实 `agentx` 入口和自动 scenario 注入可用；
2. 公共数据集 alias 和 local Weka 参数分别实测；
3. 本地目录布局、loader 选择和 `--unsafe-override` 行为有证据；
4. Tokenizer 加载和 server token count 可用；
5. 原始 summary schema 与 fixture 一致；
6. 日志、取消、导出和进程退出行为符合适配器假设；
7. AISBench 屏幕/JSON/CSV 可由真实产物生成；
8. smoke 结果明确为 `comparison_scope=smoke`、`benchmark_valid=False`。

### 5.5.3 必须保留的原始证据

- 完整命令的脱敏版本；
- Harness 原始 stdout/stderr；
- 原始 summary 和 log；
- 数据集 provenance；
- 服务端模型和部署配置；
- manifest 和 CSV。

## 5.6 正式口径验收测试

### 5.6.1 环境一致性

对照 AISBench 运行与直接 AgentX 运行时，必须保持：

- 同一物理硬件和芯片数量；
- 同一推理引擎及版本；
- 同一模型权重、量化方式和 Tokenizer；
- 同一 max-model-len、prefix caching 和其他服务参数；
- 同一 Harness 1.0.13；
- 同一数据 variant、revision、hash、seed、warmup 和 duration；
- 同一并发点；
- 每个并发点使用全新输出目录；
- 无额外背景负载或监控工具显著干扰。

跨硬件、跨引擎或跨模型结果不采用“误差不超过 1%”作为物理可比性判据。

### 5.6.2 正确性验收：同一产物零误差

对同一份 AgentX 原始 JSON：

- `performances/<run_id>/agentx_summary.json|csv` 与上游产物逐字节一致；
- 宽表和屏幕引用的指标值与 performances 拷贝完全一致（零映射、零换算）；
- 不允许以 1% 性能容差掩盖解析或计算错误；
- 屏幕/CSV 仅存在已声明的显示舍入。

### 5.6.3 性能回归验收：同条件重复运行

在可控同条件下：

1. 直接执行 AgentX 3 次；
2. 通过 AISBench 执行 AgentX 3 次；
3. 每次均为独立正式运行并使用全新输出目录；
4. 保留所有原始结果；
5. 对核心吞吐、时延和交互性指标分别计算 3 次均值；
6. 对比两组均值，目标偏差不超过 1%；
7. 同时报告每组离散度，避免只比较均值掩盖运行波动。

若偏差超过目标：

- 先检查服务缓存、背景负载、数据/Tokenizer、版本和实际参数；
- 检查 AISBench 是否引入了额外模型请求或改变了负载；
- 不通过缩短时长、修改 warmup/seed、关闭 prefix caching 或重算上游指标来“对齐”；
- 同条件物理波动与适配层错误分开分析。

### 5.6.4 正式运行时长与负载检查

- 正式默认 profiling 为 3600 秒；
- 任何低于 900 秒的结果只能作为 smoke/invalid；
- warmup 每 lane 10 次、seed 42 等 preset 未被覆盖；
- trajectory start ratio、Trace delay、streaming、ignore EOS、cache-bust 符合 scenario；
- 会话树 DAG 和子代理拓扑由 Harness 处理，未进入普通单轮链路；
- 被测服务 max-model-len 和 prefix caching 证据完整。

## 5.7 安全、兼容性、DFX 和性能专项测试

### 5.7.1 安全

- 扫描配置、日志、JSON、CSV，不出现 API key 和敏感 header；
- 命令含 secret 时屏幕和落盘均脱敏；
- env 和 extra args 不能注入 shell；
- model/dataset 特殊字符不能逃逸输出目录；
- benchmark 的官方 hash 校验只覆盖 AISBench 自身传入的 `dataset_path`，经 extra args 透传的语料入口不在校验范围内；
- 默认不生成 raw request/response payload。

### 5.7.2 兼容性

- AISBench 普通 perf/infer 现有测试全部通过；
- 主环境关键依赖版本不变；
- AgentX CLI 和配置文件结果等价；
- 模型/Tokenizer 路径只从 `models[0].path` 读取，不引入 `dataset.args.tokenizer_path` 第二入口；
- Linux/aarch64 独立 venv 和 target 两种安装路径分别验证；
- 未知上游 schema 不会误标正式有效。

### 5.7.3 DFX

- 每类错误均有唯一分类、run ID 和日志路径；
- 取消、超时、孙进程和写盘失败均无未清理资源；
- 旧 artifact、部分损坏结果和重跑不会串数据；
- Viz 可恢复报告生成失败；
- 屏幕结果可从日志和文件复核；
- 失败和无效提交不会被汇总成“全成功”。

### 5.7.4 适配层性能

- 大日志流不导致父进程内存随日志总量线性增长；
- 大 traces hash 不导致大内存占用；
- 大 records 文件不被摘要阶段全量加载；
- 日志消费不会阻塞 Harness stdout 管道；
- Viz 只读 manifest 与 `performances/<run_id>/agentx_summary.json`，不重复执行 Trace 分词和请求解析；
- 对比 AISBench 与直接 AgentX 的模型请求负载，不应存在适配层额外 profiling 请求。

## 5.8 交付验收清单

### 安装与入口

- [ ] 独立环境可安装 `agentx-harness==1.0.13`。
- [ ] AISBench 主环境依赖未改变。
- [ ] CLI 和配置文件均可运行。
- [ ] 参数映射文档与实际命令 golden test 一致。
- [ ] 多档 batch-size 逐档串行执行，档位重复或非法值在启动前报错。

### 负载与运行

- [ ] 使用 `agentx` scenario，不使用 MVP 或普通 perf 链路。
- [ ] 正式 preset 未被覆盖。
- [ ] 并发档位、逐档串行、每档全新目录口径明确。
- [ ] 本地/公共数据集 provenance 和 hash 证据完整。
- [ ] 取消和异常能回收进程树。

### 结果

- [ ] 屏幕展示核心指标、状态和有效性。
- [ ] 各档位屏幕结果写入 `logs/<run_id>/agentx_summary.log`。
- [ ] 原始 Harness 产物完整保留在 `performances/<run_id>/agentx_raw/`。
- [ ] 逐档位 `manifest.json` 记录运行事实与有效性，不含 hardware 块。
- [ ] `performances/<run_id>/agentx_summary.csv` 可快速比较 run。
- [ ] AgentX 特有指标未丢失，派生指标有来源和公式。
- [ ] 缺失值、单位、无效提交和取消状态处理正确。
- [ ] `agentx --reuse` 沿用已有时间戳目录重跑并覆盖原结果。

### 测试与证据

- [ ] UT、假 Harness 集成测试通过。
- [ ] 真实 1.0.13 smoke 通过且结果无效化标识正确。
- [ ] 正式同条件三轮原始结果已归档。
- [ ] 同一产物解析零误差。
- [ ] 同条件性能对比按第 5.6 节执行，未使用跨硬件 1% 误判。
- [ ] 安全、兼容性、DFX 和适配层性能专项测试通过。

***

## 附：核心契约摘要

```text
安装：推荐独立 Conda 环境，也支持 venv 或预集成 `-agentx` 镜像；本地运行统一显式提供 Python 路径，主环境不混装。
执行：单档或多档 batch-size；多档逐档串行，每档独立进程和输出目录；AISBench 不启动被测服务。
参数：--batch-size → --concurrency；--path → --tokenizer。
正式：agentx scenario + 3600 秒 preset + seed 42 + 每 lane 10 次 warmup。
数据：公共 alias 或本地 Weka；本地强 hash 不等于官方 submission 有效。
结果：原始产物 + 逐档位 manifest + 摘要 CSV + 屏幕/日志。
有效性：返回码、解析状态、数据状态、Harness submission、benchmark_valid 分离。
复用：同一原始结果重 Viz，不重跑、不猜旧 summary、不改变上游数据。
```

