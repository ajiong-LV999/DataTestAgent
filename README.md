# DataScope-MAS：大数据全链路多智能体排障与每日巡检系统

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20SSE-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-23%2F23%20Passed-22c55e)
![Benchmark](https://img.shields.io/badge/RCA%20Accuracy-100%25%20(15%2F15)-4f8cff)

> **确定性图编排（Deterministic Graph）+ 领域多智能体推理（Domain Multi-Agent）+ 表/字段双层血缘剪枝（Table & Column-Level Lineage Pruning）+ 首错边界校验（First-Fail Boundary Critic）**
>
> 面向 6 层大数据链路（网管侧 → 原始 `.SIG` 文件 → 采集容器 → 二进制解析/Hadoop入库 → Spark PA/CarbonData → 顶层特性 Web 展示表）实现自动化根因定位（RCA）、影响面评估与每日定时巡检告警收敛。完整架构设计说明详见 [docs/architecture.md](docs/architecture.md)。

---

## 1. 系统总体架构图

```mermaid
flowchart TB
    subgraph Interface["接入与展示层 (Interface Layer)"]
        CLI["Rich CLI 交互终端"]
        API["FastAPI (REST + SSE 流式输出)"]
        UI["Web 排障控制台 (故障注入/实时轨迹/巡检)"]
        CRON["APScheduler 每日定时巡检引擎"]
    end

    subgraph Orchestration["多智能体编排核心 (LangGraph StateGraph)"]
        SUP["Supervisor / Triage Agent\n(意图解析 · 血缘定界策略 · 任务调度)"]

        subgraph Specialists["领域专家智能体 (Domain Specialists)"]
            A_L6["L6 Feature & Serving Agent\n(Web表基线 · 兄弟共因 · 特性容器)"]
            A_L45["L4/L5 Compute & Storage Agent\n(Spark PA · CarbonData · Hadoop/解析)"]
            A_L13["L1~L3 Collection & Source Agent\n(采集容器 · .SIG原始文件 · 网管队列)"]
            A_KB["KB & SOP Agent\n(BM25 + 向量混合检索 RAG)"]
        end

        VER["Evidence Verifier & Reporter (Critic)\n(首错边界闭合校验 · 幻觉拦截 · 影响面评估)"]
    end

    subgraph Infra["能力底座与治理层 (Tooling & LLMOps)"]
        LIN["血缘图谱引擎 (NetworkX DAG)"]
        TOOLS["只读诊断工具集\n(Pydantic强类型 · 调用预算 · 证据ID)"]
        RAG["混合检索 SOP/案例库 (RRF)"]
        OBS["可观测与评测体系\n(JSON Trace · 12场景Benchmark)"]
    end

    subgraph TargetEnv["高仿真大数据目标环境 (Mock Platform & Chaos Engine)"]
        SQLITE["SQLite (NMS/采集/Hadoop/Spark/Carbon/Web表)"]
        FS["本地文件系统 ({SiteID}_{Ts}_{Rand}_.SIG · JSONL日志)"]
        CHAOS["混沌故障注入引擎 (14类故障 + 健康基线)"]
    end

    CLI & API & UI & CRON --> SUP
    SUP --> A_L6 & A_L45 & A_L13 & A_KB
    A_L6 & A_L45 & A_L13 --> SUP
    A_KB --> VER
    VER -->|"首错边界未闭合 -> 回退补查"| SUP

    SUP & Specialists & VER --> LIN & TOOLS & RAG & OBS
    TOOLS --> SQLITE & FS
    CHAOS -.->|"注入故障并沿血缘级联传播"| SQLITE & FS
```

---

## 2. 6 层数据血缘与「表级 + 字段/指标级」双层拓扑

系统不仅建模了**表级 N:M 依赖**（`cd_pa_flow_agg` 被 F1/F2/F5 共享，`cd_pa_kpi_agg` 被 F2/F3 共享），还建模了**字段/指标级血缘**（Web 指标列 ← Carbon 列 ← Spark PA 公式 ← Hadoop 原始字段 ← `.SIG` 二进制 TLV/IE 标签 ← 网管侧 IE 采集开关），可精准定位“全链路作业绿灯且表总行数正常，仅某指标列静默全空”的深水区故障：

```mermaid
flowchart LR
    subgraph L1["L1 网管侧 (NMS)"]
        NMS["nms_gateway\n数据生成 · 发送队列 · IE采集开关"]
    end

    subgraph L2["L2 原始文件层"]
        SIG["raw_sig_landing\n{SiteID}_{Ts}_{Rand}_.SIG\n(含 TLV IE: 0x1001/0x1002/0x2004/0x3001)"]
    end

    subgraph L3["L3 采集服务容器"]
        COL["sig-collector-svc\n定时拉取 · 积压延迟监控"]
    end

    subgraph L4["L4 解析与入库容器"]
        PAR["sig-parser-hdfs-svc\n二进制解码 · HDFS字段非空率"]
    end

    subgraph L5["L5 Spark PA 汇聚与 CarbonData"]
        CD1["cd_pa_flow_agg\ndl_bytes / rtt_ms / video_stall_cnt"]
        CD2["cd_pa_kpi_agg\ndrop_call_cnt"]
        CD3["cd_pa_rf_agg\n射频覆盖汇聚表"]
    end

    subgraph L6["L6 顶层特性容器与 Web 表"]
        F1["F1 站点流量分析\ndm_traffic_hour (dl_throughput)"]
        F2["F2 用户体验QoE\ndm_qoe_hour (video_stall, avg_rtt)"]
        F3["F3 告警根因统计\ndm_alarm_hour (drop_call_rate)"]
        F4["F4 站点覆盖评估\ndm_coverage_day"]
        F5["F5 异常话单审计\ndm_cdr_hour (avg_rtt)"]
    end

    NMS --> SIG --> COL --> PAR
    PAR --> CD1 & CD2 & CD3
    CD1 --> F1 & F2 & F5
    CD2 --> F2 & F3
    CD3 --> F4
```

---

## 3. LangGraph 状态机与智能剪枝策略

摒弃低效的 6 层线性遍历，Supervisor 根据血缘图谱与首轮探查结果动态选择最优剪枝路径：

```mermaid
flowchart TD
    START(["用户输入自然语言问题 / 巡检触发"]) --> SUP["Supervisor: 意图解析 + 血缘查询"]
    SUP -->|"信息缺失"| CLARIFY["输出追问澄清"]
    SUP -->|"解析成功"| L6["L6 特性专家: 查目标Web表 + 兄弟特性表"]

    L6 --> CHECK_L6{"L6 探查结论?"}
    CHECK_L6 -->|"目标表健康"| HEALTHY["直接返回健康结论\n(跳过 L1~L5, 剪枝 83.3%)"]
    CHECK_L6 -->|"仅目标特性异常\n兄弟特性全健康"| L6_BUG["锁定 L6 特性容器\n(跳过 L1~L5, 剪枝 83.3%)"]
    CHECK_L6 -->|"单站点缺失\n(Site Fast Path)"| L13_FAST["L1~L3 专家: 直探 L2 .SIG & L1 网管\n(跳过 L3~L5, 剪枝 50%)"]
    CHECK_L6 -->|"表总行数正常但某指标静默全空\n(Metric Lineage Drilldown)"| L45
    CHECK_L6 -->|"兄弟特性同步异常\n(Binary Search)"| L45["L4/L5 专家: 二分探查 Carbon/Spark & Hadoop\n(支持表级分区 + 列级空值率/公式检查)"]

    L45 --> CHECK_L45{"L4 Hadoop 是否正常?"}
    CHECK_L45 -->|"L4正常 & L5异常"| L5_ROOT["锁定 L5 Spark/Carbon\n(剪枝跳过 L1~L3, 剪枝 50%)"]
    CHECK_L45 -->|"L4解析/HDFS报错"| L13_L3["核查 L3 采集容器闭合 L4 边界\n(跳过 L1~L2, 剪枝 33.3%)"]
    CHECK_L45 -->|"L4上游无输入"| L13_SRC["L1~L3 专家: 探查 L2 .SIG -> L3 或 L1"]

    L6_BUG & L5_ROOT & L13_FAST & L13_L3 & L13_SRC --> KB["KB/SOP 专家: 混合 RAG 召回历史案例与修复方案"]
    KB --> VER["Verifier Critic: 核验首错边界 & 计算影响面"]
    VER -->|"边界未闭合 (retry < 1)"| SUP
    VER -->|"校验通过 ✓"| REPORT(["输出带证据ID的结构化 RCA 报告 + Trace落盘"])
```

---

## 4. 典型排障协作时序（L5 公共表数据倾斜 OOM）

```mermaid
sequenceDiagram
    actor User as 测试/开发/维护
    participant SUP as Supervisor Agent
    participant LIN as 血缘图谱引擎
    participant L6 as L6 特性专家
    participant L45 as L4/L5 计算存储专家
    participant KB as SOP知识库专家
    participant VER as 证据校验者 (Critic)

    User->>SUP: "流量分析今天14点的数据断了，请帮我排查"
    SUP->>LIN: 查询 F1(dm_traffic_hour) 血缘与兄弟特性
    LIN-->>SUP: 共享表 cd_pa_flow_agg; 兄弟特性 F2(QoE), F5(CDR)

    SUP->>L6: 核查 dm_traffic_hour 与兄弟表健康状态
    L6-->>SUP: [E01-E03] F1/F2/F5 14点均断流(0行) -> 排除单特性问题

    SUP->>L45: 二分探查 L5(cd_pa_flow_agg) & L4(Hadoop入库)
    L45-->>SUP: [E04] L5 Spark PA OOM(DATA_SKEW); [E05] L4 Hadoop入库正常(88998行)

    Note over SUP,L45: L4正常 -> L5异常，剪枝跳过 L1/L2/L3 (省去50%层级探查)

    SUP->>KB: 检索 Spark PA OOM / DATA_SKEW SOP
    KB-->>SUP: Top1: SOP-L5-001 (开启AQE/加盐打散/补算)

    SUP->>VER: 提交证据链 [E01..E05] 校验首错边界与影响面
    VER-->>User: 输出 RCA 报告: L5/cd_pa_flow_agg | 影响面: F1,F2,F5 | 责任团队: Spark计算团队
```

---

## 5. 15 场景自动化评测结果（Benchmark Scorecard）

运行 `python eval/run_benchmark.py` 对全部 14 类故障注入场景（含表级断流、字段级静默空值、采集积压延迟、复合故障）+ 健康基线及 6 类每日巡检场景进行量化评测：

| 评测指标 | 实测结果 | 说明 |
| :--- | :---: | :--- |
| **Top-1 根因层级准确率** | **100.0%** (15/15) | 覆盖 L1~L6 全链路表级与指标/字段级故障 |
| **根因组件 & 故障类型精确命中率** | **100.0%** (15/15) | 精准区分网管 IE 字段缺失、Spark PA 指标公式缺陷、采集器积压延迟等 14 类细粒度故障 |
| **首错边界闭合校验率 / 证据无幻觉率** | **100.0%** (15/15) | 每条结论均绑定真实工具证据 ID 且验证上游正常边界 |
| **影响面（Blast Radius）平均 F1** | **1.0000** | 字段级精准评估（如 `cd_pa_flow_agg.rtt_ms` 公式出错精准锁定 F2/F5、排除同表 F1） |
| **平均跳数剪枝率（对比 6 层线性遍历）** | **39.3%** | L6 隔离故障剪枝 **83.3%**，L5 共享表/公式缺陷与单站点故障剪枝 **50.0%** |
| **每日巡检 Stage 1 LLM 消耗** | **0 次** | 同步扫描表行数基线与列空值率，健康态零 Token 消耗 |
| **每日巡检告警收敛能力** | **100.0% 通过 (6/6)** | L5 共享表 `5表→1根因 (80%)`；L3 公共故障 `8表→1根因 (87.5%)`；静默指标公式故障 `2表→1根因 (50%)`；复合故障精准拆分为 `2起独立根因` |

---

## 6. 工程目录结构

```text
DataAgent/
├── config/
│   ├── lineage.yaml                # 6层数据血缘配置(8站点/3共享Carbon表/5特性/8张Web表)
│   └── sop_knowledge.json          # 11类历史故障案例与可执行 SOP 知识库
├── docs/
│   └── architecture.md             # 完整系统框架与功能设计文档
├── src/datascope/
│   ├── core/                       # 配置、Pydantic领域模型、OpenAI兼容/Mock LLM、Trace审计
│   ├── lineage/                    # NetworkX 血缘图谱引擎(上游/兄弟/影响面/LCA聚类)
│   ├── simulator/                  # 6层高仿真数据生成器 + 11类混沌故障注入引擎
│   ├── tools/                      # L1~L6 只读诊断工具集(证据ID、超时与预算护栏)
│   ├── knowledge/                  # BM25 + 向量 RRF 混合检索 SOP 模块
│   ├── agents/                     # LangGraph 状态定义 + 6节点多智能体编排图
│   ├── patrol/                     # 两阶段每日定时巡检与告警收敛引擎(APScheduler)
│   ├── api/                        # FastAPI (REST + SSE流式) + 单页暗色 Web 控制台
│   └── cli.py                      # Rich 交互式命令行入口
├── eval/
│   └── run_benchmark.py            # 15场景自动化评测与 Scorecard 生成脚本
└── tests/                          # 23个单元测试、端到端与 API 集成测试 (pytest)
```

---

## 7. 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

### 2. 配置大模型 API（可选）

默认以 `DATASCOPE_LLM_MODE=mock` 离线运行（无需 API Key，零成本跑通全部功能与评测）。如需接入真实大模型（支持 OpenAI / DeepSeek / 通义千问 / Gemini / Ollama 等任意 OpenAI 兼容接口），复制 `.env.example` 为 `.env`：

```env
DATASCOPE_LLM_MODE=openai
DATASCOPE_LLM_API_KEY=sk-xxx
DATASCOPE_LLM_BASE_URL=https://api.deepseek.com/v1
DATASCOPE_LLM_MODEL=deepseek-chat
```

### 3. CLI 快速体验

```powershell
# 初始化健康态 6 层模拟大数据平台
.\.venv\Scripts\datascope.exe init

# 查看全部 11 类混沌故障场景
.\.venv\Scripts\datascope.exe scenarios

# 注入场景 SC08（L5 Spark PA 数据倾斜 OOM，同时影响 F1/F2/F5）
.\.venv\Scripts\datascope.exe inject SC08_SPARK_OOM_SKEW

# 自然语言触发多智能体排查
.\.venv\Scripts\datascope.exe ask "流量分析今天14点的数据断了，请帮我排查"

# 执行每日定时巡检与血缘告警收敛
.\.venv\Scripts\datascope.exe patrol
```

### 4. 启动 Web 控制台（FastAPI + SSE 实时流式排查）

```powershell
.\.venv\Scripts\datascope.exe serve --port 8000
# 浏览器访问 http://127.0.0.1:8000
```

### 5. 运行全量测试与 12 场景 Benchmark 评测

```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe eval\run_benchmark.py
```
