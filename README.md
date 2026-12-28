# DataScope-MAS：大数据全链路多智能体排障与每日巡检系统

> **基于 LangGraph 的确定性状态机 + 领域多智能体协作架构**，面向 6 层大数据链路（网管侧 → 原始 `.SIG` 文件 → 采集容器 → 二进制解析/Hadoop入库 → Spark PA/CarbonData → 顶层特性 Web 展示表）实现自动化根因定位（RCA）、影响面评估与每日定时巡检告警收敛。

## 核心亮点

1. **6 层 N:M 血缘图谱建模（NetworkX DAG）**
   - 完整还原 `L1 网管侧 -> L2 采集服务器 {SiteID}_{Ts}_{Rand}_.SIG -> L3 采集容器 -> L4 解析/Hadoop -> L5 Spark PA/CarbonData -> L6 顶层特性天/小时表` 链路。
   - 真实建模多特性共享底层公共表（`cd_pa_flow_agg` 被 F1/F2/F5 共享；`cd_pa_kpi_agg` 被 F2/F3 共享）。
2. **智能剪枝定界策略（拒绝 6 层暴力遍历）**
   - **共因快速定界（Sibling Correlation）**：单特性异常时同步核查兄弟特性，若兄弟健康直接锁定 L6 特性容器，1 跳完成定位（剪枝率 83.3%）。
   - **二分定界（Binary Search）**：公共层异常优先探查 L4/L5 中点，L4 正常而 L5 异常直接跳过 L1~L3（剪枝率 50%）。
   - **单站点快速通道（Site Fast Path）**：单站点缺失自动直达 L2 `.SIG` 与 L1 网管核查（剪枝率 50%）。
3. **防幻觉首错边界校验者（First-Fail Boundary Critic）**
   - Verifier Agent 强制核验“根因层存在工具实证异常 **且** 直接上游已证正常”，不闭合自动回退补查，杜绝 LLM 胡编根因。
4. **两阶段每日巡检与血缘告警收敛**
   - **Stage 1（零 LLM 成本）**：纯规则与 7 日基线 $3\sigma$ 统计扫描全部 8 张 Web 天/小时表，健康态 0 Token 消耗。
   - **Stage 2（LCA 告警收敛）**：按共享血缘聚类合并公共层故障（如 5 表异常收敛为 1 起 Spark 根因，收敛率 80%），同时精准拆分复合故障（L5+L6 拆分为 2 起独立根因）。
5. **高仿真 6 层沙箱 + 11 类混沌故障注入 + 离线评测基准**
   - 内置 OpenAI 兼容接口（支持 OpenAI/DeepSeek/Qwen/Gemini/Ollama）及 **离线 Deterministic Mock LLM 模式**，零成本复现全套演示与自动化评测。

---

## 快速开始

### 1. 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
```

### 2. 配置环境变量（可选）

默认以 `DATASCOPE_LLM_MODE=mock` 离线运行（无需 API Key）。如需接入真实大模型，复制 `.env.example` 为 `.env` 并填入：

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

### 5. 运行自动化测试与 12 场景 Benchmark 评测

```powershell
# 运行全量单元测试与集成测试
.\.venv\Scripts\pytest.exe -v

# 运行 12 场景自动化评测并输出 Scorecard
.\.venv\Scripts\python.exe eval\run_benchmark.py
```
