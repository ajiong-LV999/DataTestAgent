# DataScope-MAS 系统框架与功能设计文档

> **核心理念**：**确定性图编排（Deterministic Graph）+ 领域多智能体推理（Domain Multi-Agent）+ 血缘驱动剪枝（Lineage-Guided Pruning）+ 证据链强校验（Grounded Verification）**。

---

## 1. 业务背景与 6 层数据血缘建模

### 1.1 痛点抽象
在大数据平台中，当顶层 Web 展示表出现**数据断流、条数骤降、延迟或单站点缺失**时，排查路径高度依赖人工跨团队接力（测试 → 特性开发 → Spark 公共组件 → 采集/解析 → 网管侧），平均定位耗时（MTTD）长；且由于**多个特性复用底层公共表（N:M 血缘依赖）**，一旦公共组件故障，极易引发多特性同时告警（告警风暴）。

### 1.2 全链路 6 层数据流与共享表建模
自底向上覆盖完整 6 层数据链路：
1. **L1 网管侧（NMS）**：数据生成与发送网关，监控各站点生成量、发送量与发送队列堆积。
2. **L2 采集服务器原始文件层**：落地原始文件命名规范 `{SiteID}_{YYYYMMDDHHMMSS}_{Random}_.SIG`，监控文件完整性、0 字节截断、魔数版本与磁盘水位。
3. **L3 数据采集服务容器**：`sig-collector-svc` 定时拉取 `.SIG` 文件，监控容器健康、OOM 重启与采集延迟。
4. **L4 二进制解析与 Hadoop 入库容器**：`sig-parser-hdfs-svc` 解码二进制 `.SIG` 并写入 HDFS 分区，区分“二进制协议解码失败”与“HDFS NameNode 写入超时”。
5. **L5 Spark PA 汇聚与 CarbonData 层**：将 Hadoop 明细汇聚至 3 张共享 CarbonData 公共表（`cd_pa_flow_agg`、`cd_pa_kpi_agg`、`cd_pa_rf_agg`），监控 Spark OOM 数据倾斜与 CarbonData 写锁冲突。
6. **L6 顶层特性服务容器与 Web 展示层**：5 个顶层特性消费 CarbonData 产出天表/小时表，其中：
   - `cd_pa_flow_agg` 被 `F1 站点流量分析`、`F2 用户体验QoE`、`F5 异常话单审计` 共享；
   - `cd_pa_kpi_agg` 被 `F2 用户体验QoE`、`F3 告警根因统计` 共享；
   - `cd_pa_rf_agg` 供 `F4 站点覆盖评估` 独立使用。

---

## 2. 多智能体架构与关键工程设计

### 2.1 智能体职责划分（1 总控 + 4 领域专家 + 1 校验者）

| 智能体节点 | 职责范围 | 核心设计价值 |
| :--- | :--- | :--- |
| **Supervisor / Triage Agent** | 自然语言槽位解析、血缘查询、动态选择剪枝策略、调度专家节点 | 统一控制状态机流转，限制最大步数防死循环 |
| **L6 Feature & Serving Agent** | 核查目标 Web 表 7 日基线 $3\sigma$ 异常、并行核查兄弟特性表、排查特性容器日志 | 实现共因快速定界与单站点异常自动感知 |
| **L4/L5 Compute & Storage Agent** | 探查 CarbonData/Spark PA 作业状态与 Hadoop/二进制解析入库分区 | 作为 6 层管线的二分中点，命中 L5 故障直接剪枝 L1~L3 |
| **L1~L3 Collection & Source Agent** | 核查采集容器、正则扫描物理 `.SIG` 文件、检测网管生成与发送队列堆积 | 精准界定 L1 网管、L2 原始文件与 L3 采集容器边界 |
| **KB & SOP Agent** | 基于 BM25 + 向量 RRF 混合检索历史故障案例库与修复 SOP | 输出可落地的分步排障与补数建议 |
| **Evidence Verifier & Reporter** | 首错边界闭合校验（Critic）、基于血缘计算影响面、合成带证据 ID 的 RCA 报告 | 杜绝 LLM 无依据断言，边界未闭合自动触发回退补查 |

### 2.2 三大核心算法机制

1. **共因快速定界（Sibling Correlation）**
   - 排查特性 F1 时同步检查共享同一 CarbonData 表的兄弟特性 F2/F5。若兄弟均正常，直接锁定 L6 特性容器，跳过 L1~L5（剪枝率 83.3%）。
2. **管线二分定界（Binary Search）**
   - 兄弟同步异常说明故障在公共层，直接跃迁至中点 L4/L5：若 L4 Hadoop 正常而 L5 Spark/Carbon 异常，根因严格收敛于 L5，剪枝跳过 L1~L3（剪枝率 50%）。
3. **两阶段巡检与血缘告警收敛（Alert Convergence）**
   - **Stage 1**：纯规则与统计学基线扫描全部 8 张 Web 表，健康态 **0 LLM 调用**。
   - **Stage 2**：将异常表映射到血缘 DAG 求解最小公共祖先（LCA）聚类——公共表故障收敛为 1 起根因（如 5 表异常收敛为 1 起，抑制率 80%），而独立复合故障（如 `cd_pa_kpi_agg` + `F4_COVERAGE`）精准拆分为 2 起独立根因，避免误合并。

---

## 3. 14 类混沌故障场景清单（覆盖表级断流 + 字段级静默数据损坏 + 积压延迟 + 复合故障）

| 场景 ID | 故障层级 | 根因组件 | 故障类型 | 考察要点 |
| :--- | :--- | :--- | :--- | :--- |
| `SC01_NMS_BACKLOG` | L1 | `nms_gateway` | `NMS_SEND_BACKLOG` | 区分生成正常与发送队列堆积 |
| `SC02_NMS_SITE_STOP` | L1 | `nms_gateway` | `NMS_SITE_GEN_STOP` | 单站点快速通道定位源头中断 |
| `SC03_SIG_MISSING` | L2 | `raw_sig_landing` | `SIG_FILE_MISSING` | 区分 L1 已发 vs L2 落地缺失 |
| `SC04_SIG_ZERO_BYTE` | L2 | `raw_sig_landing` | `SIG_ZERO_BYTE_DISK_FULL` | 校验 `.SIG` 文件大小与磁盘满 |
| `SC05_COLLECTOR_OOM` | L3 | `collector_container` | `COLLECTOR_CONTAINER_OOM` | L2 完整但 L3 容器 OOM 未采集 |
| `SC06_PARSER_BIN_ERR` | L4 | `parser_hdfs_container` | `PARSER_BINARY_PROTOCOL_ERROR` | 识别 `.SIG` 魔数协议不兼容 |
| `SC07_HDFS_TIMEOUT` | L4 | `parser_hdfs_container` | `HDFS_WRITE_TIMEOUT` | 区分解码成功与 HDFS 写入超时 |
| `SC08_SPARK_OOM_SKEW` | L5 | `cd_pa_flow_agg` | `SPARK_PA_OOM_DATA_SKEW` | 共因定界 + 影响面 F1/F2/F5 + 跳过 L1~L3 |
| `SC09_CARBON_LOCK` | L5 | `cd_pa_kpi_agg` | `CARBON_LOCK_TIMEOUT` | 识别共享表写锁冲突并匹配 SOP |
| `SC10_FEATURE_SQL_BUG` | L6 | `F1_TRAFFIC` | `FEATURE_SQL_SCHEMA_ERROR` | 兄弟表正常直接 1 跳锁定 L6 |
| `SC11_COMPOUND_FAULT` | L5+L6 | `cd_pa_kpi_agg` + `F4_COVERAGE` | 复合故障 | 巡检精准拆分 2 起独立根因 |
| `SC12_NMS_METRIC_IE_MISSING` | L1 | `nms_gateway` | `NMS_METRIC_IE_MISSING` | **静默指标空值**：全链路绿灯，解码物理 `.SIG` 确认缺失 IE `0x2004`，溯源网管模板关闭 |
| `SC13_SPARK_FORMULA_BUG` | L5 | `cd_pa_flow_agg` | `SPARK_METRIC_FORMULA_BUG` | **Spark 公式缺陷**：Hadoop `ie_rtt_ms` 正常 → Carbon `rtt_ms` 全空，精准定界仅波及 F2/F5（排除同表 F1） |
| `SC14_COLLECTOR_BACKLOG_LAG` | L3 | `collector_container` | `COLLECTOR_BACKLOG_LAG` | **采集器积压延迟**：容器 RUNNING 未崩，但 24 文件积压/延迟 4200s 致下游骤降 |
