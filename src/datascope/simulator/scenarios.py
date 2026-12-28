"""Catalog of the 11 realistic chaos fault scenarios + healthy baseline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FaultScenarioSpec:
    id: str
    name: str
    layer: str
    component: str
    fault_type: str
    description: str
    sample_query: str
    expected_affected_features: tuple[str, ...]
    expected_site: str | None = None
    expected_metric: str | None = None
    is_compound: bool = False


FAULT_SCENARIOS: dict[str, FaultScenarioSpec] = {
    "HEALTHY": FaultScenarioSpec(
        id="HEALTHY",
        name="全链路健康基线",
        layer="NONE",
        component="none",
        fault_type="NONE",
        description="6层数据链路完全正常，所有站点和5个顶层特性表均按基线正常产出。",
        sample_query="流量分析今天14点的数据正常吗？帮我核查一下",
        expected_affected_features=(),
    ),
    "SC01_NMS_BACKLOG": FaultScenarioSpec(
        id="SC01_NMS_BACKLOG",
        name="L1 网管侧发送队列堆积",
        layer="L1_NMS",
        component="nms_gateway",
        fault_type="NMS_SEND_BACKLOG",
        description="网管侧数据生成正常，但外发通道限流导致发送队列堆积超18000条，所有特性14点数据断流。",
        sample_query="站点流量分析今天14点的数据断了，请帮我排查",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
    "SC02_NMS_SITE_STOP": FaultScenarioSpec(
        id="SC02_NMS_SITE_STOP",
        name="L1 网管侧单站点生成中断",
        layer="L1_NMS",
        component="nms_gateway",
        fault_type="NMS_SITE_GEN_STOP",
        description="站点 SITE_BJ_003 网管侧南向失联导致原始数据生成量为0，全特性缺失该站点数据。",
        sample_query="站点 SITE_BJ_003 今天14点的用户体验QoE数据缺失了，帮我查一下",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
        expected_site="SITE_BJ_003",
    ),
    "SC03_SIG_MISSING": FaultScenarioSpec(
        id="SC03_SIG_MISSING",
        name="L2 采集服务器缺失单站点.SIG文件",
        layer="L2_RAW_SIG",
        component="raw_sig_landing",
        fault_type="SIG_FILE_MISSING",
        description="网管侧已成功发送 SITE_SH_001 数据，但采集服务器目录缺失该站点14点 .SIG 原始文件。",
        sample_query="站点 SITE_SH_001 今天14点的流量分析数据没了，请定位原因",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
        expected_site="SITE_SH_001",
    ),
    "SC04_SIG_ZERO_BYTE": FaultScenarioSpec(
        id="SC04_SIG_ZERO_BYTE",
        name="L2 采集盘满导致.SIG为0字节",
        layer="L2_RAW_SIG",
        component="raw_sig_landing",
        fault_type="SIG_ZERO_BYTE_DISK_FULL",
        description="采集服务器落地盘使用率达到99%，新写入的14点 .SIG 文件均被截断为0字节。",
        sample_query="告警根因统计今天14点数据断流了，请帮忙排查",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
    "SC05_COLLECTOR_OOM": FaultScenarioSpec(
        id="SC05_COLLECTOR_OOM",
        name="L3 采集服务容器OOM卡死",
        layer="L3_COLLECTOR",
        component="collector_container",
        fault_type="COLLECTOR_CONTAINER_OOM",
        description=".SIG原始文件正常落地，但采集服务容器 sig-collector-svc 发生 OOMKilled(exit 137) 导致未采集。",
        sample_query="异常话单审计 dm_cdr_hour 今天14点没有数据，请帮我排查",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
    "SC06_PARSER_BIN_ERR": FaultScenarioSpec(
        id="SC06_PARSER_BIN_ERR",
        name="L4 二进制.SIG协议变更解析失败",
        layer="L4_PARSER_HADOOP",
        component="parser_hdfs_container",
        fault_type="PARSER_BINARY_PROTOCOL_ERROR",
        description="采集容器正常拉取 .SIG，但二进制魔数升级导致解析容器解码失败率100%，Hadoop无入库。",
        sample_query="用户体验QoE今天14点数据突然断了，帮我查下原因",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
    "SC07_HDFS_TIMEOUT": FaultScenarioSpec(
        id="SC07_HDFS_TIMEOUT",
        name="L4 Hadoop/HDFS写入超时",
        layer="L4_PARSER_HADOOP",
        component="parser_hdfs_container",
        fault_type="HDFS_WRITE_TIMEOUT",
        description="解析容器二进制解码成功，但写 Hadoop NameNode 触发 RPC 超时与 SafeModeException。",
        sample_query="站点流量分析 dm_traffic_hour 今天14点没产出数据，麻烦定位",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
    "SC08_SPARK_OOM_SKEW": FaultScenarioSpec(
        id="SC08_SPARK_OOM_SKEW",
        name="L5 Spark PA 汇聚数据倾斜 OOM",
        layer="L5_SPARK_CARBON",
        component="cd_pa_flow_agg",
        fault_type="SPARK_PA_OOM_DATA_SKEW",
        description="Hadoop入库正常，但公共表 cd_pa_flow_agg 的 Spark PA 作业因数据倾斜 OOM，波及F1/F2/F5三个特性。",
        sample_query="流量分析今天14点的数据断了，请帮我排查",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F5_CDR"),
    ),
    "SC09_CARBON_LOCK": FaultScenarioSpec(
        id="SC09_CARBON_LOCK",
        name="L5 CarbonData 表写锁冲突超时",
        layer="L5_SPARK_CARBON",
        component="cd_pa_kpi_agg",
        fault_type="CARBON_LOCK_TIMEOUT",
        description="cd_pa_kpi_agg 发生 Compaction 写锁冲突超时，导致依赖该表的 F2(QoE) 和 F3(告警) 断流。",
        sample_query="告警根因统计 dm_alarm_hour 今天14点的数据异常断了，请排查",
        expected_affected_features=("F2_QOE", "F3_ALARM"),
    ),
    "SC10_FEATURE_SQL_BUG": FaultScenarioSpec(
        id="SC10_FEATURE_SQL_BUG",
        name="L6 特性F1容器自身SQL报错",
        layer="L6_FEATURE_SERVING",
        component="F1_TRAFFIC",
        fault_type="FEATURE_SQL_SCHEMA_ERROR",
        description="公共 CarbonData 及兄弟特性 F2/F5 均正常，仅 F1(feat-traffic-svc) 新版本 SQL 字段引用报错。",
        sample_query="站点流量分析今天14点的数据断了，请帮我排查",
        expected_affected_features=("F1_TRAFFIC",),
    ),
    "SC11_COMPOUND_FAULT": FaultScenarioSpec(
        id="SC11_COMPOUND_FAULT",
        name="L5+L6 复合故障（Carbon锁超时 + F4容器宕机）",
        layer="L5_SPARK_CARBON",
        component="cd_pa_kpi_agg",
        fault_type="CARBON_LOCK_TIMEOUT",
        description="同时发生两起独立故障：cd_pa_kpi_agg 写锁超时(影响F2/F3) + F4 覆盖评估容器宕机(影响F4)。",
        sample_query="站点覆盖评估 dm_coverage_day 今天数据断了，帮我排查",
        expected_affected_features=("F2_QOE", "F3_ALARM", "F4_COVERAGE"),
        is_compound=True,
    ),
    "SC12_NMS_METRIC_IE_MISSING": FaultScenarioSpec(
        id="SC12_NMS_METRIC_IE_MISSING",
        name="L1 网管.SIG源头缺失支撑指标字段（静默空值）",
        layer="L1_NMS",
        component="nms_gateway",
        fault_type="NMS_METRIC_IE_MISSING",
        description="全链路作业成功且表总行数正常，但网管侧关闭了 QoE IE(0x2004) 上报开关，导致 .SIG 载荷缺字段、仅 F2 视频卡顿率全空。",
        sample_query="用户体验QoE表 dm_qoe_hour 的视频卡顿率 video_stall_rate 今天14点没数据了（全是空值），请帮我排查",
        expected_affected_features=("F2_QOE",),
        expected_metric="video_stall_rate",
    ),
    "SC13_SPARK_FORMULA_BUG": FaultScenarioSpec(
        id="SC13_SPARK_FORMULA_BUG",
        name="L5 Spark PA 指标计算公式缺陷（静默空值）",
        layer="L5_SPARK_CARBON",
        component="cd_pa_flow_agg",
        fault_type="SPARK_METRIC_FORMULA_BUG",
        description="Hadoop 原始 ie_rtt_ms 正常且 Spark 作业状态为 SUCCESS，但 calc_avg_rtt_ms 公式除零/映射缺陷导致 cd_pa_flow_agg.rtt_ms 全空，波及 F2/F5（同表 F1 正常）。",
        sample_query="用户体验QoE今天14点的平均时延 avg_rtt_ms 指标全是空的，但表里总条数是正常的，请排查",
        expected_affected_features=("F2_QOE", "F5_CDR"),
        expected_metric="avg_rtt_ms",
    ),
    "SC14_COLLECTOR_BACKLOG_LAG": FaultScenarioSpec(
        id="SC14_COLLECTOR_BACKLOG_LAG",
        name="L3 采集服务容器积压延迟（进程存活但严重滞后）",
        layer="L3_COLLECTOR",
        component="collector_container",
        fault_type="COLLECTOR_BACKLOG_LAG",
        description="原始 .SIG 完整且采集容器 RUNNING 未崩溃，但线程池阻塞导致 24 个文件积压、延迟 4200 秒，下游全特性条数骤降。",
        sample_query="流量分析今天14点数据严重延迟且条数骤降，请帮我排查",
        expected_affected_features=("F1_TRAFFIC", "F2_QOE", "F3_ALARM", "F4_COVERAGE", "F5_CDR"),
    ),
}
