"""Strict Pydantic v2 domain models for DataScope-MAS."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class LayerId(str, Enum):
    L1_NMS = "L1_NMS"
    L2_RAW_SIG = "L2_RAW_SIG"
    L3_COLLECTOR = "L3_COLLECTOR"
    L4_PARSER_HADOOP = "L4_PARSER_HADOOP"
    L5_SPARK_CARBON = "L5_SPARK_CARBON"
    L6_FEATURE_SERVING = "L6_FEATURE_SERVING"

    @property
    def level(self) -> int:
        return {
            LayerId.L1_NMS: 1,
            LayerId.L2_RAW_SIG: 2,
            LayerId.L3_COLLECTOR: 3,
            LayerId.L4_PARSER_HADOOP: 4,
            LayerId.L5_SPARK_CARBON: 5,
            LayerId.L6_FEATURE_SERVING: 6,
        }[self]

    @property
    def display_name(self) -> str:
        return {
            LayerId.L1_NMS: "L1 网管侧数据生成与发送",
            LayerId.L2_RAW_SIG: "L2 采集服务器原始.SIG文件层",
            LayerId.L3_COLLECTOR: "L3 数据采集服务容器",
            LayerId.L4_PARSER_HADOOP: "L4 二进制解析与Hadoop入库容器",
            LayerId.L5_SPARK_CARBON: "L5 Spark PA汇聚与CarbonData层",
            LayerId.L6_FEATURE_SERVING: "L6 顶层特性服务与Web表层",
        }[self]


class QueryIntent(BaseModel):
    raw_query: str
    target_feature_id: str | None = None
    target_feature_name: str | None = None
    target_table: str | None = None
    target_metric_id: str | None = None
    target_metric_name: str | None = None
    site_id: str | None = None
    target_date: str | None = None  # YYYY-MM-DD
    target_hour: str | None = None  # YYYY-MM-DD HH:00
    granularity: Literal["hour", "day"] = "hour"
    symptom_hint: str = "anomaly"  # outage / drop / delay / site_missing / metric_null / anomaly
    needs_clarification: bool = False
    clarification_question: str | None = None


class EvidenceItem(BaseModel):
    evidence_id: str
    layer: LayerId
    component: str
    tool_name: str
    status: Literal["normal", "anomaly", "warning", "error"]
    summary: str
    fault_hint: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    raw_snippet: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class ToolResult(BaseModel):
    success: bool
    tool_name: str
    evidence: EvidenceItem
    latency_ms: float = 0.0
    error: str | None = None


class SOPMatch(BaseModel):
    case_id: str
    layer: str
    fault_type: str
    title: str
    score: float
    root_cause_pattern: str
    remediation_steps: list[str] = Field(default_factory=list)
    owner_team: str


class ImpactScope(BaseModel):
    is_public_component_issue: bool = False
    affected_features: list[str] = Field(default_factory=list)
    affected_tables: list[str] = Field(default_factory=list)
    affected_metrics: list[str] = Field(default_factory=list)
    affected_sites: list[str] = Field(default_factory=list)
    healthy_sibling_features: list[str] = Field(default_factory=list)


class DiagnosisMetrics(BaseModel):
    total_latency_ms: float = 0.0
    tool_calls_count: int = 0
    llm_calls_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    layers_checked_count: int = 0
    hop_reduction_pct: float = 0.0


class RootCauseReport(BaseModel):
    incident_id: str
    trace_id: str
    query: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    status: Literal["resolved", "healthy", "needs_clarification", "inconclusive"] = "resolved"
    root_cause_layer: LayerId | None = None
    root_cause_component: str | None = None
    fault_type: str | None = None
    confidence: float = 0.0
    first_fail_boundary_verified: bool = False
    boundary_explanation: str = ""
    summary: str = ""
    impact_scope: ImpactScope = Field(default_factory=ImpactScope)
    owner_team: str = ""
    evidence_chain: list[EvidenceItem] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    matched_sops: list[SOPMatch] = Field(default_factory=list)
    remediation_steps: list[str] = Field(default_factory=list)
    strategy_used: str = ""
    layers_checked: list[str] = Field(default_factory=list)
    layers_pruned: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    metrics: DiagnosisMetrics = Field(default_factory=DiagnosisMetrics)

    def to_markdown(self) -> str:
        """Render a clean human-readable RCA report in Markdown."""
        if self.status == "needs_clarification":
            return f"### 需要补充排查信息\n\n{self.clarification_question}"
        if self.status == "healthy":
            lines = [
                f"### 排障结论：目标数据健康正常 (`{self.incident_id}`)",
                "",
                f"- **查询问题**: {self.query}",
                f"- **摘要**: {self.summary}",
                f"- **校验耗时**: {self.metrics.total_latency_ms:.1f} ms | 工具调用: {self.metrics.tool_calls_count} 次",
            ]
            return "\n".join(lines)

        layer_text = self.root_cause_layer.display_name if self.root_cause_layer else "未知层级"
        lines = [
            f"### 数据根因排查报告 (`{self.incident_id}`)",
            "",
            f"- **根因层级**: `{self.root_cause_layer.value if self.root_cause_layer else 'UNKNOWN'}` ({layer_text})",
            f"- **根因组件**: `{self.root_cause_component}`",
            f"- **故障类型**: `{self.fault_type}`",
            f"- **置信度**: `{self.confidence * 100:.1f}%` | **首错边界校验**: `{'已闭合 ✓' if self.first_fail_boundary_verified else '未完全闭合'}`",
            f"- **责任团队**: {self.owner_team}",
            f"- **排查策略**: `{self.strategy_used}` (已查层级: {', '.join(self.layers_checked) or '无'} | 剪枝跳过: {', '.join(self.layers_pruned) or '无'})",
            "",
            "#### 1. 根因综述与首错边界证明",
            self.summary,
            "",
            f"> **首错边界说明**: {self.boundary_explanation}",
            "",
            "#### 2. 影响面评估 (Blast Radius)",
            f"- **是否公共组件故障**: {'是' if self.impact_scope.is_public_component_issue else '否（单特性隔离故障）'}",
            f"- **受影响特性**: {', '.join(self.impact_scope.affected_features) or '无'}",
            f"- **受影响 Web 表**: {', '.join(self.impact_scope.affected_tables) or '无'}",
            f"- **受影响站点**: {', '.join(self.impact_scope.affected_sites) or '全网/多站点'}",
            "",
            "#### 3. 完整证据链 (Evidence Chain)",
        ]
        for ev in self.evidence_chain:
            badge = {"normal": "正常", "anomaly": "异常", "warning": "告警", "error": "错误"}[
                ev.status
            ]
            lines.append(
                f"- `[{ev.evidence_id}]` **{ev.layer.value}** / `{ev.component}` ({badge}): {ev.summary}"
            )
            if ev.raw_snippet:
                lines.append(f"  - 日志/指标摘录: `{ev.raw_snippet[:240]}`")

        if self.remediation_steps:
            lines.extend(["", "#### 4. 建议修复措施 (SOP)"])
            if self.matched_sops:
                top_sop = self.matched_sops[0]
                lines.append(
                    f"- 匹配知识库案例: `{top_sop.case_id}` — {top_sop.title} (匹配度: {top_sop.score:.2f})"
                )
            for step in self.remediation_steps:
                lines.append(f"- {step}")

        lines.extend(
            [
                "",
                "#### 5. 执行指标 (LLMOps)",
                f"- 端到端耗时: `{self.metrics.total_latency_ms:.1f} ms` | 工具调用: `{self.metrics.tool_calls_count}` 次 | LLM 调用: `{self.metrics.llm_calls_count}` 次 | 跳数剪枝率: `{self.metrics.hop_reduction_pct:.1f}%` | Trace ID: `{self.trace_id}`",
            ]
        )
        return "\n".join(lines)


class TraceEvent(BaseModel):
    step: int
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="milliseconds"))
    node: str
    event_type: Literal["node_enter", "node_exit", "tool_call", "llm_call", "decision", "error"]
    message: str
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiagnosisTrace(BaseModel):
    trace_id: str
    query: str
    started_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    ended_at: str | None = None
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    events: list[TraceEvent] = Field(default_factory=list)


class PatrolTableCheck(BaseModel):
    feature_id: str
    feature_name: str
    table_name: str
    granularity: str
    partition_key: str
    row_count: int
    baseline_mean: float
    baseline_std: float
    drop_ratio: float
    active_sites: int
    expected_sites: int
    missing_sites: list[str] = Field(default_factory=list)
    anomalous_metrics: list[str] = Field(default_factory=list)
    status: Literal["healthy", "anomaly"]
    anomaly_reasons: list[str] = Field(default_factory=list)


class PatrolCluster(BaseModel):
    cluster_id: str
    common_ancestor_id: str
    common_ancestor_layer: str
    tables: list[str]
    features: list[str]
    target_metric_id: str | None = None
    missing_sites: list[str] = Field(default_factory=list)
    rca_report: RootCauseReport | None = None


class PatrolReport(BaseModel):
    patrol_id: str
    run_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    target_date: str
    target_hour: str
    total_tables_checked: int
    healthy_tables_count: int
    anomalous_tables_count: int
    raw_alerts_count: int
    converged_incidents_count: int
    alert_convergence_ratio: float
    stage1_llm_calls: int = 0
    total_latency_ms: float = 0.0
    table_checks: list[PatrolTableCheck] = Field(default_factory=list)
    clusters: list[PatrolCluster] = Field(default_factory=list)
    summary: str = ""
