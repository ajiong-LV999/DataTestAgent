"""
LangGraph Multi-Agent Orchestrator for DataScope-MAS.

Graph Topology:
  START -> supervisor_triage
        -> conditional_edge ->
             - l6_feature_agent      (L6 Web Tables, Sibling Correlation, Feature Container)
             - l45_compute_agent     (L5 Spark PA / CarbonData + L4 Parser / Hadoop)
             - l13_collection_agent  (L3 Collector + L2 Raw .SIG + L1 NMS)
             - kb_sop_agent          (Hybrid BM25+Vector SOP & Incident RAG)
             - verifier_reporter     (First-Fail Boundary Critic + Report Synthesis)
        -> specialists loop back to supervisor_triage
        -> verifier_reporter -> (retry -> supervisor_triage) OR END
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from datascope.agents.state import TroubleshootingState
from datascope.core.config import Settings, get_settings
from datascope.core.llm import LLMClient
from datascope.core.models import (
    DiagnosisMetrics,
    EvidenceItem,
    ImpactScope,
    LayerId,
    QueryIntent,
    RootCauseReport,
    SOPMatch,
)
from datascope.core.tracer import EventCallback, TraceRecorder
from datascope.knowledge.rag import SOPKnowledgeBase
from datascope.lineage.engine import LineageEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.tools.diagnostic_tools import DiagnosticToolkit

ALL_LAYERS_ORDER = [
    LayerId.L1_NMS.value,
    LayerId.L2_RAW_SIG.value,
    LayerId.L3_COLLECTOR.value,
    LayerId.L4_PARSER_HADOOP.value,
    LayerId.L5_SPARK_CARBON.value,
    LayerId.L6_FEATURE_SERVING.value,
]

SITE_REGEX = re.compile(r"\b(SITE_[A-Z]{2}_\d{3})\b", re.IGNORECASE)
DATE_REGEX = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
HOUR_REGEX = re.compile(r"(?:(\d{1,2})\s*(?:点|时|:00))")


class DataTroubleshootingOrchestrator:
    """Compiles and runs the LangGraph multi-agent troubleshooting state machine."""

    def __init__(
        self,
        settings: Settings | None = None,
        lineage: LineageEngine | None = None,
        knowledge_base: SOPKnowledgeBase | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.lineage = lineage or LineageEngine(self.settings.lineage_path)
        self.kb = knowledge_base or SOPKnowledgeBase(self.settings.sop_knowledge_path)
        self.llm = llm_client or LLMClient(self.settings)
        self.simulator = BigDataSimulator(self.settings, self.lineage)

    def diagnose(
        self,
        query: str,
        on_event: EventCallback | None = None,
        persist_trace: bool = True,
    ) -> RootCauseReport:
        """Run end-to-end multi-agent RCA for a user query and return a validated RootCauseReport."""
        self.simulator.ensure_initialized()
        toolkit = DiagnosticToolkit(self.settings, self.lineage)
        tracer = TraceRecorder(
            query=query, on_event=on_event, trace_dir=self.settings.trace_dir
        )
        t_start = time.perf_counter()

        graph = self._build_graph(toolkit, tracer)
        initial_state: TroubleshootingState = {
            "query": query,
            "evidence": [],
            "layers_checked": [],
            "layer_status": {},
            "anomalous_siblings": [],
            "healthy_siblings": [],
            "step_count": 0,
            "verification_retry": 0,
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

        final_state = graph.invoke(
            initial_state,
            config={"recursion_limit": self.settings.max_graph_steps + 10},
        )
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        tracer.add_tokens(
            final_state.get("prompt_tokens", 0),
            final_state.get("completion_tokens", 0),
        )
        tracer.finish(persist=persist_trace)

        report_dict = final_state["final_report"]
        report = RootCauseReport.model_validate(report_dict)
        report.trace_id = tracer.trace_id
        report.metrics.total_latency_ms = total_ms
        report.metrics.tool_calls_count = toolkit.tool_calls_count
        report.metrics.llm_calls_count = final_state.get("llm_calls", 0)
        report.metrics.prompt_tokens = final_state.get("prompt_tokens", 0)
        report.metrics.completion_tokens = final_state.get("completion_tokens", 0)
        return report

    def _build_graph(self, toolkit: DiagnosticToolkit, tracer: TraceRecorder):
        builder = StateGraph(TroubleshootingState)

        builder.add_node("supervisor_triage", lambda s: self._supervisor_node(s, toolkit, tracer))
        builder.add_node("l6_feature_agent", lambda s: self._l6_feature_node(s, toolkit, tracer))
        builder.add_node("l45_compute_agent", lambda s: self._l45_compute_node(s, toolkit, tracer))
        builder.add_node("l13_collection_agent", lambda s: self._l13_collection_node(s, toolkit, tracer))
        builder.add_node("kb_sop_agent", lambda s: self._kb_sop_node(s, tracer))
        builder.add_node("verifier_reporter", lambda s: self._verifier_reporter_node(s, tracer))

        builder.add_edge(START, "supervisor_triage")

        builder.add_conditional_edges(
            "supervisor_triage",
            lambda s: s["next_agent"],
            {
                "l6_feature_agent": "l6_feature_agent",
                "l45_compute_agent": "l45_compute_agent",
                "l13_collection_agent": "l13_collection_agent",
                "kb_sop_agent": "kb_sop_agent",
                "verifier_reporter": "verifier_reporter",
            },
        )

        builder.add_edge("l6_feature_agent", "supervisor_triage")
        builder.add_edge("l45_compute_agent", "supervisor_triage")
        builder.add_edge("l13_collection_agent", "supervisor_triage")
        builder.add_edge("kb_sop_agent", "verifier_reporter")

        builder.add_conditional_edges(
            "verifier_reporter",
            lambda s: s["next_agent"],
            {
                "supervisor_triage": "supervisor_triage",
                "END": END,
            },
        )
        return builder.compile()

    # ==================================================================
    # Node 1: Supervisor / Triage Orchestrator Agent
    # ==================================================================
    def _parse_intent(
        self, query: str, toolkit: DiagnosticToolkit, state: TroubleshootingState, tracer: TraceRecorder
    ) -> QueryIntent:
        clock = toolkit.get_platform_clock()
        cur_date = clock["current_date"]
        cur_hour = clock["current_hour"]

        granularity = "day" if ("天表" in query or "_day" in query.lower()) else "hour"
        metric_meta = self.lineage.resolve_metric(query)
        feat, table = self.lineage.resolve_feature_or_table(query, granularity_hint=granularity)

        # If a metric is mentioned without an explicit feature/table, resolve from metric lineage
        if metric_meta is not None and feat is None and metric_meta.web_columns:
            wc0 = metric_meta.web_columns[0]
            feat = self.lineage.features[wc0["feature_id"]]
            table = wc0["table"]
            granularity = self.lineage.table_meta[table]["granularity"]

        # If feature only has day tables (like F4_COVERAGE), adjust granularity
        if table and table in self.lineage.table_meta:
            granularity = self.lineage.table_meta[table]["granularity"]

        site_match = SITE_REGEX.search(query)
        site_id = site_match.group(1).upper() if site_match else None

        date_match = DATE_REGEX.search(query)
        target_date = date_match.group(1) if date_match else cur_date

        hour_match = HOUR_REGEX.search(query)
        if hour_match:
            h_int = int(hour_match.group(1))
            target_hour = f"{target_date} {h_int:02d}:00"
        else:
            target_hour = cur_hour

        # If live LLM mode is enabled and deterministic match failed, let LLM extract intent
        if feat is None and self.llm.is_live_mode:
            sys_p = (
                "你是大数据排障系统的意图解析助手。请从用户问题中提取 JSON："
                '{"feature_id": "F1_TRAFFIC|F2_QOE|F3_ALARM|F4_COVERAGE|F5_CDR|null", '
                '"site_id": "SITE_XX_XXX|null", "granularity": "hour|day"}'
            )
            resp = self.llm.chat(sys_p, query, json_mode=True, fallback_content="{}")
            state["llm_calls"] = state.get("llm_calls", 0) + 1
            state["prompt_tokens"] = state.get("prompt_tokens", 0) + resp.prompt_tokens
            state["completion_tokens"] = state.get("completion_tokens", 0) + resp.completion_tokens
            parsed = self.llm.parse_json_safe(resp.content) or {}
            fid = parsed.get("feature_id")
            if fid in self.lineage.features:
                feat = self.lineage.features[fid]
                table = feat.web_tables[0]["name"]
                granularity = feat.web_tables[0]["granularity"]

        # If site_id is given without a specific feature, default to F1_TRAFFIC as top probe
        if feat is None and site_id is not None:
            feat = self.lineage.features["F1_TRAFFIC"]
            table = "dm_traffic_hour"
            granularity = "hour"

        if feat is None:
            tracer.record("supervisor_triage", "decision", "未能识别具体特性或表名，请求用户补充澄清")
            return QueryIntent(
                raw_query=query,
                target_date=target_date,
                target_hour=target_hour,
                needs_clarification=True,
                clarification_question=(
                    "请补充您要排查的**特性名称/Web表名**（例如：`流量分析 / dm_traffic_hour`、"
                    "`用户体验QoE / dm_qoe_hour`、`告警根因统计 / dm_alarm_hour`、`站点覆盖评估 / dm_coverage_day`、"
                    "`异常话单审计 / dm_cdr_hour`），或者提供具体的 **站点ID**（如 `SITE_BJ_003`）。"
                ),
            )

        symptom = (
            "metric_null"
            if metric_meta is not None
            else ("outage" if any(k in query for k in ("断", "没", "空", "缺失", "0")) else "anomaly")
        )
        return QueryIntent(
            raw_query=query,
            target_feature_id=feat.id,
            target_feature_name=feat.name,
            target_table=table,
            target_metric_id=metric_meta.id if metric_meta else None,
            target_metric_name=metric_meta.name if metric_meta else None,
            site_id=site_id,
            target_date=target_date,
            target_hour=target_hour,
            granularity=granularity,  # type: ignore[arg-type]
            symptom_hint=symptom,
        )

    def _supervisor_node(
        self, state: TroubleshootingState, toolkit: DiagnosticToolkit, tracer: TraceRecorder
    ) -> dict[str, Any]:
        step_count = state.get("step_count", 0) + 1
        updates: dict[str, Any] = {"step_count": step_count}

        # Guardrail: prevent runaway loops
        if step_count > self.settings.max_graph_steps:
            tracer.record("supervisor_triage", "decision", "触发最大状态步数保护，转交校验者收敛输出")
            updates["next_agent"] = "verifier_reporter"
            return updates

        # First entry: Intent Parsing + Lineage Resolution + Strategy Selection
        if "intent" not in state:
            tracer.record("supervisor_triage", "node_enter", f"开始解析排查意图: {state['query']}")
            intent = self._parse_intent(state["query"], toolkit, state, tracer)
            updates["intent"] = intent.model_dump()
            updates["llm_calls"] = state.get("llm_calls", 0)
            updates["prompt_tokens"] = state.get("prompt_tokens", 0)
            updates["completion_tokens"] = state.get("completion_tokens", 0)

            if intent.needs_clarification:
                updates["strategy"] = "clarify"
                updates["next_agent"] = "verifier_reporter"
                return updates

            feat = self.lineage.features[intent.target_feature_id]  # type: ignore[index]
            siblings = self.lineage.get_sibling_features(feat.id)
            partition_key = intent.target_date if intent.granularity == "day" else intent.target_hour

            if intent.target_metric_id:
                strategy = "metric_lineage_drilldown"
            elif intent.site_id:
                strategy = "site_fast_path"
            else:
                strategy = "sibling_correlation"

            updates.update(
                {
                    "target_feature_id": feat.id,
                    "target_feature_name": feat.name,
                    "target_table": intent.target_table,
                    "target_metric_id": intent.target_metric_id,
                    "target_metric_name": intent.target_metric_name,
                    "partition_key": partition_key,
                    "hour_key": intent.target_hour,
                    "date_key": intent.target_date,
                    "site_id": intent.site_id,
                    "upstream_carbons": list(feat.upstream_carbon),
                    "sibling_features": siblings,
                    "strategy": strategy,
                    "next_agent": "l6_feature_agent",
                }
            )
            metric_note = f", 目标指标={intent.target_metric_id}" if intent.target_metric_id else ""
            tracer.record(
                "supervisor_triage",
                "decision",
                (
                    f"血缘定位完成: 特性={feat.id}({feat.name}), 表={intent.target_table}{metric_note}, "
                    f"上游Carbon={list(feat.upstream_carbon)}, 兄弟特性={[s['feature_id'] for s in siblings]} | "
                    f"选定策略={strategy} -> 派发 L6 特性专家"
                ),
            )
            return updates

        # Handle explicit upstream boundary proof retry requested by verifier
        proof_layer = state.get("needs_upstream_proof_layer")
        if proof_layer:
            updates["needs_upstream_proof_layer"] = None
            if proof_layer in (LayerId.L5_SPARK_CARBON.value, LayerId.L4_PARSER_HADOOP.value):
                tracer.record("supervisor_triage", "decision", f"校验者要求补全 {proof_layer} 边界证据 -> 派发 L4/L5 专家")
                updates["next_agent"] = "l45_compute_agent"
                return updates
            if proof_layer in (LayerId.L3_COLLECTOR.value, LayerId.L2_RAW_SIG.value, LayerId.L1_NMS.value):
                tracer.record("supervisor_triage", "decision", f"校验者要求补全 {proof_layer} 边界证据 -> 派发 L1~L3 专家")
                updates["next_agent"] = "l13_collection_agent"
                return updates

        layer_status = state.get("layer_status", {})
        checked = set(state.get("layers_checked", []))

        # 1. If L6 target table is healthy -> done!
        if layer_status.get(LayerId.L6_FEATURE_SERVING.value) == "normal":
            tracer.record("supervisor_triage", "decision", "L6 目标 Web 表校验健康，无需下探底层 -> 输出健康结论")
            updates["next_agent"] = "verifier_reporter"
            return updates

        # 2. If L6 feature container explicitly reported error:
        if state.get("l6_container_hint"):
            # If sibling features verified healthy, L5 shared table is indirectly proven healthy;
            # If no siblings (like F4_COVERAGE), verify L5 CarbonData once to close First-Fail Boundary.
            if state.get("sibling_all_healthy") is True or LayerId.L5_SPARK_CARBON.value in checked:
                updates["candidate_root_layer"] = LayerId.L6_FEATURE_SERVING.value
                updates["candidate_root_component"] = state["target_feature_id"]
                updates["candidate_fault_type"] = state["l6_container_hint"]
                tracer.record(
                    "supervisor_triage",
                    "decision",
                    f"共因/上游校验确认仅单特性 {state['target_feature_id']} 故障 ({state['l6_container_hint']})，剪枝跳过底层 -> 检索 SOP",
                )
                updates["next_agent"] = "kb_sop_agent"
                return updates
            else:
                tracer.record(
                    "supervisor_triage",
                    "decision",
                    "特性容器已报错但无兄弟特性可交叉验证，探查 L5 CarbonData 以闭合首错边界",
                )
                updates["next_agent"] = "l45_compute_agent"
                return updates

        # 3. Site-Specific Fast Path (either from query or auto-detected single missing site at L6)
        if state.get("site_id") and LayerId.L2_RAW_SIG.value not in checked:
            updates["strategy"] = "site_fast_path"
            tracer.record(
                "supervisor_triage",
                "decision",
                f"命中单站点快速通道 (site={state['site_id']})，跳过中间层直探 L2 原始 .SIG 文件与 L1 网管",
            )
            updates["next_agent"] = "l13_collection_agent"
            return updates

        # 4. Inspect L1~L3 results if already collected
        if LayerId.L1_NMS.value in checked and layer_status.get(LayerId.L1_NMS.value) == "anomaly":
            updates["candidate_root_layer"] = LayerId.L1_NMS.value
            updates["candidate_root_component"] = "nms_gateway"
            updates["candidate_fault_type"] = state.get("l1_hint") or "NMS_SEND_BACKLOG"
            tracer.record("supervisor_triage", "decision", f"定位根因在 L1 网管侧 ({updates['candidate_fault_type']}) -> 检索 SOP")
            updates["next_agent"] = "kb_sop_agent"
            return updates

        if LayerId.L2_RAW_SIG.value in checked and layer_status.get(LayerId.L2_RAW_SIG.value) == "anomaly":
            if LayerId.L1_NMS.value in checked and layer_status.get(LayerId.L1_NMS.value) == "normal":
                updates["candidate_root_layer"] = LayerId.L2_RAW_SIG.value
                updates["candidate_root_component"] = "raw_sig_landing"
                updates["candidate_fault_type"] = state.get("l2_hint") or "SIG_FILE_MISSING"
                tracer.record(
                    "supervisor_triage",
                    "decision",
                    f"L1 网管正常而 L2 原始文件异常 ({updates['candidate_fault_type']})，首错边界闭合于 L2 -> 检索 SOP",
                )
                updates["next_agent"] = "kb_sop_agent"
                return updates
            else:
                updates["next_agent"] = "l13_collection_agent"
                return updates

        if LayerId.L3_COLLECTOR.value in checked and layer_status.get(LayerId.L3_COLLECTOR.value) == "anomaly":
            if LayerId.L2_RAW_SIG.value in checked and layer_status.get(LayerId.L2_RAW_SIG.value) == "normal":
                updates["candidate_root_layer"] = LayerId.L3_COLLECTOR.value
                updates["candidate_root_component"] = "collector_container"
                updates["candidate_fault_type"] = state.get("l3_hint") or "COLLECTOR_CONTAINER_OOM"
                tracer.record(
                    "supervisor_triage",
                    "decision",
                    f"L2 原始文件正常而 L3 采集容器异常 ({updates['candidate_fault_type']})，剪枝跳过 L1 -> 检索 SOP",
                )
                updates["next_agent"] = "kb_sop_agent"
                return updates

        # 5. Inspect L4/L5 results if already collected
        if LayerId.L4_PARSER_HADOOP.value in checked:
            l4_stat = layer_status.get(LayerId.L4_PARSER_HADOOP.value)
            l5_stat = layer_status.get(LayerId.L5_SPARK_CARBON.value)
            l4_hint = state.get("l4_hint")

            if l4_stat == "normal" and l5_stat == "anomaly":
                updates["candidate_root_layer"] = LayerId.L5_SPARK_CARBON.value
                updates["candidate_root_component"] = state.get("suspect_carbon_table") or (
                    state["upstream_carbons"][0] if state.get("upstream_carbons") else "cd_pa_flow_agg"
                )
                updates["candidate_fault_type"] = self._extract_l5_fault_hint(state)
                tracer.record(
                    "supervisor_triage",
                    "decision",
                    f"二分定界命中: L4 Hadoop正常 -> L5 ({updates['candidate_root_component']}) 异常，剪枝跳过 L1~L3 -> 检索 SOP",
                )
                updates["next_agent"] = "kb_sop_agent"
                return updates

            if l4_stat == "anomaly" and l4_hint in (
                "PARSER_BINARY_PROTOCOL_ERROR",
                "HDFS_WRITE_TIMEOUT",
            ):
                if LayerId.L3_COLLECTOR.value in checked and layer_status.get(LayerId.L3_COLLECTOR.value) == "normal":
                    updates["candidate_root_layer"] = LayerId.L4_PARSER_HADOOP.value
                    updates["candidate_root_component"] = "parser_hdfs_container"
                    updates["candidate_fault_type"] = l4_hint
                    tracer.record(
                        "supervisor_triage",
                        "decision",
                        f"L3 采集正常而 L4 报错 ({l4_hint})，首错边界闭合于 L4，剪枝跳过 L1~L2 -> 检索 SOP",
                    )
                    updates["next_agent"] = "kb_sop_agent"
                    return updates
                else:
                    tracer.record("supervisor_triage", "decision", f"L4 检测到 {l4_hint}，核查 L3 采集容器以闭合边界")
                    updates["next_agent"] = "l13_collection_agent"
                    return updates

            if l4_stat == "anomaly" and l4_hint in (
                "UPSTREAM_NO_INPUT",
                "UPSTREAM_EMPTY_FILE",
                "UPSTREAM_FIELD_NULL",
            ):
                if LayerId.L2_RAW_SIG.value not in checked:
                    tracer.record(
                        "supervisor_triage",
                        "decision",
                        f"L4 无有效输入/字段为空 ({l4_hint})，继续向下游源头探查 L2/L3/L1",
                    )
                    updates["next_agent"] = "l13_collection_agent"
                    return updates

        # 6. Default transition from L6 anomaly -> Binary search / Metric drilldown at L4/L5
        if LayerId.L5_SPARK_CARBON.value not in checked:
            if not state.get("target_metric_id"):
                updates["strategy"] = "binary_search"
            tracer.record(
                "supervisor_triage",
                "decision",
                (
                    f"启动指标级字段血缘下钻 ({state['target_metric_id']}) -> 派发 L4/L5 计算存储专家"
                    if state.get("target_metric_id")
                    else "兄弟特性同步异常或需排查公共层，启动二分定界 -> 派发 L4/L5 计算存储专家"
                ),
            )
            updates["next_agent"] = "l45_compute_agent"
            return updates

        # Fallback: go to KB / reporter
        updates["next_agent"] = "kb_sop_agent"
        return updates

    def _extract_l5_fault_hint(self, state: TroubleshootingState) -> str:
        for ev in reversed(state.get("evidence", [])):
            if ev["layer"] == LayerId.L5_SPARK_CARBON.value and ev.get("fault_hint"):
                return ev["fault_hint"]
        return "SPARK_PA_OOM_DATA_SKEW"

    # ==================================================================
    # Node 2: L6 Feature & Serving Specialist Agent
    # ==================================================================
    def _l6_feature_node(
        self, state: TroubleshootingState, toolkit: DiagnosticToolkit, tracer: TraceRecorder
    ) -> dict[str, Any]:
        tracer.record("l6_feature_agent", "node_enter", "L6 特性专家开始核查目标 Web 表与兄弟特性")
        evidence = list(state.get("evidence", []))
        layers_checked = list(state.get("layers_checked", []))
        layer_status = dict(state.get("layer_status", {}))

        if LayerId.L6_FEATURE_SERVING.value not in layers_checked:
            layers_checked.append(LayerId.L6_FEATURE_SERVING.value)

        table_name = state["target_table"]
        partition_key = state["partition_key"]
        site_id = state.get("site_id")
        feature_id = state["target_feature_id"]
        target_metric_id = state.get("target_metric_id")

        # Branch A: Column / Metric-level diagnosis (e.g. silent null metric with healthy row_count)
        if target_metric_id:
            m_meta = self.lineage.metrics[target_metric_id]
            m_res = toolkit.check_web_metric_health(table_name, target_metric_id, partition_key)
            evidence.append(m_res.evidence.model_dump())
            tracer.record("l6_feature_agent", "tool_call", m_res.evidence.summary, latency_ms=m_res.latency_ms)

            if m_res.evidence.status == "normal":
                layer_status[LayerId.L6_FEATURE_SERVING.value] = "normal"
                return {
                    "evidence": evidence,
                    "layers_checked": layers_checked,
                    "layer_status": layer_status,
                }

            layer_status[LayerId.L6_FEATURE_SERVING.value] = "anomaly"
            # Metric-aware Sibling Correlation: only inspect sibling features consuming the EXACT same Carbon column!
            metric_sibs = self.lineage.get_metric_siblings(target_metric_id, exclude_feature_id=feature_id)
            anomalous_siblings: list[str] = []
            healthy_siblings: list[str] = []
            for msib in metric_sibs:
                s_res = toolkit.check_web_metric_health(msib["table"], target_metric_id, partition_key)
                evidence.append(s_res.evidence.model_dump())
                tracer.record(
                    "l6_feature_agent",
                    "tool_call",
                    f"[同源指标列共因核查] {s_res.evidence.summary}",
                    latency_ms=s_res.latency_ms,
                )
                if s_res.evidence.status == "anomaly":
                    anomalous_siblings.append(msib["feature_id"])
                else:
                    healthy_siblings.append(msib["feature_id"])

            # Check feature container to confirm L6 itself has no errors
            l6_container_hint = None
            if not anomalous_siblings:
                c_res = toolkit.check_feature_container(feature_id, partition_key)
                evidence.append(c_res.evidence.model_dump())
                tracer.record("l6_feature_agent", "tool_call", c_res.evidence.summary, latency_ms=c_res.latency_ms)
                if c_res.evidence.status == "anomaly":
                    l6_container_hint = c_res.evidence.fault_hint

            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "sibling_all_healthy": (bool(metric_sibs) and not anomalous_siblings) if metric_sibs else None,
                "anomalous_siblings": anomalous_siblings,
                "healthy_siblings": healthy_siblings,
                "suspect_carbon_table": m_meta.carbon_table,
                "l6_container_hint": l6_container_hint,
            }

        # Branch B: Standard Table-level diagnosis
        res = toolkit.check_web_table_health(table_name, partition_key, site_id=site_id)
        evidence.append(res.evidence.model_dump())
        tracer.record("l6_feature_agent", "tool_call", res.evidence.summary, latency_ms=res.latency_ms)

        if res.evidence.status == "normal":
            layer_status[LayerId.L6_FEATURE_SERVING.value] = "normal"
            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
            }

        layer_status[LayerId.L6_FEATURE_SERVING.value] = "anomaly"

        # Auto-detect silent metric anomaly when table total row_count is healthy!
        anomalous_metrics = res.evidence.metrics.get("anomalous_metrics", [])
        if res.evidence.metrics.get("row_count", 0) > 0 and res.evidence.metrics.get("drop_ratio", 0.0) < 0.35 and anomalous_metrics:
            auto_metric_id = anomalous_metrics[0]
            m_meta = self.lineage.metrics[auto_metric_id]
            tracer.record(
                "l6_feature_agent",
                "decision",
                f"表总行数正常但检测到静默指标空值 ({auto_metric_id})，自动切换字段级血缘下钻！",
            )
            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "target_metric_id": auto_metric_id,
                "target_metric_name": m_meta.name,
                "strategy": "metric_lineage_drilldown",
                "suspect_carbon_table": m_meta.carbon_table,
            }

        # Auto-detect single missing site when user didn't explicitly mention site_id
        missing_sites = res.evidence.metrics.get("missing_sites", [])
        detected_site = site_id
        if not detected_site and len(missing_sites) == 1:
            detected_site = missing_sites[0]
            tracer.record(
                "l6_feature_agent",
                "decision",
                f"自动检测到仅单站点 {detected_site} 缺失数据，将激活单站点快速通道",
            )

        # 2. Sibling Correlation check (skip if site_fast_path already targeted a single site)
        siblings = state.get("sibling_features", [])
        anomalous_siblings: list[str] = []
        healthy_siblings: list[str] = []
        suspect_carbon: str | None = None

        if not detected_site and siblings:
            for sib in siblings:
                sib_table = sib["web_tables"][0]
                sib_gran = self.lineage.table_meta[sib_table]["granularity"]
                sib_part = state["date_key"] if sib_gran == "day" else state["hour_key"]
                s_res = toolkit.check_web_table_health(sib_table, sib_part)
                evidence.append(s_res.evidence.model_dump())
                tracer.record(
                    "l6_feature_agent",
                    "tool_call",
                    f"[兄弟表共因核查] {s_res.evidence.summary}",
                    latency_ms=s_res.latency_ms,
                )
                if s_res.evidence.status == "anomaly":
                    anomalous_siblings.append(sib["feature_id"])
                    if sib["shared_carbon_tables"] and not suspect_carbon:
                        suspect_carbon = sib["shared_carbon_tables"][0]
                else:
                    healthy_siblings.append(sib["feature_id"])

        sibling_all_healthy = bool(siblings) and len(anomalous_siblings) == 0 and len(healthy_siblings) > 0

        # 3. Inspect target feature container if siblings are all healthy OR feature has no siblings
        l6_container_hint = None
        if not detected_site and (sibling_all_healthy or not siblings):
            c_res = toolkit.check_feature_container(feature_id, partition_key)
            evidence.append(c_res.evidence.model_dump())
            tracer.record("l6_feature_agent", "tool_call", c_res.evidence.summary, latency_ms=c_res.latency_ms)
            if c_res.evidence.status == "anomaly":
                l6_container_hint = c_res.evidence.fault_hint

        return {
            "evidence": evidence,
            "layers_checked": layers_checked,
            "layer_status": layer_status,
            "site_id": detected_site,
            "sibling_all_healthy": sibling_all_healthy if siblings else None,
            "anomalous_siblings": anomalous_siblings,
            "healthy_siblings": healthy_siblings,
            "suspect_carbon_table": suspect_carbon,
            "l6_container_hint": l6_container_hint,
        }

    # ==================================================================
    # Node 3: L4/L5 Compute & Storage Specialist Agent
    # ==================================================================
    def _l45_compute_node(
        self, state: TroubleshootingState, toolkit: DiagnosticToolkit, tracer: TraceRecorder
    ) -> dict[str, Any]:
        tracer.record("l45_compute_agent", "node_enter", "L4/L5 计算存储专家开始探查 CarbonData/Spark PA 与 Hadoop/解析层")
        evidence = list(state.get("evidence", []))
        layers_checked = list(state.get("layers_checked", []))
        layer_status = dict(state.get("layer_status", {}))

        hour_key = state["hour_key"]
        site_id = state.get("site_id")
        target_metric_id = state.get("target_metric_id")

        # Branch A: Column / Metric-level probe across L5 Carbon Column -> L4 Hadoop Field
        if target_metric_id:
            m_meta = self.lineage.metrics[target_metric_id]
            if LayerId.L5_SPARK_CARBON.value not in layers_checked:
                layers_checked.append(LayerId.L5_SPARK_CARBON.value)

            c_res = toolkit.check_carbon_metric_column(target_metric_id, hour_key)
            evidence.append(c_res.evidence.model_dump())
            tracer.record("l45_compute_agent", "tool_call", c_res.evidence.summary, latency_ms=c_res.latency_ms)
            layer_status[LayerId.L5_SPARK_CARBON.value] = c_res.evidence.status

            if c_res.evidence.status == "normal":
                return {
                    "evidence": evidence,
                    "layers_checked": layers_checked,
                    "layer_status": layer_status,
                    "suspect_carbon_table": m_meta.carbon_table,
                }

            if LayerId.L4_PARSER_HADOOP.value not in layers_checked:
                layers_checked.append(LayerId.L4_PARSER_HADOOP.value)

            h_res = toolkit.check_hadoop_metric_field(target_metric_id, hour_key)
            evidence.append(h_res.evidence.model_dump())
            tracer.record("l45_compute_agent", "tool_call", h_res.evidence.summary, latency_ms=h_res.latency_ms)
            layer_status[LayerId.L4_PARSER_HADOOP.value] = h_res.evidence.status

            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "suspect_carbon_table": m_meta.carbon_table,
                "l4_hint": h_res.evidence.fault_hint,
            }

        carbons = list(state.get("upstream_carbons", []))
        suspect_carbon = state.get("suspect_carbon_table")
        if suspect_carbon and suspect_carbon in carbons:
            carbons = [suspect_carbon] + [c for c in carbons if c != suspect_carbon]

        # 1. Probe L5 CarbonData & Spark PA
        if LayerId.L5_SPARK_CARBON.value not in layers_checked:
            layers_checked.append(LayerId.L5_SPARK_CARBON.value)

        l5_any_anomaly = False
        chosen_bad_carbon: str | None = suspect_carbon
        for cid in carbons:
            res = toolkit.check_carbon_and_spark_pa(cid, hour_key, site_id=site_id)
            evidence.append(res.evidence.model_dump())
            tracer.record("l45_compute_agent", "tool_call", res.evidence.summary, latency_ms=res.latency_ms)
            if res.evidence.status == "anomaly":
                l5_any_anomaly = True
                chosen_bad_carbon = cid
                break

        layer_status[LayerId.L5_SPARK_CARBON.value] = "anomaly" if l5_any_anomaly else "normal"

        # If L5 is completely healthy -> we already proved L6 boundary! Skip L4!
        if not l5_any_anomaly:
            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "suspect_carbon_table": chosen_bad_carbon,
            }

        # 2. Binary-search midpoint probe: Check L4 Parser & Hadoop Ingest
        if LayerId.L4_PARSER_HADOOP.value not in layers_checked:
            layers_checked.append(LayerId.L4_PARSER_HADOOP.value)

        l4_res = toolkit.check_parser_and_hadoop(hour_key, site_id=site_id)
        evidence.append(l4_res.evidence.model_dump())
        tracer.record("l45_compute_agent", "tool_call", l4_res.evidence.summary, latency_ms=l4_res.latency_ms)
        layer_status[LayerId.L4_PARSER_HADOOP.value] = l4_res.evidence.status

        return {
            "evidence": evidence,
            "layers_checked": layers_checked,
            "layer_status": layer_status,
            "suspect_carbon_table": chosen_bad_carbon,
            "l4_hint": l4_res.evidence.fault_hint,
        }

    # ==================================================================
    # Node 4: L1~L3 Collection & Source Specialist Agent
    # ==================================================================
    def _l13_collection_node(
        self, state: TroubleshootingState, toolkit: DiagnosticToolkit, tracer: TraceRecorder
    ) -> dict[str, Any]:
        tracer.record("l13_collection_agent", "node_enter", "L1~L3 采集与源头专家开始探查采集容器/原始.SIG/网管侧")
        evidence = list(state.get("evidence", []))
        layers_checked = list(state.get("layers_checked", []))
        layer_status = dict(state.get("layer_status", {}))

        hour_key = state["hour_key"]
        site_id = state.get("site_id")
        target_metric_id = state.get("target_metric_id")
        l4_hint = state.get("l4_hint")
        l3_hint = state.get("l3_hint")
        l2_hint = state.get("l2_hint")
        l1_hint = state.get("l1_hint")

        # Branch M: Column / Metric-level silent null -> decode physical .SIG TLV payload & check L1 NMS IE config (prune L3!)
        if target_metric_id and l4_hint == "UPSTREAM_FIELD_NULL":
            if LayerId.L2_RAW_SIG.value not in layers_checked:
                layers_checked.append(LayerId.L2_RAW_SIG.value)
                sig_res = toolkit.inspect_sig_metric_payload(target_metric_id, hour_key)
                evidence.append(sig_res.evidence.model_dump())
                tracer.record("l13_collection_agent", "tool_call", sig_res.evidence.summary, latency_ms=sig_res.latency_ms)
                layer_status[LayerId.L2_RAW_SIG.value] = sig_res.evidence.status
                l2_hint = sig_res.evidence.fault_hint

            if LayerId.L1_NMS.value not in layers_checked:
                layers_checked.append(LayerId.L1_NMS.value)
                nms_res = toolkit.check_nms_ie_config(target_metric_id, hour_key)
                evidence.append(nms_res.evidence.model_dump())
                tracer.record("l13_collection_agent", "tool_call", nms_res.evidence.summary, latency_ms=nms_res.latency_ms)
                layer_status[LayerId.L1_NMS.value] = nms_res.evidence.status
                l1_hint = nms_res.evidence.fault_hint

            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "l3_hint": l3_hint,
                "l2_hint": l2_hint,
                "l1_hint": l1_hint,
            }

        # Case A: L4 explicitly failed with parser/HDFS error -> only verify L3 Collector is healthy (prune L1/L2)
        if l4_hint in ("PARSER_BINARY_PROTOCOL_ERROR", "HDFS_WRITE_TIMEOUT"):
            if LayerId.L3_COLLECTOR.value not in layers_checked:
                layers_checked.append(LayerId.L3_COLLECTOR.value)
            c_res = toolkit.check_collector_service(hour_key)
            evidence.append(c_res.evidence.model_dump())
            tracer.record("l13_collection_agent", "tool_call", c_res.evidence.summary, latency_ms=c_res.latency_ms)
            layer_status[LayerId.L3_COLLECTOR.value] = c_res.evidence.status
            l3_hint = c_res.evidence.fault_hint
            return {
                "evidence": evidence,
                "layers_checked": layers_checked,
                "layer_status": layer_status,
                "l3_hint": l3_hint,
            }

        # Case B: Probe L2 Raw .SIG files first (midpoint of L1-L3!)
        if LayerId.L2_RAW_SIG.value not in layers_checked:
            layers_checked.append(LayerId.L2_RAW_SIG.value)
            sig_res = toolkit.scan_raw_sig_files(hour_key, site_id=site_id)
            evidence.append(sig_res.evidence.model_dump())
            tracer.record("l13_collection_agent", "tool_call", sig_res.evidence.summary, latency_ms=sig_res.latency_ms)
            layer_status[LayerId.L2_RAW_SIG.value] = sig_res.evidence.status
            l2_hint = sig_res.evidence.fault_hint

        # If L2 .SIG files are healthy -> problem MUST be in L3 Collector (or above if site_fast_path), prune L1!
        if layer_status.get(LayerId.L2_RAW_SIG.value) == "normal":
            if LayerId.L3_COLLECTOR.value not in layers_checked:
                layers_checked.append(LayerId.L3_COLLECTOR.value)
                c_res = toolkit.check_collector_service(hour_key)
                evidence.append(c_res.evidence.model_dump())
                tracer.record("l13_collection_agent", "tool_call", c_res.evidence.summary, latency_ms=c_res.latency_ms)
                layer_status[LayerId.L3_COLLECTOR.value] = c_res.evidence.status
                l3_hint = c_res.evidence.fault_hint
        else:
            # L2 is missing or 0-byte -> probe L1 NMS to distinguish L1 vs L2 root cause (prune L3!)
            if LayerId.L1_NMS.value not in layers_checked:
                layers_checked.append(LayerId.L1_NMS.value)
                nms_res = toolkit.check_nms_status(hour_key, site_id=site_id)
                evidence.append(nms_res.evidence.model_dump())
                tracer.record("l13_collection_agent", "tool_call", nms_res.evidence.summary, latency_ms=nms_res.latency_ms)
                layer_status[LayerId.L1_NMS.value] = nms_res.evidence.status
                l1_hint = nms_res.evidence.fault_hint

        return {
            "evidence": evidence,
            "layers_checked": layers_checked,
            "layer_status": layer_status,
            "l3_hint": l3_hint,
            "l2_hint": l2_hint,
            "l1_hint": l1_hint,
        }

    # ==================================================================
    # Node 5: Knowledge & SOP Retrieval Specialist Agent (Hybrid RAG)
    # ==================================================================
    def _kb_sop_node(self, state: TroubleshootingState, tracer: TraceRecorder) -> dict[str, Any]:
        root_layer = state.get("candidate_root_layer")
        fault_type = state.get("candidate_fault_type")
        evidence = state.get("evidence", [])

        # Build query string from root-layer evidence summaries and raw snippets
        snippets = [
            f"{e['summary']} {e.get('raw_snippet', '')}"
            for e in evidence
            if e["layer"] == root_layer and e["status"] != "normal"
        ]
        rag_query = " ".join(snippets) or state["query"]

        t0 = time.perf_counter()
        matches: list[SOPMatch] = self.kb.search(
            query=rag_query,
            layer_hint=root_layer,
            fault_type_hint=fault_type,
            top_k=3,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        top_title = f"{matches[0].case_id} ({matches[0].title}, score={matches[0].score})" if matches else "无匹配"
        tracer.record(
            "kb_sop_agent",
            "tool_call",
            f"混合 RAG 检索 SOP 知识库完成 -> Top1: {top_title}",
            latency_ms=latency_ms,
        )
        return {"matched_sops": [m.model_dump() for m in matches]}

    # ==================================================================
    # Node 6: Evidence Verifier & Report Generator Agent (Critic)
    # ==================================================================
    def _verify_first_fail_boundary(
        self, state: TroubleshootingState
    ) -> tuple[bool, str, str | None]:
        """
        Anti-hallucination Critic:
        Verifies causal continuity (Root layer has tool-backed anomaly AND immediate upstream is verified normal).
        Returns (is_verified, explanation, missing_proof_layer_if_any).
        """
        root_layer = state.get("candidate_root_layer")
        layer_status = state.get("layer_status", {})
        evidence = state.get("evidence", [])

        if not root_layer:
            return False, "尚未收敛到明确根因层级", None

        root_ev_ids = [
            e["evidence_id"] for e in evidence if e["layer"] == root_layer and e["status"] != "normal"
        ]
        if not root_ev_ids:
            return False, f"缺乏 {root_layer} 的工具异常证据支撑，拒绝无依据断言", root_layer

        if root_layer == LayerId.L1_NMS.value:
            return (
                True,
                f"L1 网管侧为数据最源头，证据 [{', '.join(root_ev_ids)}] 直接证实源头异常，首错边界自然闭合。",
                None,
            )

        if root_layer == LayerId.L2_RAW_SIG.value:
            if layer_status.get(LayerId.L1_NMS.value) == "normal":
                l1_ids = [e["evidence_id"] for e in evidence if e["layer"] == LayerId.L1_NMS.value]
                return (
                    True,
                    f"直接上游 L1 网管侧已证正常 [{', '.join(l1_ids)}]，而 L2 原始 .SIG 层异常 [{', '.join(root_ev_ids)}]，首错边界严格闭合于 L2。",
                    None,
                )
            return False, "缺少 L1 网管侧正常证据以闭合 L2 边界", LayerId.L1_NMS.value

        if root_layer == LayerId.L3_COLLECTOR.value:
            if layer_status.get(LayerId.L2_RAW_SIG.value) == "normal":
                l2_ids = [e["evidence_id"] for e in evidence if e["layer"] == LayerId.L2_RAW_SIG.value]
                return (
                    True,
                    f"直接上游 L2 原始 .SIG 文件已证完整正常 [{', '.join(l2_ids)}]，而 L3 采集容器异常 [{', '.join(root_ev_ids)}]，首错边界严格闭合于 L3。",
                    None,
                )
            return False, "缺少 L2 原始文件正常证据以闭合 L3 边界", LayerId.L2_RAW_SIG.value

        if root_layer == LayerId.L4_PARSER_HADOOP.value:
            if layer_status.get(LayerId.L3_COLLECTOR.value) == "normal":
                l3_ids = [e["evidence_id"] for e in evidence if e["layer"] == LayerId.L3_COLLECTOR.value]
                return (
                    True,
                    f"直接上游 L3 采集容器已证正常 [{', '.join(l3_ids)}]，而 L4 解析/Hadoop入库异常 [{', '.join(root_ev_ids)}]，首错边界严格闭合于 L4。",
                    None,
                )
            return False, "缺少 L3 采集容器正常证据以闭合 L4 边界", LayerId.L3_COLLECTOR.value

        if root_layer == LayerId.L5_SPARK_CARBON.value:
            if layer_status.get(LayerId.L4_PARSER_HADOOP.value) == "normal":
                l4_ids = [e["evidence_id"] for e in evidence if e["layer"] == LayerId.L4_PARSER_HADOOP.value]
                return (
                    True,
                    f"直接上游 L4 Hadoop 入库分区已证完整正常 [{', '.join(l4_ids)}]，而 L5 Spark PA/CarbonData 异常 [{', '.join(root_ev_ids)}]，首错边界严格闭合于 L5。",
                    None,
                )
            return False, "缺少 L4 Hadoop 正常证据以闭合 L5 边界", LayerId.L4_PARSER_HADOOP.value

        if root_layer == LayerId.L6_FEATURE_SERVING.value:
            if state.get("sibling_all_healthy") is True:
                sibs = ", ".join(state.get("healthy_siblings", []))
                return (
                    True,
                    f"共享同一 CarbonData 公共表的兄弟特性 ({sibs}) 均已证实健康，且仅目标特性容器报错 [{', '.join(root_ev_ids)}]，共因边界闭合于 L6 单特性层。",
                    None,
                )
            if layer_status.get(LayerId.L5_SPARK_CARBON.value) == "normal":
                l5_ids = [e["evidence_id"] for e in evidence if e["layer"] == LayerId.L5_SPARK_CARBON.value]
                return (
                    True,
                    f"直接上游 L5 CarbonData 表已证健康正常 [{', '.join(l5_ids)}]，而 L6 特性容器异常 [{', '.join(root_ev_ids)}]，首错边界严格闭合于 L6。",
                    None,
                )
            return False, "缺少兄弟特性或 L5 CarbonData 正常证据以闭合 L6 边界", LayerId.L5_SPARK_CARBON.value

        return False, "未知根因层级", None

    def _verifier_reporter_node(
        self, state: TroubleshootingState, tracer: TraceRecorder
    ) -> dict[str, Any]:
        tracer.record("verifier_reporter", "node_enter", "证据校验与报告专家开始审核证据链与首错边界")
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        intent = QueryIntent.model_validate(state["intent"])
        layers_checked = list(state.get("layers_checked", []))
        layers_pruned = [l for l in ALL_LAYERS_ORDER if l not in layers_checked]
        hop_reduction_pct = round((len(layers_pruned) / len(ALL_LAYERS_ORDER)) * 100, 1)

        # Case 1: Clarification needed
        if intent.needs_clarification:
            report = RootCauseReport(
                incident_id=incident_id,
                trace_id="",
                query=state["query"],
                status="needs_clarification",
                clarification_question=intent.clarification_question,
                strategy_used="clarify",
            )
            return {"final_report": report.model_dump(mode="json"), "next_agent": "END"}

        # Case 2: Target data is completely healthy
        if state.get("layer_status", {}).get(LayerId.L6_FEATURE_SERVING.value) == "normal":
            ev_items = [EvidenceItem.model_validate(e) for e in state.get("evidence", [])]
            report = RootCauseReport(
                incident_id=incident_id,
                trace_id="",
                query=state["query"],
                status="healthy",
                confidence=0.98,
                first_fail_boundary_verified=True,
                boundary_explanation="顶层 Web 表数据行数与站点覆盖率均处于正常基线范围内，无需下探底层。",
                summary=ev_items[0].summary if ev_items else "目标特性表健康正常。",
                evidence_chain=ev_items,
                cited_evidence_ids=[e.evidence_id for e in ev_items],
                strategy_used=state.get("strategy", "sibling_correlation"),
                layers_checked=layers_checked,
                layers_pruned=layers_pruned,
                metrics=DiagnosisMetrics(
                    layers_checked_count=len(layers_checked),
                    hop_reduction_pct=hop_reduction_pct,
                ),
            )
            tracer.record("verifier_reporter", "decision", "校验通过：目标特性表健康正常")
            return {"final_report": report.model_dump(mode="json"), "next_agent": "END"}

        # Case 3: Verify First-Fail Boundary
        verified, boundary_expl, missing_layer = self._verify_first_fail_boundary(state)
        retry_count = state.get("verification_retry", 0)
        if not verified and missing_layer and retry_count < 1:
            tracer.record(
                "verifier_reporter",
                "decision",
                f"首错边界未闭合 ({boundary_expl}) -> 触发 Critic 回退补查 {missing_layer}",
            )
            return {
                "verification_retry": retry_count + 1,
                "needs_upstream_proof_layer": missing_layer,
                "next_agent": "supervisor_triage",
            }

        # Case 4: Synthesize grounded RootCauseReport
        root_layer_str = state.get("candidate_root_layer")
        root_layer = LayerId(root_layer_str) if root_layer_str else None
        root_comp = state.get("candidate_root_component") or "unknown"
        fault_type = state.get("candidate_fault_type") or "UNKNOWN_FAULT"

        ev_items = [EvidenceItem.model_validate(e) for e in state.get("evidence", [])]
        sops = [SOPMatch.model_validate(m) for m in state.get("matched_sops", [])]
        cited_ids = [e.evidence_id for e in ev_items]

        # Compute Blast Radius via Lineage DAG (Column-Level precision when diagnosing a metric!)
        target_metric_id = state.get("target_metric_id")
        if target_metric_id and fault_type in ("NMS_METRIC_IE_MISSING", "SPARK_METRIC_FORMULA_BUG"):
            impact_raw = self.lineage.get_metric_impact(target_metric_id)
            affected_metrics = impact_raw.get("metrics", [target_metric_id])
        else:
            impact_raw = self.lineage.get_downstream_impact(root_comp)
            affected_metrics = [target_metric_id] if target_metric_id else []

        is_public = root_layer != LayerId.L6_FEATURE_SERVING
        affected_sites = [state["site_id"]] if state.get("site_id") else []
        impact_scope = ImpactScope(
            is_public_component_issue=is_public,
            affected_features=impact_raw["features"],
            affected_tables=impact_raw["tables"],
            affected_metrics=affected_metrics,
            affected_sites=affected_sites,
            healthy_sibling_features=list(state.get("healthy_siblings", [])),
        )

        owner_team = (
            self.lineage.get_owner_team(root_comp)
            if root_comp in self.lineage.graph
            else (sops[0].owner_team if sops else self.lineage.get_owner_team(root_layer_str or ""))
        )
        remediation_steps = sops[0].remediation_steps if sops else []

        # Grounded fallback summary (used directly in Mock mode, or refined by live LLM)
        root_ev_summary = "; ".join(
            f"[{e.evidence_id}] {e.summary}"
            for e in ev_items
            if e.layer == root_layer and e.status != "normal"
        )
        default_summary = (
            f"经多智能体协同排查，已定位根因位于 **{root_layer.display_name if root_layer else '未知层'}** "
            f"(组件 `{root_comp}`，故障类型 `{fault_type}`)。关键实证：{root_ev_summary}。"
            f"{'该故障属于公共链路/共享表问题，波及特性: ' + ', '.join(impact_scope.affected_features) if is_public else '该故障隔离在单一特性容器内部，不影响公共组件与其他兄弟特性'}。"
        )

        sys_prompt = (
            "你是资深大数据平台 SRE 排障报告撰写专家。请严格基于下方给出的工具证据撰写 2~3 句精炼中文根因综述。"
            "要求：1) 必须引用证据编号如 [E01]；2) 严禁编造证据之外的任何信息；3) 点明根因层、根因组件和影响面。"
        )
        user_prompt = json.dumps(
            {
                "query": state["query"],
                "root_layer": root_layer_str,
                "root_component": root_comp,
                "fault_type": fault_type,
                "boundary_explanation": boundary_expl,
                "impact_features": impact_scope.affected_features,
                "evidence": [{"id": e.evidence_id, "layer": e.layer.value, "status": e.status, "summary": e.summary} for e in ev_items],
            },
            ensure_ascii=False,
        )
        llm_resp = self.llm.chat(sys_prompt, user_prompt, fallback_content=default_summary)
        llm_calls = state.get("llm_calls", 0) + 1
        prompt_tokens = state.get("prompt_tokens", 0) + llm_resp.prompt_tokens
        completion_tokens = state.get("completion_tokens", 0) + llm_resp.completion_tokens

        tracer.record(
            "verifier_reporter",
            "llm_call",
            f"报告合成完成 (mode={llm_resp.mode}, boundary_verified={verified})",
            latency_ms=llm_resp.latency_ms,
        )

        confidence = 0.96 if (verified and sops) else (0.88 if verified else 0.72)
        report = RootCauseReport(
            incident_id=incident_id,
            trace_id="",
            query=state["query"],
            status="resolved" if root_layer else "inconclusive",
            root_cause_layer=root_layer,
            root_cause_component=root_comp,
            fault_type=fault_type,
            confidence=confidence,
            first_fail_boundary_verified=verified,
            boundary_explanation=boundary_expl,
            summary=llm_resp.content,
            impact_scope=impact_scope,
            owner_team=owner_team,
            evidence_chain=ev_items,
            cited_evidence_ids=cited_ids,
            matched_sops=sops,
            remediation_steps=remediation_steps,
            strategy_used=state.get("strategy", "sibling_correlation"),
            layers_checked=layers_checked,
            layers_pruned=layers_pruned,
            metrics=DiagnosisMetrics(
                layers_checked_count=len(layers_checked),
                hop_reduction_pct=hop_reduction_pct,
            ),
        )
        return {
            "final_report": report.model_dump(mode="json"),
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "next_agent": "END",
        }
