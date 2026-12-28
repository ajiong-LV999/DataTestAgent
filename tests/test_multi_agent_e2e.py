"""End-to-end tests across all 11 fault scenarios, healthy baseline, clarification, and daily patrol."""

from __future__ import annotations

import pytest

from datascope.agents.graph import DataTroubleshootingOrchestrator
from datascope.core.config import Settings
from datascope.patrol.engine import DailyPatrolEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.simulator.scenarios import FAULT_SCENARIOS


def _isolated_settings(tmp_path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "runtime",
        trace_dir=tmp_path / "runtime" / "traces",
        llm_mode="mock",
    )
    s.ensure_dirs()
    return s


@pytest.mark.parametrize(
    "scenario_id,expected_layer,expected_component,expected_fault",
    [
        ("SC01_NMS_BACKLOG", "L1_NMS", "nms_gateway", "NMS_SEND_BACKLOG"),
        ("SC02_NMS_SITE_STOP", "L1_NMS", "nms_gateway", "NMS_SITE_GEN_STOP"),
        ("SC03_SIG_MISSING", "L2_RAW_SIG", "raw_sig_landing", "SIG_FILE_MISSING"),
        ("SC04_SIG_ZERO_BYTE", "L2_RAW_SIG", "raw_sig_landing", "SIG_ZERO_BYTE_DISK_FULL"),
        ("SC05_COLLECTOR_OOM", "L3_COLLECTOR", "collector_container", "COLLECTOR_CONTAINER_OOM"),
        ("SC06_PARSER_BIN_ERR", "L4_PARSER_HADOOP", "parser_hdfs_container", "PARSER_BINARY_PROTOCOL_ERROR"),
        ("SC07_HDFS_TIMEOUT", "L4_PARSER_HADOOP", "parser_hdfs_container", "HDFS_WRITE_TIMEOUT"),
        ("SC08_SPARK_OOM_SKEW", "L5_SPARK_CARBON", "cd_pa_flow_agg", "SPARK_PA_OOM_DATA_SKEW"),
        ("SC09_CARBON_LOCK", "L5_SPARK_CARBON", "cd_pa_kpi_agg", "CARBON_LOCK_TIMEOUT"),
        ("SC10_FEATURE_SQL_BUG", "L6_FEATURE_SERVING", "F1_TRAFFIC", "FEATURE_SQL_SCHEMA_ERROR"),
        ("SC11_COMPOUND_FAULT", "L6_FEATURE_SERVING", "F4_COVERAGE", "FEATURE_CONTAINER_CRASH"),
        ("SC12_NMS_METRIC_IE_MISSING", "L1_NMS", "nms_gateway", "NMS_METRIC_IE_MISSING"),
        ("SC13_SPARK_FORMULA_BUG", "L5_SPARK_CARBON", "cd_pa_flow_agg", "SPARK_METRIC_FORMULA_BUG"),
        ("SC14_COLLECTOR_BACKLOG_LAG", "L3_COLLECTOR", "collector_container", "COLLECTOR_BACKLOG_LAG"),
    ],
)
def test_all_fourteen_fault_scenarios(
    tmp_path,
    scenario_id: str,
    expected_layer: str,
    expected_component: str,
    expected_fault: str,
) -> None:
    settings = _isolated_settings(tmp_path)
    sim = BigDataSimulator(settings)
    sim.inject_scenario(scenario_id, reset_first=True)

    orchestrator = DataTroubleshootingOrchestrator(settings)
    spec = FAULT_SCENARIOS[scenario_id]
    report = orchestrator.diagnose(spec.sample_query, persist_trace=True)

    assert report.status == "resolved"
    assert report.root_cause_layer is not None
    assert report.root_cause_layer.value == expected_layer
    assert report.root_cause_component == expected_component
    assert report.fault_type == expected_fault
    assert report.first_fail_boundary_verified is True
    assert len(report.evidence_chain) >= 2
    assert len(report.remediation_steps) >= 2
    assert (settings.trace_dir / f"{report.trace_id}.json").exists()


def test_pruning_efficiency_and_healthy_and_clarification(tmp_path) -> None:
    settings = _isolated_settings(tmp_path)
    sim = BigDataSimulator(settings)
    orchestrator = DataTroubleshootingOrchestrator(settings)

    # 1. Healthy baseline stops at L6 without probing L1-L5
    sim.reset_healthy_environment()
    r_ok = orchestrator.diagnose("流量分析今天14点数据正常吗？", persist_trace=False)
    assert r_ok.status == "healthy"
    assert r_ok.layers_checked == ["L6_FEATURE_SERVING"]

    # 2. Ambiguous query asks for clarification
    r_amb = orchestrator.diagnose("数据好像有问题，帮我看看", persist_trace=False)
    assert r_amb.status == "needs_clarification"
    assert r_amb.clarification_question is not None

    # 3. L6 isolated bug skips L1-L5 completely via sibling correlation!
    sim.inject_scenario("SC10_FEATURE_SQL_BUG")
    r_l6 = orchestrator.diagnose("流量分析今天14点数据断了", persist_trace=False)
    assert r_l6.layers_checked == ["L6_FEATURE_SERVING"]
    assert r_l6.metrics.hop_reduction_pct >= 80.0

    # 4. L5 Spark OOM skips L1-L3 completely via binary search!
    sim.inject_scenario("SC08_SPARK_OOM_SKEW")
    r_l5 = orchestrator.diagnose("流量分析今天14点数据断了", persist_trace=False)
    assert set(r_l5.layers_pruned) == {"L1_NMS", "L2_RAW_SIG", "L3_COLLECTOR"}
    assert set(r_l5.impact_scope.affected_features) == {"F1_TRAFFIC", "F2_QOE", "F5_CDR"}


def test_daily_patrol_zero_llm_healthy_and_compound_convergence(tmp_path) -> None:
    settings = _isolated_settings(tmp_path)
    sim = BigDataSimulator(settings)
    patrol = DailyPatrolEngine(settings)

    # Healthy patrol -> 0 LLM calls, 0 anomalies
    sim.reset_healthy_environment()
    p_ok = patrol.run_patrol(persist_traces=False)
    assert p_ok.total_tables_checked == 8
    assert p_ok.anomalous_tables_count == 0
    assert p_ok.stage1_llm_calls == 0

    # Shared CarbonData outage -> 5 anomalous tables converged to 1 incident (80% suppression)
    sim.inject_scenario("SC08_SPARK_OOM_SKEW")
    p_shared = patrol.run_patrol(persist_traces=False)
    assert p_shared.raw_alerts_count == 5
    assert p_shared.converged_incidents_count == 1
    assert p_shared.alert_convergence_ratio == 0.8
    assert p_shared.clusters[0].rca_report is not None
    assert p_shared.clusters[0].rca_report.fault_type == "SPARK_PA_OOM_DATA_SKEW"

    # Compound fault -> 5 anomalous tables cleanly separated into 2 independent root causes
    sim.inject_scenario("SC11_COMPOUND_FAULT")
    p_comp = patrol.run_patrol(persist_traces=False)
    assert p_comp.raw_alerts_count == 5
    assert p_comp.converged_incidents_count == 2
    faults = {c.rca_report.fault_type for c in p_comp.clusters if c.rca_report}
    assert faults == {"CARBON_LOCK_TIMEOUT", "FEATURE_CONTAINER_CRASH"}

    # Silent metric formula bug (SC13): total rows normal, 2 tables share avg_rtt_ms -> converged to 1 incident!
    sim.inject_scenario("SC13_SPARK_FORMULA_BUG")
    p_metric = patrol.run_patrol(persist_traces=False)
    assert p_metric.raw_alerts_count == 2
    assert p_metric.converged_incidents_count == 1
    assert p_metric.clusters[0].rca_report is not None
    assert p_metric.clusters[0].rca_report.fault_type == "SPARK_METRIC_FORMULA_BUG"
    assert set(p_metric.clusters[0].rca_report.impact_scope.affected_features) == {"F2_QOE", "F5_CDR"}

    # Silent NMS IE missing (SC12): total rows normal, F1/F5 healthy, ONLY F2 video_stall_rate null -> L1 NMS!
    sim.inject_scenario("SC12_NMS_METRIC_IE_MISSING")
    p_ie = patrol.run_patrol(persist_traces=False)
    assert p_ie.raw_alerts_count == 1
    assert p_ie.converged_incidents_count == 1
    assert p_ie.clusters[0].rca_report is not None
    assert p_ie.clusters[0].rca_report.root_cause_layer is not None
    assert p_ie.clusters[0].rca_report.root_cause_layer.value == "L1_NMS"
    assert p_ie.clusters[0].rca_report.fault_type == "NMS_METRIC_IE_MISSING"
