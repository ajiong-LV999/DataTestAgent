"""Unit tests for the NetworkX Lineage Engine and Hybrid BM25+Vector SOP RAG."""

from __future__ import annotations

from datascope.knowledge.rag import SOPKnowledgeBase
from datascope.lineage.engine import LineageEngine


def test_lineage_siblings_and_blast_radius() -> None:
    lineage = LineageEngine()

    # F1_TRAFFIC shares cd_pa_flow_agg with F2_QOE and F5_CDR
    siblings = lineage.get_sibling_features("F1_TRAFFIC")
    sib_ids = {s["feature_id"] for s in siblings}
    assert sib_ids == {"F2_QOE", "F5_CDR"}

    # F4_COVERAGE has dedicated cd_pa_rf_agg -> no siblings
    assert lineage.get_sibling_features("F4_COVERAGE") == []

    # Blast radius of cd_pa_flow_agg covers F1, F2, F5
    impact = lineage.get_downstream_impact("cd_pa_flow_agg")
    assert set(impact["features"]) == {"F1_TRAFFIC", "F2_QOE", "F5_CDR"}
    assert "dm_traffic_hour" in impact["tables"]
    assert "dm_qoe_hour" in impact["tables"]
    assert "dm_cdr_hour" in impact["tables"]


def test_lineage_alert_convergence_clustering() -> None:
    lineage = LineageEngine()

    # Shared CarbonData cd_pa_flow_agg outage -> 1 cluster
    c1 = lineage.cluster_anomalous_tables(
        ["dm_traffic_hour", "dm_traffic_day", "dm_qoe_hour", "dm_qoe_day", "dm_cdr_hour"]
    )
    assert len(c1) == 1
    assert c1[0]["common_ancestor_id"] == "cd_pa_flow_agg"

    # Compound fault: cd_pa_kpi_agg (F2+F3) + isolated F4 -> MUST stay 2 independent clusters!
    c2 = lineage.cluster_anomalous_tables(
        ["dm_qoe_hour", "dm_qoe_day", "dm_alarm_hour", "dm_alarm_day", "dm_coverage_day"]
    )
    assert len(c2) == 2
    ancestors = {c["common_ancestor_id"] for c in c2}
    assert ancestors == {"cd_pa_kpi_agg", "F4_COVERAGE"}


def test_hybrid_rag_sop_retrieval() -> None:
    kb = SOPKnowledgeBase()

    res_spark = kb.search(
        "ExecutorLostFailure OutOfMemoryError GC overhead limit exceeded DATA_SKEW",
        layer_hint="L5_SPARK_CARBON",
        fault_type_hint="SPARK_PA_OOM_DATA_SKEW",
    )
    assert res_spark and res_spark[0].case_id == "SOP-L5-001"

    res_nms = kb.search("网管侧发送队列堆积 SFTP限流", layer_hint="L1_NMS")
    assert res_nms and res_nms[0].case_id == "SOP-L1-001"

    res_sig = kb.search("采集盘满 0字节 ENOSPC", layer_hint="L2_RAW_SIG")
    assert res_sig and res_sig[0].case_id == "SOP-L2-002"

    res_formula = kb.search("SPARK_METRIC_FORMULA_BUG FORMULA_NULL_OUTPUT 指标公式", layer_hint="L5_SPARK_CARBON")
    assert res_formula and res_formula[0].case_id == "SOP-L5-003"


def test_column_level_metric_lineage_and_impact() -> None:
    lineage = LineageEngine()
    # avg_rtt_ms is shared by F2_QOE and F5_CDR (NOT F1_TRAFFIC even though all 3 share cd_pa_flow_agg!)
    m_rtt = lineage.resolve_metric("平均时延 avg_rtt_ms")
    assert m_rtt is not None and m_rtt.id == "avg_rtt_ms"
    impact_rtt = lineage.get_metric_impact("avg_rtt_ms")
    assert set(impact_rtt["features"]) == {"F2_QOE", "F5_CDR"}

    # video_stall_rate is used ONLY by F2_QOE on shared cd_pa_flow_agg
    m_vid = lineage.resolve_metric("视频卡顿率")
    assert m_vid is not None and m_vid.sig_ie_tag == "0x2004"
    assert lineage.get_metric_impact("video_stall_rate")["features"] == ["F2_QOE"]
