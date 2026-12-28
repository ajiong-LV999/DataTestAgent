"""Typed LangGraph state definition for the multi-agent troubleshooting workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class TroubleshootingState(TypedDict, total=False):
    # Input & Intent
    query: str
    intent: dict[str, Any]
    target_feature_id: str | None
    target_feature_name: str | None
    target_table: str | None
    target_metric_id: str | None
    target_metric_name: str | None
    partition_key: str
    hour_key: str
    date_key: str
    site_id: str | None

    # Lineage & Planning
    strategy: str  # sibling_correlation | binary_search | site_fast_path | metric_lineage_drilldown | clarify
    upstream_carbons: list[str]
    sibling_features: list[dict[str, Any]]
    next_agent: str
    step_count: int

    # Collected Evidence & Layer Status
    evidence: list[dict[str, Any]]
    layers_checked: list[str]
    layer_status: dict[str, str]  # LayerId.value -> normal | anomaly | warning
    sibling_all_healthy: bool | None
    anomalous_siblings: list[str]
    healthy_siblings: list[str]
    suspect_carbon_table: str | None
    l4_hint: str | None
    l3_hint: str | None
    l2_hint: str | None
    l1_hint: str | None
    l6_container_hint: str | None

    # Diagnosis & Verification
    candidate_root_layer: str | None
    candidate_root_component: str | None
    candidate_fault_type: str | None
    boundary_verified: bool
    boundary_explanation: str
    verification_retry: int
    needs_upstream_proof_layer: str | None

    # Knowledge & Output
    matched_sops: list[dict[str, Any]]
    final_report: dict[str, Any] | None

    # LLMOps Accounting
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
