"""
Automated LLMOps Benchmark Evaluation Runner for DataScope-MAS.

Evaluates:
  1. All 11 injected fault scenarios + healthy baseline via LangGraph Multi-Agent RCA
     - Top-1 Root Cause Layer Accuracy
     - Component & Fault-Type Exact Match
     - Blast Radius (Impact Scope) F1
     - First-Fail Boundary Verification Rate & Evidence Groundedness
     - Average Tool Calls, Latency, & Hop Reduction vs Linear 6-Layer Scan
  2. Daily Patrol & Alert Convergence Benchmark (Healthy, Shared-Carbon, Full-Outage, Compound)
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

# Ensure src is importable when executed directly as `python eval/run_benchmark.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from datascope.agents.graph import DataTroubleshootingOrchestrator
from datascope.core.config import get_settings
from datascope.patrol.engine import DailyPatrolEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.simulator.scenarios import FAULT_SCENARIOS

console = Console()


def _f1_score(predicted: set[str], expected: set[str]) -> float:
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    inter = len(predicted & expected)
    if inter == 0:
        return 0.0
    p = inter / len(predicted)
    r = inter / len(expected)
    return round(2 * p * r / (p + r), 4)


def run_benchmark() -> dict[str, Any]:
    settings = get_settings()
    sim = BigDataSimulator(settings)
    orchestrator = DataTroubleshootingOrchestrator(settings)
    patrol = DailyPatrolEngine(settings, orchestrator=orchestrator)

    rca_results: list[dict[str, Any]] = []

    for sc_id, spec in FAULT_SCENARIOS.items():
        sim.inject_scenario(sc_id, reset_first=True)
        report = orchestrator.diagnose(spec.sample_query, persist_trace=False)

        # Ground truth for interactive query (for SC11 compound fault, sample query asks about F4)
        exp_layer = "L6_FEATURE_SERVING" if spec.is_compound else spec.layer
        exp_comp = "F4_COVERAGE" if spec.is_compound else spec.component
        exp_fault = "FEATURE_CONTAINER_CRASH" if spec.is_compound else spec.fault_type
        exp_impact = {"F4_COVERAGE"} if spec.is_compound else set(spec.expected_affected_features)

        if sc_id == "HEALTHY":
            layer_ok = report.status == "healthy"
            comp_ok = report.status == "healthy"
            fault_ok = report.status == "healthy"
            f1 = 1.0 if not report.impact_scope.affected_features else 0.0
        else:
            layer_ok = (report.root_cause_layer is not None) and (
                report.root_cause_layer.value == exp_layer
            )
            comp_ok = report.root_cause_component == exp_comp
            fault_ok = report.fault_type == exp_fault
            f1 = _f1_score(set(report.impact_scope.affected_features), exp_impact)

        ev_ids_in_chain = {e.evidence_id for e in report.evidence_chain}
        grounded = bool(ev_ids_in_chain) and set(report.cited_evidence_ids).issubset(ev_ids_in_chain)

        rca_results.append(
            {
                "scenario_id": sc_id,
                "expected_layer": exp_layer,
                "predicted_layer": report.root_cause_layer.value if report.root_cause_layer else report.status.upper(),
                "expected_fault": exp_fault,
                "predicted_fault": report.fault_type or "NONE",
                "layer_ok": layer_ok,
                "component_ok": comp_ok,
                "fault_ok": fault_ok,
                "boundary_verified": report.first_fail_boundary_verified,
                "grounded": grounded,
                "blast_radius_f1": f1,
                "strategy": report.strategy_used,
                "layers_checked": len(report.layers_checked),
                "hop_reduction_pct": report.metrics.hop_reduction_pct,
                "tool_calls": report.metrics.tool_calls_count,
                "latency_ms": report.metrics.total_latency_ms,
            }
        )

    # Patrol & Alert Convergence Benchmark
    patrol_cases = [
        ("HEALTHY", 0, 0),
        ("SC08_SPARK_OOM_SKEW", 5, 1),          # 5 web tables across F1/F2/F5 -> 1 shared root cause
        ("SC05_COLLECTOR_OOM", 8, 1),           # All 8 web tables -> 1 public root cause
        ("SC11_COMPOUND_FAULT", 5, 2),          # F2(2)+F3(2)+F4(1)=5 anomalous tables -> 2 distinct root causes!
        ("SC13_SPARK_FORMULA_BUG", 2, 1),       # Silent metric null across F2+F5 -> 1 shared column root cause!
        ("SC12_NMS_METRIC_IE_MISSING", 1, 1),   # Silent NMS IE missing on F2 only -> L1 root cause!
    ]
    patrol_results: list[dict[str, Any]] = []
    for sc_id, exp_raw, exp_conv in patrol_cases:
        sim.inject_scenario(sc_id, reset_first=True)
        pr = patrol.run_patrol(persist_traces=False)
        patrol_results.append(
            {
                "scenario_id": sc_id,
                "raw_alerts": pr.raw_alerts_count,
                "expected_raw": exp_raw,
                "converged_incidents": pr.converged_incidents_count,
                "expected_converged": exp_conv,
                "convergence_ratio_pct": round(pr.alert_convergence_ratio * 100, 1),
                "stage1_llm_calls": pr.stage1_llm_calls,
                "passed": pr.raw_alerts_count == exp_raw and pr.converged_incidents_count == exp_conv,
            }
        )

    # Restore healthy state after benchmark
    sim.reset_healthy_environment()

    n = len(rca_results)
    fault_only = [r for r in rca_results if r["scenario_id"] != "HEALTHY"]
    summary = {
        "total_scenarios": n,
        "layer_accuracy_pct": round(sum(r["layer_ok"] for r in rca_results) / n * 100, 1),
        "component_accuracy_pct": round(sum(r["component_ok"] for r in rca_results) / n * 100, 1),
        "fault_type_accuracy_pct": round(sum(r["fault_ok"] for r in rca_results) / n * 100, 1),
        "boundary_verification_pct": round(
            sum(r["boundary_verified"] for r in rca_results) / n * 100, 1
        ),
        "evidence_groundedness_pct": round(sum(r["grounded"] for r in rca_results) / n * 100, 1),
        "avg_blast_radius_f1": round(statistics.mean(r["blast_radius_f1"] for r in rca_results), 4),
        "avg_hop_reduction_pct": round(
            statistics.mean(r["hop_reduction_pct"] for r in fault_only), 1
        ),
        "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in fault_only), 2),
        "p95_latency_ms": round(
            sorted(r["latency_ms"] for r in rca_results)[int(n * 0.95) - 1], 2
        ),
        "patrol_convergence_pass_rate_pct": round(
            sum(p["passed"] for p in patrol_results) / len(patrol_results) * 100, 1
        ),
    }

    payload = {"summary": summary, "rca_results": rca_results, "patrol_results": patrol_results}
    out_path = settings.data_dir / "benchmark_scorecard.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pretty Rich output
    tbl = Table(title="DataScope-MAS 15-Scenario Automated RCA Benchmark")
    tbl.add_column("Scenario", style="cyan")
    tbl.add_column("Exp Layer")
    tbl.add_column("Pred Layer")
    tbl.add_column("Fault Match")
    tbl.add_column("Boundary")
    tbl.add_column("Blast F1", justify="right")
    tbl.add_column("Checked/6", justify="right")
    tbl.add_column("Pruning%", justify="right")
    tbl.add_column("Tools", justify="right")
    tbl.add_column("Latency(ms)", justify="right")

    for r in rca_results:
        tbl.add_row(
            r["scenario_id"],
            r["expected_layer"],
            f"[green]{r['predicted_layer']}[/green]" if r["layer_ok"] else f"[red]{r['predicted_layer']}[/red]",
            "[green]PASS[/green]" if r["fault_ok"] else "[red]FAIL[/red]",
            "[green]YES[/green]" if r["boundary_verified"] else "[red]NO[/red]",
            f"{r['blast_radius_f1']:.2f}",
            f"{r['layers_checked']}/6",
            f"{r['hop_reduction_pct']:.1f}%",
            str(r["tool_calls"]),
            f"{r['latency_ms']:.1f}",
        )
    console.print(tbl)

    ptbl = Table(title="Daily Patrol & Alert Convergence Benchmark")
    ptbl.add_column("Scenario", style="cyan")
    ptbl.add_column("Raw Alerts", justify="right")
    ptbl.add_column("Converged", justify="right")
    ptbl.add_column("Suppression%", justify="right")
    ptbl.add_column("Stage1 LLM", justify="right")
    ptbl.add_column("Status")
    for p in patrol_results:
        ptbl.add_row(
            p["scenario_id"],
            str(p["raw_alerts"]),
            str(p["converged_incidents"]),
            f"{p['convergence_ratio_pct']:.1f}%",
            str(p["stage1_llm_calls"]),
            "[green]PASS[/green]" if p["passed"] else "[red]FAIL[/red]",
        )
    console.print(ptbl)
    console.print("\n[bold green]Benchmark Summary:[/bold green]", summary)
    console.print(f"[dim]Scorecard saved to: {out_path}[/dim]")
    return payload


if __name__ == "__main__":
    run_benchmark()
