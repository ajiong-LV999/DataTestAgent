"""
Two-Stage Daily Patrol & Alert Convergence Engine:
  - Stage 1: Lightweight SQL & statistical baseline scan over ALL Web UI tables (0 LLM calls).
  - Stage 2: Lineage LCA clustering to converge N anomalous tables into minimal independent clusters,
             then trigger Multi-Agent RCA once per cluster (suppressing alert storms!).
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from datascope.agents.graph import DataTroubleshootingOrchestrator
from datascope.core.config import Settings, get_settings
from datascope.core.models import PatrolCluster, PatrolReport, PatrolTableCheck
from datascope.lineage.engine import LineageEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.tools.diagnostic_tools import DiagnosticToolkit


class DailyPatrolEngine:
    """Runs daily health checks on all Web-facing feature tables with lineage alert convergence."""

    def __init__(
        self,
        settings: Settings | None = None,
        lineage: LineageEngine | None = None,
        orchestrator: DataTroubleshootingOrchestrator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.lineage = lineage or LineageEngine(self.settings.lineage_path)
        self.simulator = BigDataSimulator(self.settings, self.lineage)
        self.orchestrator = orchestrator or DataTroubleshootingOrchestrator(
            self.settings, self.lineage
        )
        self._scheduler: BackgroundScheduler | None = None
        self.latest_report: PatrolReport | None = None

    def run_patrol(self, persist_traces: bool = True) -> PatrolReport:
        """Execute Stage-1 full table health scan + Stage-2 lineage-converged RCA."""
        t0 = time.perf_counter()
        self.simulator.ensure_initialized()
        toolkit = DiagnosticToolkit(self.settings, self.lineage)
        # Allow scanning all 8+ Web tables in Stage 1 without tripping single-diagnosis budget
        toolkit.settings = self.settings.model_copy(update={"max_tool_calls": 100})

        clock = toolkit.get_platform_clock()
        target_date = clock["current_date"]
        target_hour = clock["current_hour"]
        patrol_id = f"PATROL-{uuid.uuid4().hex[:8].upper()}"

        table_checks: list[PatrolTableCheck] = []
        anomalous_tables: list[str] = []
        missing_sites_by_table: dict[str, list[str]] = {}
        anomalous_metrics_by_table: dict[str, list[str]] = {}

        # Stage 1: Pure deterministic rule + 3-sigma baseline + column null_rate check (ZERO LLM calls)
        for feat in self.lineage.features.values():
            for wt in feat.web_tables:
                tname = wt["name"]
                gran = wt["granularity"]
                part_key = target_date if gran == "day" else target_hour
                res = toolkit.check_web_table_health(tname, part_key)
                m = res.evidence.metrics
                anom_metrics = list(m.get("anomalous_metrics", []))

                reasons: list[str] = []
                if res.evidence.status == "anomaly":
                    anomalous_tables.append(tname)
                    if m["row_count"] == 0:
                        reasons.append("数据断流(0行)")
                    elif m["drop_ratio"] >= 0.35:
                        reasons.append(f"条数骤降 {m['drop_ratio'] * 100:.1f}%")
                    if m["missing_sites"]:
                        reasons.append(f"缺失站点: {', '.join(m['missing_sites'])}")
                        missing_sites_by_table[tname] = list(m["missing_sites"])
                    if anom_metrics:
                        reasons.append(f"静默指标空值: {', '.join(anom_metrics)}")
                        anomalous_metrics_by_table[tname] = anom_metrics

                table_checks.append(
                    PatrolTableCheck(
                        feature_id=feat.id,
                        feature_name=feat.name,
                        table_name=tname,
                        granularity=gran,
                        partition_key=part_key,
                        row_count=int(m["row_count"]),
                        baseline_mean=float(m["baseline_mean"]),
                        baseline_std=float(m["baseline_std"]),
                        drop_ratio=float(m["drop_ratio"]),
                        active_sites=int(m["active_sites"]),
                        expected_sites=int(m["expected_sites"]),
                        missing_sites=list(m["missing_sites"]),
                        anomalous_metrics=anom_metrics,
                        status="anomaly" if res.evidence.status == "anomaly" else "healthy",
                        anomaly_reasons=reasons,
                    )
                )

        total_checked = len(table_checks)
        raw_alerts = len(anomalous_tables)
        healthy_count = total_checked - raw_alerts

        # Fast exit if everything is healthy -> 0 LLM calls!
        if not anomalous_tables:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            report = PatrolReport(
                patrol_id=patrol_id,
                target_date=target_date,
                target_hour=target_hour,
                total_tables_checked=total_checked,
                healthy_tables_count=healthy_count,
                anomalous_tables_count=0,
                raw_alerts_count=0,
                converged_incidents_count=0,
                alert_convergence_ratio=1.0,
                stage1_llm_calls=0,
                total_latency_ms=elapsed_ms,
                table_checks=table_checks,
                clusters=[],
                summary=f"每日巡检通过：全部 {total_checked} 张顶层 Web 特性表数据新鲜度、条数基线及站点覆盖均正常（Stage 1 零 LLM 消耗）。",
            )
            self.latest_report = report
            return report

        # Stage 2: Lineage LCA Clustering & Alert Convergence (Table-Level + Metric-Level!)
        # Separate pure silent metric-column anomalies from table-level outage/drop anomalies
        metric_only_tables = {
            t for t in anomalous_tables
            if t in anomalous_metrics_by_table
            and next(c for c in table_checks if c.table_name == t).row_count > 0
            and next(c for c in table_checks if c.table_name == t).drop_ratio < 0.35
        }
        table_level_anomalies = [t for t in anomalous_tables if t not in metric_only_tables]

        raw_clusters = self.lineage.cluster_anomalous_tables(table_level_anomalies)

        # Group silent metric anomalies by shared metric_id (column-level alert convergence!)
        if metric_only_tables:
            by_metric: dict[str, list[str]] = {}
            for t in sorted(metric_only_tables):
                for mid in anomalous_metrics_by_table[t]:
                    by_metric.setdefault(mid, []).append(t)
            for mid, mtables in by_metric.items():
                mmeta = self.lineage.metrics[mid]
                raw_clusters.append(
                    {
                        "common_ancestor_id": f"{mmeta.carbon_table}.{mmeta.carbon_column}",
                        "common_ancestor_layer": "L5_SPARK_CARBON",
                        "features": sorted({self.lineage.table_to_feature[t] for t in mtables}),
                        "tables": sorted(mtables),
                        "target_metric_id": mid,
                    }
                )

        patrol_clusters: list[PatrolCluster] = []

        for idx, cl in enumerate(raw_clusters, start=1):
            cluster_id = f"CL-{idx:02d}"
            rep_table = cl["tables"][0]
            target_metric_id = cl.get("target_metric_id")
            # Check if all tables in this cluster share the same single missing site
            common_missing_sites: list[str] = []
            site_sets = [
                set(missing_sites_by_table[t])
                for t in cl["tables"]
                if t in missing_sites_by_table and len(missing_sites_by_table[t]) == 1
            ]
            if site_sets:
                inter = set.intersection(*site_sets)
                if len(inter) == 1:
                    common_missing_sites = sorted(inter)

            if target_metric_id:
                auto_query = (
                    f"[巡检自动排查] {rep_table} 的指标 {target_metric_id} 在 {target_hour} "
                    f"出现静默空值异常，请沿字段级血缘定位根因"
                )
            elif common_missing_sites:
                auto_query = (
                    f"[巡检自动排查] 站点 {common_missing_sites[0]} 在 {rep_table} "
                    f"({target_hour}) 数据缺失，请定位根因"
                )
            else:
                gran = self.lineage.table_meta[rep_table]["granularity"]
                ts_label = target_date if gran == "day" else target_hour
                auto_query = f"[巡检自动排查] {rep_table} 在 {ts_label} 数据异常断流，请定位根因"

            rca_report = self.orchestrator.diagnose(auto_query, persist_trace=persist_traces)
            patrol_clusters.append(
                PatrolCluster(
                    cluster_id=cluster_id,
                    common_ancestor_id=cl["common_ancestor_id"],
                    common_ancestor_layer=cl["common_ancestor_layer"],
                    tables=cl["tables"],
                    features=cl["features"],
                    target_metric_id=target_metric_id,
                    missing_sites=common_missing_sites,
                    rca_report=rca_report,
                )
            )

        converged_count = len(patrol_clusters)
        convergence_ratio = (
            round(1.0 - (converged_count / raw_alerts), 4) if raw_alerts > 1 else 0.0
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        rc_briefs = []
        for pc in patrol_clusters:
            if pc.rca_report and pc.rca_report.root_cause_layer:
                rc_briefs.append(
                    f"{pc.cluster_id}: {pc.rca_report.root_cause_layer.value}/{pc.rca_report.root_cause_component} "
                    f"({pc.rca_report.fault_type}, 影响 {len(pc.tables)} 张表)"
                )

        summary = (
            f"巡检共检查 {total_checked} 张 Web 特性表，发现 {raw_alerts} 张表异常；"
            f"经血缘图谱收敛为 {converged_count} 起独立根因事件（告警收敛率 {convergence_ratio * 100:.1f}%）："
            + "；".join(rc_briefs)
        )

        report = PatrolReport(
            patrol_id=patrol_id,
            target_date=target_date,
            target_hour=target_hour,
            total_tables_checked=total_checked,
            healthy_tables_count=healthy_count,
            anomalous_tables_count=raw_alerts,
            raw_alerts_count=raw_alerts,
            converged_incidents_count=converged_count,
            alert_convergence_ratio=convergence_ratio,
            stage1_llm_calls=0,
            total_latency_ms=elapsed_ms,
            table_checks=table_checks,
            clusters=patrol_clusters,
            summary=summary,
        )
        self.latest_report = report
        return report

    def start_scheduler(self) -> dict[str, Any]:
        """Start daily APScheduler cron job."""
        if self._scheduler is None:
            self._scheduler = BackgroundScheduler()
            trigger = CronTrigger(
                hour=self.settings.patrol_cron_hour,
                minute=self.settings.patrol_cron_minute,
            )
            self._scheduler.add_job(
                self.run_patrol,
                trigger=trigger,
                id="daily_bigdata_patrol",
                replace_existing=True,
            )
            self._scheduler.start()
        job = self._scheduler.get_job("daily_bigdata_patrol")
        return {
            "running": True,
            "cron": f"{self.settings.patrol_cron_hour:02d}:{self.settings.patrol_cron_minute:02d} daily",
            "next_run_time": str(job.next_run_time) if job else None,
        }

    def stop_scheduler(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
