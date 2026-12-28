"""Read-only diagnostic toolkit covering L1 (NMS) through L6 (Top-Level Feature Web Tables)."""

from __future__ import annotations

import json
import re
import sqlite3
import statistics
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from datascope.core.config import Settings, get_settings
from datascope.core.models import EvidenceItem, LayerId, ToolResult
from datascope.lineage.engine import LineageEngine

SIG_FILENAME_PATTERN = re.compile(
    r"^(?P<site_id>SITE_[A-Z]+_\d+)_(?P<ts>\d{14})_(?P<rand>[0-9a-fA-F]+)_\.SIG$"
)


class ToolBudgetExceededError(RuntimeError):
    """Raised when an agent exceeds the configured maximum tool call budget."""


class DiagnosticToolkit:
    """
    Provides strictly read-only, schema-validated diagnostic tools for L1–L6.
    Tracks call counts, enforces safety budgets, and attaches verifiable Evidence IDs.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        lineage: LineageEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.lineage = lineage or LineageEngine(self.settings.lineage_path)
        self._evidence_seq = 0
        self.tool_calls_count = 0

    def reset_budget(self) -> None:
        self._evidence_seq = 0
        self.tool_calls_count = 0

    def _next_evidence_id(self) -> str:
        self._evidence_seq += 1
        return f"E{self._evidence_seq:02d}"

    def _consume_budget(self) -> None:
        self.tool_calls_count += 1
        if self.tool_calls_count > self.settings.max_tool_calls:
            raise ToolBudgetExceededError(
                f"Exceeded max tool call budget ({self.settings.max_tool_calls})"
            )

    @contextmanager
    def _connect_ro(self) -> Iterator[sqlite3.Connection]:
        uri = f"file:{self.settings.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=self.settings.tool_timeout_seconds)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _read_service_logs(
        self, service: str, hour_key: str, site_id: str | None = None
    ) -> list[dict[str, Any]]:
        log_path = self.settings.log_dir / f"{service}.jsonl"
        if not log_path.exists():
            return []
        matched: list[dict[str, Any]] = []
        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("hour_key") == hour_key:
                    if site_id is None or item.get("site_id") in ("ALL", site_id):
                        matched.append(item)
        return matched

    def get_platform_clock(self) -> dict[str, Any]:
        with self._connect_ro() as conn:
            rows = conn.execute("SELECT key, value FROM simulator_state").fetchall()
        data = {r["key"]: r["value"] for r in rows}
        return {
            "current_date": data.get("current_date", "2026-12-28"),
            "current_hour": data.get("current_hour", "2026-12-28 14:00"),
            "disk_usage_pct": float(data.get("disk_usage_pct", "42.5")),
        }

    # ------------------------------------------------------------------
    # L6: Top-level Feature Web Tables & Feature Service Containers
    # ------------------------------------------------------------------
    def check_web_table_health(
        self,
        table_name: str,
        partition_key: str,
        site_id: str | None = None,
    ) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()
        expected_sites = sorted(self.lineage.sites.keys())

        with self._connect_ro() as conn:
            if site_id:
                cur_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(row_count), 0) AS total_rows,
                           AVG(null_rate) AS avg_null
                    FROM web_table_partitions
                    WHERE table_name=? AND partition_key=? AND site_id=?
                    """,
                    (table_name, partition_key, site_id),
                ).fetchone()
                hist_rows = conn.execute(
                    """
                    SELECT row_count FROM web_table_partitions
                    WHERE table_name=? AND site_id=? AND partition_key < ?
                    ORDER BY partition_key DESC LIMIT 12
                    """,
                    (table_name, site_id, partition_key),
                ).fetchall()
                missing_sites = [site_id] if (cur_row["total_rows"] == 0) else []
                active_sites = 0 if cur_row["total_rows"] == 0 else 1
                expected_cnt = 1
            else:
                cur_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(row_count), 0) AS total_rows,
                           AVG(null_rate) AS avg_null
                    FROM web_table_partitions
                    WHERE table_name=? AND partition_key=?
                    """,
                    (table_name, partition_key),
                ).fetchone()
                site_rows = conn.execute(
                    """
                    SELECT site_id, row_count FROM web_table_partitions
                    WHERE table_name=? AND partition_key=?
                    """,
                    (table_name, partition_key),
                ).fetchall()
                present_nonzero = {r["site_id"] for r in site_rows if r["row_count"] > 0}
                missing_sites = sorted(set(expected_sites) - present_nonzero)
                active_sites = len(present_nonzero)
                expected_cnt = len(expected_sites)
                hist_rows = conn.execute(
                    """
                    SELECT partition_key, SUM(row_count) AS row_count
                    FROM web_table_partitions
                    WHERE table_name=? AND partition_key < ?
                    GROUP BY partition_key
                    ORDER BY partition_key DESC LIMIT 12
                    """,
                    (table_name, partition_key),
                ).fetchall()

        total_rows = int(cur_row["total_rows"] or 0)
        hist_vals = [int(r["row_count"]) for r in hist_rows if r["row_count"] > 0]
        baseline_mean = statistics.mean(hist_vals) if hist_vals else float(total_rows or 1)
        baseline_std = statistics.stdev(hist_vals) if len(hist_vals) >= 2 else baseline_mean * 0.05
        drop_ratio = max(0.0, (baseline_mean - total_rows) / max(baseline_mean, 1.0))

        # Also detect silent metric-column null anomalies on this table (even when total row_count is healthy!)
        anomalous_metrics: list[str] = []
        if not site_id:
            with self._connect_ro() as conn:
                mrows = conn.execute(
                    """
                    SELECT metric_id, null_rate FROM web_metric_stats
                    WHERE table_name=? AND partition_key=? AND null_rate >= 0.5
                    """,
                    (table_name, partition_key),
                ).fetchall()
                anomalous_metrics = [r["metric_id"] for r in mrows]

        anomalies: list[str] = []
        if total_rows == 0:
            anomalies.append("数据完全断流(row_count=0)")
        elif drop_ratio >= 0.35 or (baseline_mean - total_rows) > max(3 * baseline_std, baseline_mean * 0.25):
            anomalies.append(f"数据量骤降 {drop_ratio * 100:.1f}% (当前 {total_rows} vs 基线 {baseline_mean:.0f})")
        if missing_sites:
            anomalies.append(f"缺失站点数据: {', '.join(missing_sites)}")
        if anomalous_metrics:
            anomalies.append(f"静默指标列空值异常(null_rate>=50%): {', '.join(anomalous_metrics)}")

        status = "anomaly" if anomalies else "normal"
        scope_label = f"站点 {site_id}" if site_id else f"全网({active_sites}/{expected_cnt} 站点有数)"
        summary = (
            f"Web表 {table_name} 分区 [{partition_key}] ({scope_label}) "
            f"{'异常: ' + '; '.join(anomalies) if anomalies else f'健康正常 (rows={total_rows}, 基线={baseline_mean:.0f})'}"
        )

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L6_FEATURE_SERVING,
            component=table_name,
            tool_name="check_web_table_health",
            status=status,
            summary=summary,
            metrics={
                "table_name": table_name,
                "partition_key": partition_key,
                "site_id": site_id,
                "row_count": total_rows,
                "baseline_mean": round(baseline_mean, 1),
                "baseline_std": round(baseline_std, 1),
                "drop_ratio": round(drop_ratio, 4),
                "active_sites": active_sites,
                "expected_sites": expected_cnt,
                "missing_sites": missing_sites,
                "anomalous_metrics": anomalous_metrics,
            },
            raw_snippet=f"SELECT SUM(row_count) FROM {table_name} WHERE partition='{partition_key}' => {total_rows} (missing_sites={missing_sites}, anomalous_metrics={anomalous_metrics})",
        )
        return ToolResult(
            success=True,
            tool_name="check_web_table_health",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def check_feature_container(self, feature_id: str, partition_key: str) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()
        feat = self.lineage.features[feature_id]

        with self._connect_ro() as conn:
            jobs = conn.execute(
                """
                SELECT * FROM feature_jobs
                WHERE feature_id=? AND partition_key=?
                """,
                (feature_id, partition_key),
            ).fetchall()

        # Check logs against hour partition or date prefix
        hour_for_log = partition_key if len(partition_key) > 10 else self.get_platform_clock()["current_hour"]
        logs = self._read_service_logs(feat.container, hour_for_log)
        err_logs = [lg for lg in logs if lg["level"] in ("ERROR", "FATAL")]
        failed_jobs = [dict(j) for j in jobs if j["status"] != "SUCCESS"]

        fault_hint = None
        if failed_jobs or err_logs:
            first_err = failed_jobs[0] if failed_jobs else {}
            err_code = first_err.get("error_code") or (err_logs[0].get("error_code") if err_logs else "")
            if err_code == "SQL_EXECUTION_ERROR":
                fault_hint = "FEATURE_SQL_SCHEMA_ERROR"
            elif err_code == "CONTAINER_DOWN":
                fault_hint = "FEATURE_CONTAINER_CRASH"
            else:
                fault_hint = "FEATURE_SQL_SCHEMA_ERROR"

            raw_msg = first_err.get("error_message") or (err_logs[0]["message"] if err_logs else "")
            summary = f"特性服务容器 {feat.container} ({feature_id}) 任务执行失败: {err_code} - {raw_msg}"
            status = "anomaly"
        else:
            raw_msg = logs[-1]["message"] if logs else "All feature jobs succeeded."
            summary = f"特性服务容器 {feat.container} ({feature_id}) 运行与调度日志正常，无容器级报错。"
            status = "normal"

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L6_FEATURE_SERVING,
            component=feature_id,
            tool_name="check_feature_container",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "feature_id": feature_id,
                "container": feat.container,
                "failed_jobs_count": len(failed_jobs),
                "error_logs_count": len(err_logs),
            },
            raw_snippet=raw_msg,
        )
        return ToolResult(
            success=True,
            tool_name="check_feature_container",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # L5: Spark PA Aggregation & CarbonData Layer
    # ------------------------------------------------------------------
    def check_carbon_and_spark_pa(
        self,
        carbon_table: str,
        hour_key: str,
        site_id: str | None = None,
    ) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()

        with self._connect_ro() as conn:
            job = conn.execute(
                "SELECT * FROM spark_pa_jobs WHERE carbon_table=? AND hour_key=?",
                (carbon_table, hour_key),
            ).fetchone()
            if site_id:
                cd_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(row_count), 0) AS total_rows,
                           GROUP_CONCAT(DISTINCT lock_status) AS locks,
                           GROUP_CONCAT(DISTINCT segment_status) AS segs
                    FROM carbon_partitions
                    WHERE carbon_table=? AND hour_key=? AND site_id=?
                    """,
                    (carbon_table, hour_key, site_id),
                ).fetchone()
            else:
                cd_row = conn.execute(
                    """
                    SELECT COALESCE(SUM(row_count), 0) AS total_rows,
                           GROUP_CONCAT(DISTINCT lock_status) AS locks,
                           GROUP_CONCAT(DISTINCT segment_status) AS segs
                    FROM carbon_partitions
                    WHERE carbon_table=? AND hour_key=?
                    """,
                    (carbon_table, hour_key),
                ).fetchone()

        total_rows = int(cd_row["total_rows"] or 0)
        job_status = job["status"] if job else "MISSING"
        err_code = job["error_code"] if job else ""
        err_msg = job["error_message"] if job else ""
        locks = cd_row["locks"] or "UNLOCKED"
        input_rows = int(job["input_rows"]) if job else 0

        fault_hint = None
        if err_code == "SPARK_OOM_DATA_SKEW":
            fault_hint = "SPARK_PA_OOM_DATA_SKEW"
            status = "anomaly"
            summary = f"L5 Spark PA 汇聚作业 ({carbon_table}) 因数据倾斜发生 Executor OOM，输入 {input_rows} 行但产出 0 行。"
        elif err_code == "CARBON_LOCK_TIMEOUT" or "LOCK_TIMEOUT" in locks:
            fault_hint = "CARBON_LOCK_TIMEOUT"
            status = "anomaly"
            summary = f"L5 CarbonData 表 {carbon_table} 发生写锁冲突超时 (LOCK_TIMEOUT)，分区写入失败。"
        elif err_code == "UPSTREAM_LAG":
            fault_hint = "UPSTREAM_NO_DATA"
            status = "anomaly"
            summary = f"L5 CarbonData 表 {carbon_table} 分区 [{hour_key}] 数据量严重骤降 ({total_rows} 行)，Spark 作业输入不足（疑似上游 L3/L4 积压延迟）。"
        elif job_status == "UPSTREAM_EMPTY" or (total_rows == 0 and input_rows == 0):
            fault_hint = "UPSTREAM_NO_DATA"
            status = "anomaly"
            summary = f"L5 CarbonData 表 {carbon_table} 分区 [{hour_key}] 产出 0 行，Spark PA 输入为 0（疑似上游 L4 Hadoop 无数据）。"
        elif total_rows == 0:
            fault_hint = "UPSTREAM_NO_DATA" if site_id else "SPARK_PA_OOM_DATA_SKEW"
            status = "anomaly"
            summary = (
                f"L5 CarbonData 表 {carbon_table} 在站点 {site_id} 分区 [{hour_key}] 数据为 0 行（Spark 作业状态: {job_status}）。"
                if site_id
                else f"L5 CarbonData 表 {carbon_table} 分区 [{hour_key}] 数据为 0 行。"
            )
        else:
            status = "normal"
            summary = f"L5 Spark PA 作业 ({job['job_id'] if job else carbon_table}) 成功，CarbonData 表 {carbon_table} 分区 [{hour_key}] 正常产出 {total_rows} 行。"

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L5_SPARK_CARBON,
            component=carbon_table,
            tool_name="check_carbon_and_spark_pa",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "carbon_table": carbon_table,
                "hour_key": hour_key,
                "job_status": job_status,
                "input_rows": input_rows,
                "carbon_rows": total_rows,
                "lock_status": locks,
                "error_code": err_code,
            },
            raw_snippet=err_msg or f"spark_job={job_status}, input={input_rows}, carbon_rows={total_rows}, locks={locks}",
        )
        return ToolResult(
            success=True,
            tool_name="check_carbon_and_spark_pa",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # L4: Binary Parser & Hadoop/HDFS Ingest Container
    # ------------------------------------------------------------------
    def check_parser_and_hadoop(self, hour_key: str, site_id: str | None = None) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()

        with self._connect_ro() as conn:
            if site_id:
                rows = conn.execute(
                    "SELECT * FROM hadoop_partitions WHERE hour_key=? AND site_id=?",
                    (hour_key, site_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM hadoop_partitions WHERE hour_key=?",
                    (hour_key,),
                ).fetchall()

        parsed_total = sum(int(r["parsed_rows"]) for r in rows)
        failed_total = sum(int(r["failed_rows"]) for r in rows)
        hdfs_total = sum(int(r["hdfs_written_rows"]) for r in rows)
        error_codes = sorted({r["error_code"] for r in rows if r["error_code"]})
        parse_statuses = sorted({r["parse_status"] for r in rows})
        hdfs_statuses = sorted({r["hdfs_status"] for r in rows})
        logs = self._read_service_logs("sig-parser-hdfs-svc", hour_key, site_id=site_id)
        err_logs = [lg for lg in logs if lg["level"] == "ERROR"]

        fault_hint = None
        if "BINARY_PROTOCOL_MISMATCH" in error_codes:
            fault_hint = "PARSER_BINARY_PROTOCOL_ERROR"
            status = "anomaly"
            summary = f"L4 二进制解析容器解码失败 (BINARY_PROTOCOL_MISMATCH)，失败 {failed_total} 条，Hadoop 入库 0 行。"
        elif "HDFS_WRITE_TIMEOUT" in error_codes:
            fault_hint = "HDFS_WRITE_TIMEOUT"
            status = "anomaly"
            summary = f"L4 二进制解析成功 ({parsed_total} 行)，但写入 Hadoop/HDFS 超时失败 (HDFS_WRITE_TIMEOUT)，入库 0 行。"
        elif "EMPTY_FILE_INPUT" in error_codes:
            fault_hint = "UPSTREAM_EMPTY_FILE"
            status = "anomaly"
            summary = f"L4 解析容器收到空文件输入 (EMPTY_FILE_INPUT)，Hadoop 入库 0 行（需追查 L2 原始 .SIG 文件大小）。"
        elif "UPSTREAM_LAG" in error_codes:
            fault_hint = "UPSTREAM_NO_INPUT"
            status = "anomaly"
            summary = f"L4 Hadoop 分区 [{hour_key}] 入库量严重偏低 ({hdfs_total} 行，状态 PARTIAL_DELAY)，上游采集输入存在严重延迟/积压。"
        elif hdfs_total == 0:
            fault_hint = "UPSTREAM_NO_INPUT"
            status = "anomaly"
            summary = f"L4 Hadoop 分区 [{hour_key}] ({site_id or '全网'}) 入库 0 行，解析输入为空（疑似上游 L3 采集或 L2/L1 断流）。"
        else:
            status = "normal"
            summary = f"L4 解析与 Hadoop 入库正常，分区 [{hour_key}] ({site_id or '全网'}) 成功解析并写入 HDFS {hdfs_total} 行。"

        raw_snippet = (
            err_logs[0]["message"]
            if err_logs
            else f"parsed={parsed_total}, failed={failed_total}, hdfs_written={hdfs_total}, parse_status={parse_statuses}, hdfs_status={hdfs_statuses}"
        )

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L4_PARSER_HADOOP,
            component="parser_hdfs_container",
            tool_name="check_parser_and_hadoop",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "hour_key": hour_key,
                "site_id": site_id,
                "parsed_rows": parsed_total,
                "failed_rows": failed_total,
                "hdfs_written_rows": hdfs_total,
                "error_codes": error_codes,
            },
            raw_snippet=raw_snippet,
        )
        return ToolResult(
            success=True,
            tool_name="check_parser_and_hadoop",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # L3: Collector Service Container
    # ------------------------------------------------------------------
    def check_collector_service(self, hour_key: str) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()

        with self._connect_ro() as conn:
            run = conn.execute(
                "SELECT * FROM collector_runs WHERE hour_key=?", (hour_key,)
            ).fetchone()

        logs = self._read_service_logs("sig-collector-svc", hour_key)
        err_logs = [lg for lg in logs if lg["level"] in ("ERROR", "WARN")]

        container_status = run["container_status"] if run else "UNKNOWN"
        files_expected = int(run["files_expected"]) if run else len(self.lineage.sites)
        files_collected = int(run["files_collected"]) if run else 0
        backlog_files = int(run["backlog_files"]) if run and "backlog_files" in run.keys() else 0
        lag_seconds = int(run["lag_seconds"]) if run else 0
        restart_count = int(run["restart_count"]) if run else 0
        error_code = run["error_code"] if run else ""

        fault_hint = None
        if container_status != "RUNNING" or error_code == "OOMKilled":
            fault_hint = "COLLECTOR_CONTAINER_OOM"
            status = "anomaly"
            summary = (
                f"L3 采集服务容器 sig-collector-svc 异常 ({container_status}, error={error_code}, "
                f"重启 {restart_count} 次)，本时段采集 {files_collected}/{files_expected} 个 .SIG 文件。"
            )
        elif error_code == "COLLECTOR_BACKLOG_LAG" or backlog_files >= 5 or (lag_seconds >= 600 and files_collected > 0 and files_collected < files_expected):
            fault_hint = "COLLECTOR_BACKLOG_LAG"
            status = "anomaly"
            summary = (
                f"L3 采集服务容器虽为 RUNNING，但消费严重积压 (backlog_files={backlog_files}, "
                f"lag={lag_seconds}s)，仅采入 {files_collected}/{files_expected} 个 .SIG 文件！"
            )
        elif files_collected < files_expected:
            fault_hint = "UPSTREAM_FILES_INCOMPLETE"
            status = "warning"
            summary = (
                f"L3 采集服务容器运行正常 (RUNNING)，但仅采到 {files_collected}/{files_expected} 个 .SIG 文件（需核查 L2 原始文件目录）。"
            )
        else:
            status = "normal"
            summary = f"L3 采集服务容器健康运行 (RUNNING)，已按时采集 {files_collected}/{files_expected} 个 .SIG 文件。"

        raw_snippet = (
            err_logs[0]["message"]
            if err_logs
            else f"container={container_status}, collected={files_collected}/{files_expected}, restarts={restart_count}"
        )

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L3_COLLECTOR,
            component="collector_container",
            tool_name="check_collector_service",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "hour_key": hour_key,
                "container_status": container_status,
                "files_expected": files_expected,
                "files_collected": files_collected,
                "restart_count": restart_count,
                "error_code": error_code,
            },
            raw_snippet=raw_snippet,
        )
        return ToolResult(
            success=True,
            tool_name="check_collector_service",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # L2: Raw .SIG File Server Landing Directory
    # ------------------------------------------------------------------
    def scan_raw_sig_files(self, hour_key: str, site_id: str | None = None) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()

        dt_ts = datetime.strptime(hour_key, "%Y-%m-%d %H:%M").strftime("%Y%m%d%H%M%S")
        expected_sites = [site_id] if site_id else sorted(self.lineage.sites.keys())
        clock = self.get_platform_clock()
        disk_usage_pct = clock["disk_usage_pct"]

        found_files: dict[str, dict[str, Any]] = {}
        zero_byte_files: list[str] = []
        bad_header_files: list[str] = []

        if self.settings.sig_dir.exists():
            for path in sorted(self.settings.sig_dir.glob("*.SIG")):
                m = SIG_FILENAME_PATTERN.match(path.name)
                if not m:
                    continue
                if m.group("ts") != dt_ts:
                    continue
                f_site = m.group("site_id")
                if site_id and f_site != site_id:
                    continue
                size = path.stat().st_size
                header = path.read_bytes()[:8] if size >= 8 else b""
                found_files[f_site] = {
                    "filename": path.name,
                    "size_bytes": size,
                    "magic": header[:5].decode("ascii", errors="ignore"),
                }
                if size == 0:
                    zero_byte_files.append(path.name)
                elif not header.startswith(b"SIGV2"):
                    bad_header_files.append(path.name)

        missing_sites = sorted(set(expected_sites) - set(found_files.keys()))

        fault_hint = None
        if zero_byte_files or disk_usage_pct >= 95.0:
            fault_hint = "SIG_ZERO_BYTE_DISK_FULL"
            status = "anomaly"
            summary = (
                f"L2 采集服务器磁盘使用率 {disk_usage_pct}%，检测到 {len(zero_byte_files)} 个 0 字节损坏 .SIG 文件"
                f"（示例: {zero_byte_files[0] if zero_byte_files else 'N/A'}）。"
            )
        elif missing_sites:
            fault_hint = "SIG_FILE_MISSING"
            status = "anomaly"
            summary = (
                f"L2 采集服务器目录缺失 {len(missing_sites)}/{len(expected_sites)} 个站点 [{hour_key}] 的 .SIG 原始文件"
                f"（缺失站点: {', '.join(missing_sites[:4])}）。"
            )
        else:
            status = "normal"
            sample_name = next(iter(found_files.values()))["filename"] if found_files else ""
            extra = (
                f"（注意: 文件魔数版本非 SIGV2，共 {len(bad_header_files)} 个，需核查解析协议兼容性）"
                if bad_header_files
                else ""
            )
            summary = (
                f"L2 采集服务器原始 .SIG 文件完整落地 ({len(found_files)}/{len(expected_sites)} 个非空文件，"
                f"磁盘占用 {disk_usage_pct}%，示例: {sample_name}){extra}。"
            )

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L2_RAW_SIG,
            component="raw_sig_landing",
            tool_name="scan_raw_sig_files",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "hour_key": hour_key,
                "expected_count": len(expected_sites),
                "found_count": len(found_files),
                "missing_sites": missing_sites,
                "zero_byte_count": len(zero_byte_files),
                "bad_header_count": len(bad_header_files),
                "disk_usage_pct": disk_usage_pct,
                "sample_files": [v["filename"] for v in list(found_files.values())[:3]],
            },
            raw_snippet=(
                f"dir={self.settings.sig_dir.name}, ts={dt_ts}, found={len(found_files)}/{len(expected_sites)}, "
                f"zero_byte={len(zero_byte_files)}, disk={disk_usage_pct}%"
            ),
        )
        return ToolResult(
            success=True,
            tool_name="scan_raw_sig_files",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # L1: NMS Data Generation & Outbound Send Server
    # ------------------------------------------------------------------
    def check_nms_status(self, hour_key: str, site_id: str | None = None) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()

        with self._connect_ro() as conn:
            if site_id:
                rows = conn.execute(
                    "SELECT * FROM nms_metrics WHERE hour_key=? AND site_id=?",
                    (hour_key, site_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM nms_metrics WHERE hour_key=?",
                    (hour_key,),
                ).fetchall()

        gen_total = sum(int(r["generated_count"]) for r in rows)
        sent_total = sum(int(r["sent_count"]) for r in rows)
        max_backlog = max((int(r["queue_backlog"]) for r in rows), default=0)
        stopped_sites = [r["site_id"] for r in rows if int(r["generated_count"]) == 0]
        backlog_sites = [r["site_id"] for r in rows if int(r["queue_backlog"]) >= 5000]
        logs = self._read_service_logs("nms_gateway", hour_key, site_id=site_id)
        err_logs = [lg for lg in logs if lg["level"] == "ERROR"]

        fault_hint = None
        if backlog_sites or (gen_total > 0 and sent_total == 0):
            fault_hint = "NMS_SEND_BACKLOG"
            status = "anomaly"
            summary = (
                f"L1 网管侧数据生成正常 (generated={gen_total})，但发送通道严重堆积 "
                f"(sent={sent_total}, queue_backlog={max_backlog})！"
            )
        elif stopped_sites:
            fault_hint = "NMS_SITE_GEN_STOP"
            status = "anomaly"
            summary = f"L1 网管侧站点 {', '.join(stopped_sites)} 原始数据生成中断 (generated_count=0)！"
        else:
            status = "normal"
            summary = (
                f"L1 网管侧数据生成与发送均正常 (generated={gen_total}, sent={sent_total}, "
                f"max_backlog={max_backlog})。"
            )

        raw_snippet = (
            err_logs[0]["message"]
            if err_logs
            else f"generated={gen_total}, sent={sent_total}, max_backlog={max_backlog}, stopped_sites={stopped_sites}"
        )

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L1_NMS,
            component="nms_gateway",
            tool_name="check_nms_status",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "hour_key": hour_key,
                "site_id": site_id,
                "generated_count": gen_total,
                "sent_count": sent_total,
                "max_queue_backlog": max_backlog,
                "stopped_sites": stopped_sites,
                "backlog_sites": backlog_sites,
            },
            raw_snippet=raw_snippet,
        )
        return ToolResult(
            success=True,
            tool_name="check_nms_status",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # Column / Metric-Level Diagnostic Tools (L6 -> L5 -> L4 -> L2 -> L1)
    # ------------------------------------------------------------------
    def check_web_metric_health(
        self, table_name: str, metric_id: str, partition_key: str
    ) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()
        with self._connect_ro() as conn:
            row = conn.execute(
                """
                SELECT * FROM web_metric_stats
                WHERE table_name=? AND metric_id=? AND partition_key=?
                """,
                (table_name, metric_id, partition_key),
            ).fetchone()

        total_rows = int(row["total_rows"]) if row else 0
        null_rate = float(row["null_rate"]) if row else 1.0
        avg_val = float(row["avg_value"]) if row else 0.0

        is_anom = total_rows == 0 or null_rate >= 0.5
        status = "anomaly" if is_anom else "normal"
        summary = (
            f"L6 Web指标 {table_name}.{metric_id} [{partition_key}] 异常: 总行数={total_rows}（正常）但该指标空值率={null_rate * 100:.1f}%！"
            if (is_anom and total_rows > 0)
            else (
                f"L6 Web指标 {table_name}.{metric_id} [{partition_key}] 断流 (rows=0, null_rate=100%)。"
                if is_anom
                else f"L6 Web指标 {table_name}.{metric_id} [{partition_key}] 健康 (rows={total_rows}, null_rate={null_rate * 100:.2f}%, avg={avg_val})。"
            )
        )
        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L6_FEATURE_SERVING,
            component=f"{table_name}.{metric_id}",
            tool_name="check_web_metric_health",
            status=status,
            summary=summary,
            fault_hint="METRIC_SILENT_NULL" if (is_anom and total_rows > 0) else None,
            metrics={
                "table_name": table_name,
                "metric_id": metric_id,
                "partition_key": partition_key,
                "total_rows": total_rows,
                "null_rate": null_rate,
                "avg_value": avg_val,
            },
            raw_snippet=f"SELECT COUNT(*), AVG(CASE WHEN {metric_id} IS NULL THEN 1 ELSE 0 END) FROM {table_name} => rows={total_rows}, null_rate={null_rate}",
        )
        return ToolResult(
            success=True,
            tool_name="check_web_metric_health",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def check_carbon_metric_column(self, metric_id: str, hour_key: str) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()
        m = self.lineage.metrics[metric_id]
        with self._connect_ro() as conn:
            row = conn.execute(
                """
                SELECT * FROM carbon_column_stats
                WHERE carbon_table=? AND carbon_column=? AND hour_key=?
                """,
                (m.carbon_table, m.carbon_column, hour_key),
            ).fetchone()

        total_rows = int(row["total_rows"]) if row else 0
        null_rate = float(row["null_rate"]) if row else 1.0
        f_status = row["formula_status"] if row else "MISSING"
        f_ver = row["formula_version"] if row else ""
        err_detail = row["error_detail"] if row else ""

        fault_hint = None
        if f_status == "FORMULA_NULL_OUTPUT":
            fault_hint = "SPARK_METRIC_FORMULA_BUG"
            status = "anomaly"
            summary = (
                f"L5 CarbonData 列 {m.carbon_table}.{m.carbon_column} [{hour_key}] 空值率={null_rate * 100:.1f}% "
                f"（Spark作业成功且总行数={total_rows}正常），公式 {m.spark_formula}({f_ver}) 触发 FORMULA_NULL_OUTPUT！"
            )
        elif null_rate >= 0.5:
            fault_hint = "UPSTREAM_FIELD_NULL"
            status = "anomaly"
            summary = (
                f"L5 CarbonData 列 {m.carbon_table}.{m.carbon_column} [{hour_key}] 空值率={null_rate * 100:.1f}%，"
                f"公式状态={f_status}（疑似上游 L4 Hadoop 原始字段为空）。"
            )
        else:
            status = "normal"
            summary = f"L5 CarbonData 列 {m.carbon_table}.{m.carbon_column} [{hour_key}] 健康 (rows={total_rows}, null_rate={null_rate * 100:.2f}%)。"

        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L5_SPARK_CARBON,
            component=m.carbon_table,
            tool_name="check_carbon_metric_column",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "carbon_table": m.carbon_table,
                "carbon_column": m.carbon_column,
                "formula_name": m.spark_formula,
                "formula_version": f_ver,
                "formula_status": f_status,
                "total_rows": total_rows,
                "null_rate": null_rate,
            },
            raw_snippet=err_detail or f"column={m.carbon_table}.{m.carbon_column}, null_rate={null_rate}, formula={m.spark_formula}({f_ver})",
        )
        return ToolResult(
            success=True,
            tool_name="check_carbon_metric_column",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def check_hadoop_metric_field(self, metric_id: str, hour_key: str) -> ToolResult:
        self._consume_budget()
        t0 = time.perf_counter()
        m = self.lineage.metrics[metric_id]
        with self._connect_ro() as conn:
            row = conn.execute(
                "SELECT * FROM hadoop_field_stats WHERE hadoop_field=? AND hour_key=?",
                (m.hadoop_field, hour_key),
            ).fetchone()

        total_rows = int(row["total_rows"]) if row else 0
        null_rate = float(row["null_rate"]) if row else 1.0
        is_anom = total_rows == 0 or null_rate >= 0.5
        status = "anomaly" if is_anom else "normal"
        fault_hint = "UPSTREAM_FIELD_NULL" if is_anom else None

        summary = (
            f"L4 Hadoop 明细字段 {m.hadoop_field} [{hour_key}] 异常: 总行数={total_rows} 正常，但该字段空值率={null_rate * 100:.1f}%（需抽样解码 L2 .SIG 原始载荷检查 IE {m.sig_ie_tag}）。"
            if is_anom
            else f"L4 Hadoop 明细字段 {m.hadoop_field} [{hour_key}] 健康完整 (rows={total_rows}, 非空率={(1 - null_rate) * 100:.2f}%)。"
        )
        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L4_PARSER_HADOOP,
            component="parser_hdfs_container",
            tool_name="check_hadoop_metric_field",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "hadoop_field": m.hadoop_field,
                "total_rows": total_rows,
                "null_rate": null_rate,
            },
            raw_snippet=f"hadoop_field={m.hadoop_field}, total_rows={total_rows}, null_rate={null_rate}",
        )
        return ToolResult(
            success=True,
            tool_name="check_hadoop_metric_field",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def inspect_sig_metric_payload(self, metric_id: str, hour_key: str) -> ToolResult:
        """Physically sample & decode .SIG binary payload on disk to verify required TLV/IE tag presence."""
        self._consume_budget()
        t0 = time.perf_counter()
        m = self.lineage.metrics[metric_id]
        dt_ts = datetime.strptime(hour_key, "%Y-%m-%d %H:%M").strftime("%Y%m%d%H%M%S")

        sampled_files = 0
        tag_present_count = 0
        sample_name = ""
        observed_ies: list[str] = []

        if self.settings.sig_dir.exists():
            for path in sorted(self.settings.sig_dir.glob("*.SIG")):
                if dt_ts not in path.name:
                    continue
                sampled_files += 1
                if not sample_name:
                    sample_name = path.name
                raw = path.read_bytes()
                ie_match = re.search(rb"IE=([0-9a-zA-Z,xX]+);", raw)
                if ie_match:
                    tags = ie_match.group(1).decode("ascii", errors="ignore").split(",")
                    if not observed_ies:
                        observed_ies = tags
                    if m.sig_ie_tag in tags:
                        tag_present_count += 1

        missing_tag = sampled_files > 0 and tag_present_count == 0
        status = "anomaly" if (sampled_files == 0 or missing_tag) else "normal"
        fault_hint = "SIG_IE_TAG_MISSING" if missing_tag else ("SIG_FILE_MISSING" if sampled_files == 0 else None)

        summary = (
            f"L2 物理 .SIG 载荷抽样解码 ({sampled_files} 个文件, 示例 {sample_name}): 文件完整非空，"
            f"但载荷中缺失支撑指标 {metric_id} 所需的 IE 标签 {m.sig_ie_tag}（实测包含 IE={observed_ies}）！"
            if missing_tag
            else f"L2 物理 .SIG 载荷抽样解码 ({sampled_files} 个文件): 目标 IE 标签 {m.sig_ie_tag} 完整存在 ({tag_present_count}/{sampled_files})。"
        )
        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L2_RAW_SIG,
            component="raw_sig_landing",
            tool_name="inspect_sig_metric_payload",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "metric_id": metric_id,
                "required_ie_tag": m.sig_ie_tag,
                "sampled_files": sampled_files,
                "tag_present_count": tag_present_count,
                "observed_ies": observed_ies,
                "sample_file": sample_name,
            },
            raw_snippet=f"sample={sample_name}, required_ie={m.sig_ie_tag}, observed_ies={observed_ies}",
        )
        return ToolResult(
            success=True,
            tool_name="inspect_sig_metric_payload",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    def check_nms_ie_config(self, metric_id: str, hour_key: str) -> ToolResult:
        """Check L1 NMS southbound IE reporting template & switch configuration for a metric."""
        self._consume_budget()
        t0 = time.perf_counter()
        m = self.lineage.metrics[metric_id]
        with self._connect_ro() as conn:
            row = conn.execute(
                "SELECT * FROM nms_ie_config WHERE ie_tag=? AND hour_key=?",
                (m.sig_ie_tag, hour_key),
            ).fetchone()

        enabled = bool(row["enabled"]) if row else False
        reported_ratio = float(row["reported_ratio"]) if row else 0.0
        cfg_status = row["status"] if row else "MISSING"
        logs = self._read_service_logs("nms_gateway", hour_key)
        warn_logs = [lg for lg in logs if lg.get("error_code") == "NMS_METRIC_IE_MISSING"]

        is_anom = (not enabled) or reported_ratio < 0.5
        status = "anomaly" if is_anom else "normal"
        fault_hint = "NMS_METRIC_IE_MISSING" if is_anom else None

        summary = (
            f"L1 网管侧指标采集模板异常: {m.nms_ie_group} (IE {m.sig_ie_tag}) 开关状态=关闭(enabled=0, "
            f"reported_ratio={reported_ratio * 100:.1f}%, status={cfg_status})，导致源头 .SIG 未上报该字段！"
            if is_anom
            else f"L1 网管侧指标采集模板 {m.nms_ie_group} (IE {m.sig_ie_tag}) 已开启且上报率 {reported_ratio * 100:.1f}%。"
        )
        ev = EvidenceItem(
            evidence_id=self._next_evidence_id(),
            layer=LayerId.L1_NMS,
            component="nms_gateway",
            tool_name="check_nms_ie_config",
            status=status,
            summary=summary,
            fault_hint=fault_hint,
            metrics={
                "ie_group": m.nms_ie_group,
                "ie_tag": m.sig_ie_tag,
                "enabled": enabled,
                "reported_ratio": reported_ratio,
                "status": cfg_status,
            },
            raw_snippet=warn_logs[0]["message"] if warn_logs else f"ie_group={m.nms_ie_group}, enabled={enabled}, ratio={reported_ratio}",
        )
        return ToolResult(
            success=True,
            tool_name="check_nms_ie_config",
            evidence=ev,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
