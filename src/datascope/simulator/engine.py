"""High-fidelity 6-layer mock big-data environment and chaos fault injection engine."""

from __future__ import annotations

import json
import random
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from datascope.core.config import Settings, get_settings
from datascope.lineage.engine import LineageEngine
from datascope.simulator.scenarios import FAULT_SCENARIOS

DEFAULT_SIM_DATE = "2026-12-28"
DEFAULT_SIM_HOUR = "2026-12-28 14:00"


class BigDataSimulator:
    """
    Generates realistic 7-day baseline + 48-hour granular data across all 6 layers:
      - SQLite tables for NMS metrics, Collector runs, Hadoop partitions, Spark PA jobs,
        CarbonData partitions, Feature jobs, and Web day/hour tables.
      - Real local filesystem `.SIG` files formatted as `{SiteID}_{Timestamp}_{Random}_.SIG`.
      - Structured JSONL container logs per service.
    Supports deterministic reset and 11 chaos fault injection scenarios.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        lineage: LineageEngine | None = None,
        seed: int = 20261228,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.lineage = lineage or LineageEngine(self.settings.lineage_path)
        self.seed = seed

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.settings.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def is_initialized(self) -> bool:
        if not self.settings.db_path.exists():
            return False
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT value FROM simulator_state WHERE key = 'initialized'"
                ).fetchone()
                return bool(row and row["value"] == "true")
        except sqlite3.Error:
            return False

    def ensure_initialized(self) -> None:
        if not self.is_initialized():
            self.reset_healthy_environment()

    def get_state(self) -> dict[str, Any]:
        self.ensure_initialized()
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT key, value FROM simulator_state").fetchall()
        raw = {r["key"]: r["value"] for r in rows}
        return {
            "current_date": raw.get("current_date", DEFAULT_SIM_DATE),
            "current_hour": raw.get("current_hour", DEFAULT_SIM_HOUR),
            "disk_usage_pct": float(raw.get("disk_usage_pct", "42.5")),
            "active_scenario": raw.get("active_scenario", "HEALTHY"),
            "active_faults": json.loads(raw.get("active_faults", "[]")),
        }

    def reset_healthy_environment(
        self,
        current_date: str = DEFAULT_SIM_DATE,
        current_hour: str = DEFAULT_SIM_HOUR,
    ) -> dict[str, Any]:
        """Rebuild the entire 6-layer mock platform in a clean, healthy state."""
        rng = random.Random(self.seed)

        # Clean filesystem artifacts
        if self.settings.db_path.exists():
            self.settings.db_path.unlink()
        if self.settings.sig_dir.exists():
            shutil.rmtree(self.settings.sig_dir)
        if self.settings.log_dir.exists():
            shutil.rmtree(self.settings.log_dir)
        self.settings.ensure_dirs()

        conn = self._connect()
        try:
            self._create_schema(conn)
            self._populate_baseline(conn, rng, current_date, current_hour)
            self._set_state(conn, "initialized", "true")
            self._set_state(conn, "current_date", current_date)
            self._set_state(conn, "current_hour", current_hour)
            self._set_state(conn, "disk_usage_pct", "42.5")
            self._set_state(conn, "active_scenario", "HEALTHY")
            self._set_state(conn, "active_faults", "[]")
            conn.commit()
        finally:
            conn.close()

        return self.get_state()

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE simulator_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE nms_metrics (
                site_id TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                generated_count INTEGER NOT NULL,
                sent_count INTEGER NOT NULL,
                queue_backlog INTEGER NOT NULL,
                status TEXT NOT NULL,
                error_code TEXT,
                PRIMARY KEY (site_id, hour_key)
            );

            CREATE TABLE collector_runs (
                run_id TEXT PRIMARY KEY,
                hour_key TEXT NOT NULL,
                container_status TEXT NOT NULL,
                files_expected INTEGER NOT NULL,
                files_collected INTEGER NOT NULL,
                backlog_files INTEGER NOT NULL DEFAULT 0,
                lag_seconds INTEGER NOT NULL,
                restart_count INTEGER NOT NULL,
                error_code TEXT
            );

            CREATE TABLE nms_ie_config (
                ie_group TEXT NOT NULL,
                ie_tag TEXT NOT NULL,
                metric_id TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                reported_ratio REAL NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (ie_tag, hour_key)
            );

            CREATE TABLE hadoop_field_stats (
                hour_key TEXT NOT NULL,
                hadoop_field TEXT NOT NULL,
                metric_id TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                null_rate REAL NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (hour_key, hadoop_field)
            );

            CREATE TABLE carbon_column_stats (
                carbon_table TEXT NOT NULL,
                carbon_column TEXT NOT NULL,
                metric_id TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                null_rate REAL NOT NULL,
                formula_name TEXT NOT NULL,
                formula_version TEXT NOT NULL,
                formula_status TEXT NOT NULL,
                error_detail TEXT,
                PRIMARY KEY (carbon_table, carbon_column, hour_key)
            );

            CREATE TABLE web_metric_stats (
                table_name TEXT NOT NULL,
                feature_id TEXT NOT NULL,
                metric_id TEXT NOT NULL,
                partition_key TEXT NOT NULL,
                total_rows INTEGER NOT NULL,
                null_rate REAL NOT NULL,
                avg_value REAL NOT NULL,
                PRIMARY KEY (table_name, metric_id, partition_key)
            );

            CREATE TABLE hadoop_partitions (
                hour_key TEXT NOT NULL,
                site_id TEXT NOT NULL,
                parsed_rows INTEGER NOT NULL,
                failed_rows INTEGER NOT NULL,
                hdfs_written_rows INTEGER NOT NULL,
                parse_status TEXT NOT NULL,
                hdfs_status TEXT NOT NULL,
                error_code TEXT,
                PRIMARY KEY (hour_key, site_id)
            );

            CREATE TABLE spark_pa_jobs (
                job_id TEXT PRIMARY KEY,
                carbon_table TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                status TEXT NOT NULL,
                input_rows INTEGER NOT NULL,
                output_rows INTEGER NOT NULL,
                duration_sec INTEGER NOT NULL,
                error_code TEXT,
                error_message TEXT
            );

            CREATE TABLE carbon_partitions (
                carbon_table TEXT NOT NULL,
                hour_key TEXT NOT NULL,
                site_id TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                segment_status TEXT NOT NULL,
                lock_status TEXT NOT NULL,
                PRIMARY KEY (carbon_table, hour_key, site_id)
            );

            CREATE TABLE feature_jobs (
                job_id TEXT PRIMARY KEY,
                feature_id TEXT NOT NULL,
                container TEXT NOT NULL,
                table_name TEXT NOT NULL,
                partition_key TEXT NOT NULL,
                status TEXT NOT NULL,
                duration_sec INTEGER NOT NULL,
                error_code TEXT,
                error_message TEXT
            );

            CREATE TABLE web_table_partitions (
                table_name TEXT NOT NULL,
                feature_id TEXT NOT NULL,
                granularity TEXT NOT NULL,
                partition_key TEXT NOT NULL,
                site_id TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                null_rate REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (table_name, partition_key, site_id)
            );
            """
        )

    def _set_state(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO simulator_state (key, value) VALUES (?, ?)", (key, value)
        )

    def _append_log(
        self,
        service: str,
        level: str,
        hour_key: str,
        message: str,
        error_code: str = "",
        site_id: str = "ALL",
    ) -> None:
        log_path = self.settings.log_dir / f"{service}.jsonl"
        entry = {
            "ts": f"{hour_key.replace(' ', 'T')}:05",
            "level": level,
            "service": service,
            "hour_key": hour_key,
            "site_id": site_id,
            "error_code": error_code,
            "message": message,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _create_sig_file(
        self,
        site_id: str,
        hour_key: str,
        rng: random.Random,
        zero_byte: bool = False,
        bad_protocol: bool = False,
        omit_ie_tags: set[str] | None = None,
    ) -> Path:
        dt = datetime.strptime(hour_key, "%Y-%m-%d %H:%M")
        ts_str = dt.strftime("%Y%m%d%H%M%S")
        rand_hex = f"{rng.randrange(0x100000, 0xFFFFFF):06x}"
        fname = f"{site_id}_{ts_str}_{rand_hex}_.SIG"
        fpath = self.settings.sig_dir / fname
        if zero_byte:
            fpath.write_bytes(b"")
        else:
            magic = b"SIGV3\xff\xee\x00" if bad_protocol else b"SIGV2\x00\x01\x00"
            all_tags = [m.sig_ie_tag for m in self.lineage.metrics.values()]
            kept_tags = [t for t in all_tags if not omit_ie_tags or t not in omit_ie_tags]
            ie_str = ",".join(kept_tags)
            payload = f"SITE={site_id};TS={ts_str};RECORDS=10000;IE={ie_str};".encode("utf-8")
            fpath.write_bytes(magic + payload + bytes(rng.getrandbits(8) for _ in range(96)))
        return fpath

    def _populate_baseline(
        self,
        conn: sqlite3.Connection,
        rng: random.Random,
        current_date: str,
        current_hour: str,
    ) -> None:
        end_dt = datetime.strptime(current_hour, "%Y-%m-%d %H:%M")
        cur_date_dt = datetime.strptime(current_date, "%Y-%m-%d")

        # Generate last 36 hours for granular hour-level layers (L1-L6)
        hours = [
            (end_dt - timedelta(hours=h)).strftime("%Y-%m-%d %H:%M")
            for h in range(35, -1, -1)
        ]
        # Generate 7 days of day-level Web tables (D-6 .. D0)
        days = [(cur_date_dt - timedelta(days=d)).strftime("%Y-%m-%d") for d in range(6, -1, -1)]
        recent_sig_hours = set(hours[-8:])

        sites = list(self.lineage.sites.values())

        for hour_key in hours:
            total_hour_rows = 0
            for site in sites:
                jitter = rng.uniform(0.95, 1.05)
                rows = int(site.baseline_hourly_rows * jitter)
                total_hour_rows += rows

                # L1 NMS
                conn.execute(
                    """
                    INSERT INTO nms_metrics
                    (site_id, hour_key, generated_count, sent_count, queue_backlog, status, error_code)
                    VALUES (?, ?, ?, ?, ?, 'OK', '')
                    """,
                    (site.id, hour_key, rows, rows, rng.randint(10, 120)),
                )

                # L2 Raw .SIG files (materialize physical files for last 8 hours)
                if hour_key in recent_sig_hours:
                    self._create_sig_file(site.id, hour_key, rng)

                # L4 Hadoop partitions
                conn.execute(
                    """
                    INSERT INTO hadoop_partitions
                    (hour_key, site_id, parsed_rows, failed_rows, hdfs_written_rows, parse_status, hdfs_status, error_code)
                    VALUES (?, ?, ?, 0, ?, 'SUCCESS', 'SUCCESS', '')
                    """,
                    (hour_key, site.id, rows, rows),
                )

                # L5 CarbonData partitions
                for cid in self.lineage.carbon_tables:
                    cd_rows = int(rows * rng.uniform(0.85, 0.98))
                    conn.execute(
                        """
                        INSERT INTO carbon_partitions
                        (carbon_table, hour_key, site_id, row_count, segment_status, lock_status)
                        VALUES (?, ?, ?, ?, 'SUCCESS', 'UNLOCKED')
                        """,
                        (cid, hour_key, site.id, cd_rows),
                    )

                # L6 Hour Web tables
                for feat in self.lineage.features.values():
                    for wt in feat.web_tables:
                        if wt["granularity"] == "hour":
                            w_rows = int(rows * rng.uniform(0.60, 0.75))
                            conn.execute(
                                """
                                INSERT INTO web_table_partitions
                                (table_name, feature_id, granularity, partition_key, site_id, row_count, null_rate, updated_at)
                                VALUES (?, ?, 'hour', ?, ?, ?, ?, ?)
                                """,
                                (
                                    wt["name"],
                                    feat.id,
                                    hour_key,
                                    site.id,
                                    w_rows,
                                    round(rng.uniform(0.001, 0.008), 4),
                                    f"{hour_key[:13]}:12:00",
                                ),
                            )

            # L3 Collector run
            run_id = f"col_{hour_key.replace('-', '').replace(' ', '_').replace(':', '')}"
            conn.execute(
                """
                INSERT INTO collector_runs
                (run_id, hour_key, container_status, files_expected, files_collected, backlog_files, lag_seconds, restart_count, error_code)
                VALUES (?, ?, 'RUNNING', ?, ?, 0, ?, 0, '')
                """,
                (run_id, hour_key, len(sites), len(sites), rng.randint(5, 35)),
            )

            # Column/Metric-level healthy baseline (L1 IE config, L4 Hadoop fields, L5 Carbon cols, L6 Web metrics)
            for m in self.lineage.metrics.values():
                conn.execute(
                    """
                    INSERT INTO nms_ie_config
                    (ie_group, ie_tag, metric_id, hour_key, enabled, reported_ratio, status)
                    VALUES (?, ?, ?, ?, 1, 0.998, 'OK')
                    """,
                    (m.nms_ie_group, m.sig_ie_tag, m.id, hour_key),
                )
                conn.execute(
                    """
                    INSERT INTO hadoop_field_stats
                    (hour_key, hadoop_field, metric_id, total_rows, null_rate, status)
                    VALUES (?, ?, ?, ?, ?, 'OK')
                    """,
                    (hour_key, m.hadoop_field, m.id, total_hour_rows, round(rng.uniform(0.001, 0.004), 4)),
                )
                conn.execute(
                    """
                    INSERT INTO carbon_column_stats
                    (carbon_table, carbon_column, metric_id, hour_key, total_rows, null_rate, formula_name, formula_version, formula_status, error_detail)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'v3.3', 'OK', '')
                    """,
                    (
                        m.carbon_table,
                        m.carbon_column,
                        m.id,
                        hour_key,
                        int(total_hour_rows * 0.9),
                        round(rng.uniform(0.001, 0.005), 4),
                        m.spark_formula,
                    ),
                )
                for wc in m.web_columns:
                    conn.execute(
                        """
                        INSERT INTO web_metric_stats
                        (table_name, feature_id, metric_id, partition_key, total_rows, null_rate, avg_value)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            wc["table"],
                            wc["feature_id"],
                            m.id,
                            hour_key,
                            int(total_hour_rows * 0.68),
                            round(rng.uniform(0.001, 0.006), 4),
                            round(rng.uniform(12.0, 48.0), 2),
                        ),
                    )

            # L5 Spark PA Jobs
            for cid, cmeta in self.lineage.carbon_tables.items():
                job_id = f"{cmeta.spark_job}_{hour_key.replace('-', '').replace(' ', '_').replace(':', '')}"
                out_rows = int(total_hour_rows * 0.9)
                conn.execute(
                    """
                    INSERT INTO spark_pa_jobs
                    (job_id, carbon_table, hour_key, status, input_rows, output_rows, duration_sec, error_code, error_message)
                    VALUES (?, ?, ?, 'SUCCESS', ?, ?, ?, '', '')
                    """,
                    (job_id, cid, hour_key, total_hour_rows, out_rows, rng.randint(85, 190)),
                )

            # L6 Feature hour jobs
            for feat in self.lineage.features.values():
                for wt in feat.web_tables:
                    if wt["granularity"] == "hour":
                        fjob_id = f"{feat.container}_{wt['name']}_{hour_key.replace('-', '').replace(' ', '_').replace(':', '')}"
                        conn.execute(
                            """
                            INSERT INTO feature_jobs
                            (job_id, feature_id, container, table_name, partition_key, status, duration_sec, error_code, error_message)
                            VALUES (?, ?, ?, ?, ?, 'SUCCESS', ?, '', '')
                            """,
                            (
                                fjob_id,
                                feat.id,
                                feat.container,
                                wt["name"],
                                hour_key,
                                rng.randint(20, 65),
                            ),
                        )

            # Healthy container logs for recent hours
            if hour_key in recent_sig_hours:
                self._append_log("nms_gateway", "INFO", hour_key, f"Batch sent {len(sites)} SIG files successfully, backlog normal.")
                self._append_log("sig-collector-svc", "INFO", hour_key, f"Collected {len(sites)}/{len(sites)} SIG files within SLA.")
                self._append_log("sig-parser-hdfs-svc", "INFO", hour_key, f"Parsed {total_hour_rows} records and committed to HDFS partition {hour_key}.")
                self._append_log("spark_pa", "INFO", hour_key, "All Spark PA aggregation jobs succeeded and committed CarbonData segments.")
                for feat in self.lineage.features.values():
                    self._append_log(feat.container, "INFO", hour_key, f"Feature {feat.id} aggregation completed normally.")

        # Populate 7-day day-level Web tables + Feature day jobs
        for day_key in days:
            for site in sites:
                for feat in self.lineage.features.values():
                    for wt in feat.web_tables:
                        if wt["granularity"] == "day":
                            d_rows = int(site.baseline_hourly_rows * 24 * rng.uniform(0.62, 0.72))
                            conn.execute(
                                """
                                INSERT INTO web_table_partitions
                                (table_name, feature_id, granularity, partition_key, site_id, row_count, null_rate, updated_at)
                                VALUES (?, ?, 'day', ?, ?, ?, ?, ?)
                                """,
                                (
                                    wt["name"],
                                    feat.id,
                                    day_key,
                                    site.id,
                                    d_rows,
                                    round(rng.uniform(0.001, 0.006), 4),
                                    f"{day_key} 14:20:00",
                                ),
                            )
            for feat in self.lineage.features.values():
                for wt in feat.web_tables:
                    if wt["granularity"] == "day":
                        fjob_id = f"{feat.container}_{wt['name']}_{day_key.replace('-', '')}"
                        conn.execute(
                            """
                            INSERT INTO feature_jobs
                            (job_id, feature_id, container, table_name, partition_key, status, duration_sec, error_code, error_message)
                            VALUES (?, ?, ?, ?, ?, 'SUCCESS', ?, '', '')
                            """,
                            (
                                fjob_id,
                                feat.id,
                                feat.container,
                                wt["name"],
                                day_key,
                                rng.randint(55, 130),
                            ),
                        )

    def inject_scenario(self, scenario_id: str, reset_first: bool = True) -> dict[str, Any]:
        """Inject one of the 11 realistic fault scenarios (or reset to HEALTHY)."""
        if scenario_id not in FAULT_SCENARIOS:
            raise ValueError(f"Unknown scenario_id: {scenario_id}. Valid: {list(FAULT_SCENARIOS)}")

        if reset_first or not self.is_initialized():
            self.reset_healthy_environment()

        if scenario_id == "HEALTHY":
            return self.get_state()

        state = self.get_state()
        hour_key = state["current_hour"]
        day_key = state["current_date"]
        dt_ts = datetime.strptime(hour_key, "%Y-%m-%d %H:%M").strftime("%Y%m%d%H%M%S")

        conn = self._connect()
        try:
            if scenario_id == "SC01_NMS_BACKLOG":
                self._inject_l1_nms_backlog(conn, hour_key, day_key, dt_ts)
            elif scenario_id == "SC02_NMS_SITE_STOP":
                self._inject_l1_site_stop(conn, hour_key, day_key, dt_ts, site_id="SITE_BJ_003")
            elif scenario_id == "SC03_SIG_MISSING":
                self._inject_l2_sig_missing(conn, hour_key, day_key, dt_ts, site_id="SITE_SH_001")
            elif scenario_id == "SC04_SIG_ZERO_BYTE":
                self._inject_l2_zero_byte(conn, hour_key, day_key, dt_ts)
            elif scenario_id == "SC05_COLLECTOR_OOM":
                self._inject_l3_collector_oom(conn, hour_key, day_key)
            elif scenario_id == "SC06_PARSER_BIN_ERR":
                self._inject_l4_parser_binary_err(conn, hour_key, day_key, dt_ts)
            elif scenario_id == "SC07_HDFS_TIMEOUT":
                self._inject_l4_hdfs_timeout(conn, hour_key, day_key)
            elif scenario_id == "SC08_SPARK_OOM_SKEW":
                self._inject_l5_spark_oom(conn, hour_key, day_key, carbon_table="cd_pa_flow_agg")
            elif scenario_id == "SC09_CARBON_LOCK":
                self._inject_l5_carbon_lock(conn, hour_key, day_key, carbon_table="cd_pa_kpi_agg")
            elif scenario_id == "SC10_FEATURE_SQL_BUG":
                self._inject_l6_feature_sql_bug(conn, hour_key, day_key, feature_id="F1_TRAFFIC")
            elif scenario_id == "SC11_COMPOUND_FAULT":
                self._inject_l5_carbon_lock(conn, hour_key, day_key, carbon_table="cd_pa_kpi_agg")
                self._inject_l6_feature_container_crash(
                    conn, hour_key, day_key, feature_id="F4_COVERAGE"
                )
            elif scenario_id == "SC12_NMS_METRIC_IE_MISSING":
                self._inject_l1_metric_ie_missing(
                    conn, hour_key, dt_ts, metric_id="video_stall_rate"
                )
            elif scenario_id == "SC13_SPARK_FORMULA_BUG":
                self._inject_l5_spark_formula_bug(conn, hour_key, metric_id="avg_rtt_ms")
            elif scenario_id == "SC14_COLLECTOR_BACKLOG_LAG":
                self._inject_l3_collector_backlog(conn, hour_key, day_key)

            active_faults = state["active_faults"] + [scenario_id]
            self._set_state(conn, "active_scenario", scenario_id)
            self._set_state(conn, "active_faults", json.dumps(active_faults))
            conn.commit()
        finally:
            conn.close()

        return self.get_state()

    # ------------------------------------------------------------------
    # Cascading failure helpers
    # ------------------------------------------------------------------
    def _delete_sig_files(self, dt_ts: str, site_id: str | None = None) -> None:
        for p in self.settings.sig_dir.glob("*.SIG"):
            if dt_ts in p.name and (site_id is None or p.name.startswith(f"{site_id}_")):
                p.unlink()

    def _cascade_zero_from_l4(
        self,
        conn: sqlite3.Connection,
        hour_key: str,
        day_key: str,
        site_id: str | None = None,
        parse_status: str = "EMPTY_INPUT",
        hdfs_status: str = "SKIPPED",
        error_code: str = "",
    ) -> None:
        if site_id:
            conn.execute(
                """
                UPDATE hadoop_partitions
                SET parsed_rows=0, failed_rows=0, hdfs_written_rows=0,
                    parse_status=?, hdfs_status=?, error_code=?
                WHERE hour_key=? AND site_id=?
                """,
                (parse_status, hdfs_status, error_code, hour_key, site_id),
            )
            conn.execute(
                "UPDATE carbon_partitions SET row_count=0 WHERE hour_key=? AND site_id=?",
                (hour_key, site_id),
            )
            conn.execute(
                "UPDATE web_table_partitions SET row_count=0 WHERE partition_key=? AND site_id=?",
                (hour_key, site_id),
            )
            conn.execute(
                "UPDATE web_table_partitions SET row_count=0 WHERE partition_key=? AND site_id=?",
                (day_key, site_id),
            )
        else:
            conn.execute(
                """
                UPDATE hadoop_partitions
                SET parsed_rows=0, hdfs_written_rows=0,
                    parse_status=?, hdfs_status=?, error_code=?
                WHERE hour_key=?
                """,
                (parse_status, hdfs_status, error_code, hour_key),
            )
            self._cascade_zero_from_l5_all(conn, hour_key, day_key, status="UPSTREAM_EMPTY")

    def _cascade_zero_from_l5_all(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, status: str = "UPSTREAM_EMPTY"
    ) -> None:
        conn.execute(
            """
            UPDATE spark_pa_jobs
            SET status=?, input_rows=0, output_rows=0, error_code='UPSTREAM_NO_DATA',
                error_message='No input partitions found in Hadoop for this hour'
            WHERE hour_key=?
            """,
            (status, hour_key),
        )
        conn.execute(
            "UPDATE carbon_partitions SET row_count=0, segment_status='EMPTY' WHERE hour_key=?",
            (hour_key,),
        )
        conn.execute(
            "UPDATE web_table_partitions SET row_count=0 WHERE partition_key=?", (hour_key,)
        )
        # Also impact day tables noticeably (drop by 75% to simulate daily patrol detection)
        conn.execute(
            "UPDATE web_table_partitions SET row_count=CAST(row_count * 0.2 AS INTEGER) WHERE partition_key=?",
            (day_key,),
        )

    def _cascade_zero_carbon_to_features(
        self, conn: sqlite3.Connection, carbon_table: str, hour_key: str, day_key: str
    ) -> None:
        conn.execute(
            "UPDATE carbon_partitions SET row_count=0, segment_status='FAILED' WHERE carbon_table=? AND hour_key=?",
            (carbon_table, hour_key),
        )
        affected_fids = self.lineage.get_features_for_carbon(carbon_table)
        for fid in affected_fids:
            conn.execute(
                "UPDATE web_table_partitions SET row_count=0 WHERE feature_id=? AND partition_key=?",
                (fid, hour_key),
            )
            conn.execute(
                """
                UPDATE web_table_partitions
                SET row_count=CAST(row_count * 0.25 AS INTEGER)
                WHERE feature_id=? AND partition_key=?
                """,
                (fid, day_key),
            )

    # ------------------------------------------------------------------
    # Concrete 11 Fault Injectors
    # ------------------------------------------------------------------
    def _inject_l1_nms_backlog(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, dt_ts: str
    ) -> None:
        conn.execute(
            """
            UPDATE nms_metrics
            SET sent_count=0, queue_backlog=18420, status='BACKLOG', error_code='SEND_QUEUE_BACKLOG'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        self._delete_sig_files(dt_ts)
        conn.execute(
            """
            UPDATE collector_runs
            SET files_collected=0, lag_seconds=900, error_code='NO_NEW_FILES'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        self._cascade_zero_from_l4(conn, hour_key, day_key)
        self._append_log(
            "nms_gateway",
            "ERROR",
            hour_key,
            "SEND_QUEUE_BACKLOG: SFTP_THROTTLED outbound transfer stalled, pending queue_backlog=18420 (>10000 threshold). Data generation OK.",
            error_code="SEND_QUEUE_BACKLOG",
        )

    def _inject_l1_site_stop(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, dt_ts: str, site_id: str
    ) -> None:
        conn.execute(
            """
            UPDATE nms_metrics
            SET generated_count=0, sent_count=0, queue_backlog=0, status='GEN_STOPPED', error_code='GEN_STOPPED'
            WHERE hour_key=? AND site_id=?
            """,
            (hour_key, site_id),
        )
        self._delete_sig_files(dt_ts, site_id=site_id)
        conn.execute(
            "UPDATE collector_runs SET files_collected=files_expected-1 WHERE hour_key=?",
            (hour_key,),
        )
        self._cascade_zero_from_l4(conn, hour_key, day_key, site_id=site_id)
        self._append_log(
            "nms_gateway",
            "ERROR",
            hour_key,
            f"GEN_STOPPED: HEARTBEAT_LOST for site {site_id}; southbound SNMP polling returned 0 records.",
            error_code="GEN_STOPPED",
            site_id=site_id,
        )

    def _inject_l2_sig_missing(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, dt_ts: str, site_id: str
    ) -> None:
        # L1 NMS generated & sent successfully, but file missing on L2 collector server!
        self._delete_sig_files(dt_ts, site_id=site_id)
        conn.execute(
            "UPDATE collector_runs SET files_collected=files_expected-1 WHERE hour_key=?",
            (hour_key,),
        )
        self._cascade_zero_from_l4(conn, hour_key, day_key, site_id=site_id)
        self._append_log(
            "sig-collector-svc",
            "WARN",
            hour_key,
            f"FILE_MISSING: Expected SIG_NOT_FOUND for site {site_id} at {hour_key} in landing dir.",
            error_code="FILE_MISSING",
            site_id=site_id,
        )

    def _inject_l2_zero_byte(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, dt_ts: str
    ) -> None:
        self._set_state(conn, "disk_usage_pct", "99.4")
        for p in self.settings.sig_dir.glob("*.SIG"):
            if dt_ts in p.name:
                p.write_bytes(b"")
        self._cascade_zero_from_l4(
            conn,
            hour_key,
            day_key,
            parse_status="FAILED",
            hdfs_status="SKIPPED",
            error_code="EMPTY_FILE_INPUT",
        )
        self._append_log(
            "sig-collector-svc",
            "ERROR",
            hour_key,
            "ZERO_BYTE / ENOSPC: Landing server disk_usage=99.4% (DISK_FULL); all SIG files truncated to 0 bytes.",
            error_code="DISK_FULL",
        )

    def _inject_l3_collector_oom(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str
    ) -> None:
        # L1 & L2 files are intact, but L3 collector container crashed!
        conn.execute(
            """
            UPDATE collector_runs
            SET container_status='CrashLoopBackOff', files_collected=0, lag_seconds=3600,
                restart_count=7, error_code='OOMKilled'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        self._cascade_zero_from_l4(conn, hour_key, day_key)
        self._append_log(
            "sig-collector-svc",
            "ERROR",
            hour_key,
            "OOMKilled (exit code 137): Container sig-collector-svc in CrashLoopBackOff; COLLECTOR_STALLED with 8 uncollected .SIG files.",
            error_code="OOMKilled",
        )

    def _inject_l4_parser_binary_err(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, dt_ts: str
    ) -> None:
        # Rewrite .SIG files with incompatible protocol magic header while L1-L3 succeeded
        rng = random.Random(self.seed + 6)
        self._delete_sig_files(dt_ts)
        for site_id in self.lineage.sites:
            self._create_sig_file(site_id, hour_key, rng, bad_protocol=True)

        conn.execute(
            """
            UPDATE hadoop_partitions
            SET parsed_rows=0, failed_rows=11200, hdfs_written_rows=0,
                parse_status='FAILED', hdfs_status='SKIPPED', error_code='BINARY_PROTOCOL_MISMATCH'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        self._cascade_zero_from_l5_all(conn, hour_key, day_key)
        self._append_log(
            "sig-parser-hdfs-svc",
            "ERROR",
            hour_key,
            "BINARY_PROTOCOL_MISMATCH: MAGIC_HEADER_ERROR expected SIGV2 got SIGV3; UNPACK_ERROR parse_error_rate=100%, 0 rows ingested into Hadoop.",
            error_code="BINARY_PROTOCOL_MISMATCH",
        )

    def _inject_l4_hdfs_timeout(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str
    ) -> None:
        conn.execute(
            """
            UPDATE hadoop_partitions
            SET hdfs_written_rows=0, parse_status='SUCCESS', hdfs_status='FAILED',
                error_code='HDFS_WRITE_TIMEOUT'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        self._cascade_zero_from_l5_all(conn, hour_key, day_key)
        self._append_log(
            "sig-parser-hdfs-svc",
            "ERROR",
            hour_key,
            "HDFS_WRITE_TIMEOUT: Binary parse succeeded (89500 rows), but NameNode RPC ConnectTimeout / SafeModeException aborted HDFS commit.",
            error_code="HDFS_WRITE_TIMEOUT",
        )

    def _inject_l5_spark_oom(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, carbon_table: str
    ) -> None:
        conn.execute(
            """
            UPDATE spark_pa_jobs
            SET status='FAILED', output_rows=0, duration_sec=1420,
                error_code='SPARK_OOM_DATA_SKEW',
                error_message='ExecutorLostFailure: java.lang.OutOfMemoryError: GC overhead limit exceeded during Shuffle on hotspot key SITE_SH_001 (DATA_SKEW)'
            WHERE carbon_table=? AND hour_key=?
            """,
            (carbon_table, hour_key),
        )
        self._cascade_zero_carbon_to_features(conn, carbon_table, hour_key, day_key)
        self._append_log(
            "spark_pa",
            "ERROR",
            hour_key,
            f"SPARK_OOM_DATA_SKEW on {carbon_table}: ExecutorLostFailure OutOfMemoryError GC overhead limit exceeded due to DATA_SKEW on SITE_SH_001.",
            error_code="SPARK_OOM_DATA_SKEW",
        )

    def _inject_l5_carbon_lock(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, carbon_table: str
    ) -> None:
        conn.execute(
            """
            UPDATE spark_pa_jobs
            SET status='FAILED', output_rows=0, duration_sec=610,
                error_code='CARBON_LOCK_TIMEOUT',
                error_message='CarbonData LockTimeoutException: Table is locked for updation by concurrent compaction job'
            WHERE carbon_table=? AND hour_key=?
            """,
            (carbon_table, hour_key),
        )
        conn.execute(
            """
            UPDATE carbon_partitions
            SET row_count=0, segment_status='FAILED', lock_status='LOCK_TIMEOUT'
            WHERE carbon_table=? AND hour_key=?
            """,
            (carbon_table, hour_key),
        )
        self._cascade_zero_carbon_to_features(conn, carbon_table, hour_key, day_key)
        self._append_log(
            "spark_pa",
            "ERROR",
            hour_key,
            f"CARBON_LOCK_TIMEOUT on {carbon_table}: LockTimeoutException Table is locked for updation during hourly commit.",
            error_code="CARBON_LOCK_TIMEOUT",
        )

    def _inject_l6_feature_sql_bug(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, feature_id: str
    ) -> None:
        feat = self.lineage.features[feature_id]
        conn.execute(
            """
            UPDATE feature_jobs
            SET status='FAILED', error_code='SQL_EXECUTION_ERROR',
                error_message="AnalysisException: Column 'avg_throughput_v2' not found in cd_pa_flow_agg (SCHEMA_MISMATCH after release v2.14.0)"
            WHERE feature_id=? AND partition_key IN (?, ?)
            """,
            (feature_id, hour_key, day_key),
        )
        conn.execute(
            "UPDATE web_table_partitions SET row_count=0 WHERE feature_id=? AND partition_key=?",
            (feature_id, hour_key),
        )
        conn.execute(
            """
            UPDATE web_table_partitions
            SET row_count=CAST(row_count * 0.2 AS INTEGER)
            WHERE feature_id=? AND partition_key=?
            """,
            (feature_id, day_key),
        )
        self._append_log(
            feat.container,
            "ERROR",
            hour_key,
            "SQL_EXECUTION_ERROR: AnalysisException Column 'avg_throughput_v2' not found (SCHEMA_MISMATCH) in feature aggregation SQL.",
            error_code="SQL_EXECUTION_ERROR",
        )

    def _inject_l6_feature_container_crash(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str, feature_id: str
    ) -> None:
        feat = self.lineage.features[feature_id]
        conn.execute(
            """
            UPDATE feature_jobs
            SET status='FAILED', error_code='CONTAINER_DOWN',
                error_message='HEALTHCHECK_FAILED: Feature container unresponsive, SCHEDULER_MISSED daily aggregation trigger'
            WHERE feature_id=? AND partition_key IN (?, ?)
            """,
            (feature_id, hour_key, day_key),
        )
        conn.execute(
            "UPDATE web_table_partitions SET row_count=0 WHERE feature_id=? AND partition_key IN (?, ?)",
            (feature_id, hour_key, day_key),
        )
        self._append_log(
            feat.container,
            "ERROR",
            hour_key,
            f"CONTAINER_DOWN: HEALTHCHECK_FAILED and SCHEDULER_MISSED for {feat.container}; daily table not produced.",
            error_code="CONTAINER_DOWN",
        )

    def _inject_l1_metric_ie_missing(
        self, conn: sqlite3.Connection, hour_key: str, dt_ts: str, metric_id: str
    ) -> None:
        """
        Silent Data Corruption (Case 1):
        All containers & Spark jobs succeed and table row_count is completely normal,
        but NMS disabled IE reporting for `metric_id`, so physical .SIG files omit its TLV tag,
        causing L4 Hadoop field, L5 Carbon column, and L6 Web metric column to be 100% NULL.
        """
        m = self.lineage.metrics[metric_id]
        # 1. Disable L1 NMS IE reporting template
        conn.execute(
            """
            UPDATE nms_ie_config
            SET enabled=0, reported_ratio=0.0, status='IE_DISABLED'
            WHERE ie_tag=? AND hour_key=?
            """,
            (m.sig_ie_tag, hour_key),
        )
        # 2. Rewrite physical .SIG files without that IE tag (files stay intact & non-empty!)
        rng = random.Random(self.seed + 12)
        self._delete_sig_files(dt_ts)
        for site_id in self.lineage.sites:
            self._create_sig_file(site_id, hour_key, rng, omit_ie_tags={m.sig_ie_tag})

        # 3. Cascade 100% NULL down column-level telemetry (table row counts stay normal!)
        conn.execute(
            """
            UPDATE hadoop_field_stats
            SET null_rate=1.0, status='ALL_NULL'
            WHERE hadoop_field=? AND hour_key=?
            """,
            (m.hadoop_field, hour_key),
        )
        conn.execute(
            """
            UPDATE carbon_column_stats
            SET null_rate=1.0, formula_status='UPSTREAM_FIELD_NULL',
                error_detail='Input Hadoop field contains 100% NULL values'
            WHERE carbon_table=? AND carbon_column=? AND hour_key=?
            """,
            (m.carbon_table, m.carbon_column, hour_key),
        )
        conn.execute(
            """
            UPDATE web_metric_stats
            SET null_rate=1.0, avg_value=0.0
            WHERE metric_id=? AND partition_key=?
            """,
            (metric_id, hour_key),
        )
        self._append_log(
            "nms_gateway",
            "WARN",
            hour_key,
            f"NMS_METRIC_IE_MISSING: Template change disabled {m.nms_ie_group} (IE tag {m.sig_ie_tag}); .SIG emitted without {m.hadoop_field}.",
            error_code="NMS_METRIC_IE_MISSING",
        )

    def _inject_l5_spark_formula_bug(
        self, conn: sqlite3.Connection, hour_key: str, metric_id: str
    ) -> None:
        """
        Silent Data Corruption (Case 2):
        L1-L4 (including Hadoop raw field) are 100% healthy and Spark PA job exits SUCCESS,
        but the Spark PA metric formula introduced a bug writing 100% NULL to CarbonData column,
        affecting ONLY the subset of features that consume this column!
        """
        m = self.lineage.metrics[metric_id]
        conn.execute(
            """
            UPDATE carbon_column_stats
            SET null_rate=1.0, formula_version='v3.4-bad', formula_status='FORMULA_NULL_OUTPUT',
                error_detail='SPARK_METRIC_FORMULA_BUG: calc_avg_rtt_ms v3.4 division-by-zero / unguarded cast produced 100% NULL while input ie_rtt_ms is 99.8% non-null'
            WHERE carbon_table=? AND carbon_column=? AND hour_key=?
            """,
            (m.carbon_table, m.carbon_column, hour_key),
        )
        conn.execute(
            """
            UPDATE web_metric_stats
            SET null_rate=1.0, avg_value=0.0
            WHERE metric_id=? AND partition_key=?
            """,
            (metric_id, hour_key),
        )
        self._append_log(
            "spark_pa",
            "WARN",
            hour_key,
            f"SPARK_METRIC_FORMULA_BUG on {m.carbon_table}.{m.carbon_column}: {m.spark_formula} v3.4 yielded 100% NULL (FORMULA_NULL_OUTPUT) despite valid Hadoop input.",
            error_code="SPARK_METRIC_FORMULA_BUG",
        )

    def _inject_l3_collector_backlog(
        self, conn: sqlite3.Connection, hour_key: str, day_key: str
    ) -> None:
        """
        Collector Backlog / Severe Lag (Case 3):
        L1 & L2 .SIG files are completely intact, L3 collector container is RUNNING (not OOM),
        but thread-pool congestion causes severe file backlog & lag, dropping downstream rows by ~88%.
        """
        conn.execute(
            """
            UPDATE collector_runs
            SET container_status='RUNNING', files_collected=1, backlog_files=24,
                lag_seconds=4200, restart_count=0, error_code='COLLECTOR_BACKLOG_LAG'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        conn.execute(
            """
            UPDATE hadoop_partitions
            SET parsed_rows=CAST(parsed_rows * 0.12 AS INTEGER),
                hdfs_written_rows=CAST(hdfs_written_rows * 0.12 AS INTEGER),
                parse_status='PARTIAL_DELAY', hdfs_status='PARTIAL_DELAY',
                error_code='UPSTREAM_LAG'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        conn.execute(
            """
            UPDATE spark_pa_jobs
            SET input_rows=CAST(input_rows * 0.12 AS INTEGER),
                output_rows=CAST(output_rows * 0.12 AS INTEGER),
                error_code='UPSTREAM_LAG',
                error_message='Severe input row drop (~88%) due to upstream ingestion lag'
            WHERE hour_key=?
            """,
            (hour_key,),
        )
        conn.execute(
            "UPDATE carbon_partitions SET row_count=CAST(row_count * 0.12 AS INTEGER) WHERE hour_key=?",
            (hour_key,),
        )
        conn.execute(
            "UPDATE web_table_partitions SET row_count=CAST(row_count * 0.12 AS INTEGER) WHERE partition_key=?",
            (hour_key,),
        )
        conn.execute(
            "UPDATE web_table_partitions SET row_count=CAST(row_count * 0.45 AS INTEGER) WHERE partition_key=?",
            (day_key,),
        )
        self._append_log(
            "sig-collector-svc",
            "ERROR",
            hour_key,
            "COLLECTOR_BACKLOG_LAG: BACKLOG_HIGH collector worker pool congested, backlog_files=24, lag_seconds=4200 (only 1/8 files collected).",
            error_code="COLLECTOR_BACKLOG_LAG",
        )
