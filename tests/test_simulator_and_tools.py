"""Unit tests for the 6-layer mock simulator, .SIG files, and read-only diagnostic tools."""

from __future__ import annotations

import pytest

from datascope.core.config import Settings
from datascope.simulator.engine import BigDataSimulator
from datascope.tools.diagnostic_tools import (
    SIG_FILENAME_PATTERN,
    DiagnosticToolkit,
    ToolBudgetExceededError,
)


def _make_isolated_settings(tmp_path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "runtime",
        trace_dir=tmp_path / "runtime" / "traces",
        llm_mode="mock",
    )
    s.ensure_dirs()
    return s


def test_sig_files_naming_and_zero_byte_detection(tmp_path) -> None:
    settings = _make_isolated_settings(tmp_path)
    sim = BigDataSimulator(settings)
    sim.reset_healthy_environment()

    sig_files = list(settings.sig_dir.glob("*.SIG"))
    assert len(sig_files) >= 8
    for p in sig_files:
        assert SIG_FILENAME_PATTERN.match(p.name), f"Invalid .SIG format: {p.name}"
        assert p.stat().st_size > 0

    toolkit = DiagnosticToolkit(settings)
    ok_res = toolkit.scan_raw_sig_files("2026-12-28 14:00")
    assert ok_res.evidence.status == "normal"

    # Inject disk full / zero-byte scenario
    sim.inject_scenario("SC04_SIG_ZERO_BYTE")
    err_res = toolkit.scan_raw_sig_files("2026-12-28 14:00")
    assert err_res.evidence.status == "anomaly"
    assert err_res.evidence.fault_hint == "SIG_ZERO_BYTE_DISK_FULL"
    assert err_res.evidence.metrics["zero_byte_count"] == 8


def test_tool_budget_guardrail(tmp_path) -> None:
    settings = _make_isolated_settings(tmp_path)
    settings.max_tool_calls = 2
    sim = BigDataSimulator(settings)
    sim.reset_healthy_environment()

    toolkit = DiagnosticToolkit(settings)
    toolkit.check_nms_status("2026-12-28 14:00")
    toolkit.scan_raw_sig_files("2026-12-28 14:00")
    with pytest.raises(ToolBudgetExceededError):
        toolkit.check_collector_service("2026-12-28 14:00")
