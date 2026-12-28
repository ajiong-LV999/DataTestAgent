"""API integration tests for FastAPI REST + SSE streaming endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from datascope.api.app import create_app


def test_fastapi_endpoints_and_sse_streaming() -> None:
    app = create_app(start_scheduler=False)
    with TestClient(app) as client:
        # Web dashboard HTML
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "DataScope-MAS" in r_html.text

        # Status & Lineage & Scenarios
        assert client.get("/api/status").status_code == 200
        assert len(client.get("/api/scenarios").json()) == 15
        lineage = client.get("/api/lineage").json()
        assert len(lineage["nodes"]) > 10

        # Inject SC08 & call SSE streaming diagnose
        inj = client.post("/api/simulator/inject", json={"scenario_id": "SC08_SPARK_OOM_SKEW"})
        assert inj.status_code == 200

        with client.stream(
            "POST",
            "/api/diagnose/stream",
            json={"query": "流量分析今天14点的数据断了，请帮我排查"},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
            assert "event: trace" in body
            assert "event: report" in body
            assert "SPARK_PA_OOM_DATA_SKEW" in body

        # Trigger Daily Patrol via API
        patrol_resp = client.post("/api/patrol/run")
        assert patrol_resp.status_code == 200
        pdata = patrol_resp.json()
        assert pdata["raw_alerts_count"] == 5
        assert pdata["converged_incidents_count"] == 1

        # Reset back to healthy
        client.post("/api/simulator/inject", json={"scenario_id": "HEALTHY"})
