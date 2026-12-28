"""FastAPI application exposing RCA (sync + SSE streaming), Daily Patrol, Chaos Injection, and Trace APIs."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from datascope.agents.graph import DataTroubleshootingOrchestrator
from datascope.core.config import get_settings
from datascope.core.models import TraceEvent
from datascope.lineage.engine import LineageEngine
from datascope.patrol.engine import DailyPatrolEngine
from datascope.simulator.engine import BigDataSimulator
from datascope.simulator.scenarios import FAULT_SCENARIOS

STATIC_DIR = Path(__file__).resolve().parent / "static"


class DiagnoseRequest(BaseModel):
    query: str


class InjectRequest(BaseModel):
    scenario_id: str


def create_app(start_scheduler: bool = True) -> FastAPI:
    settings = get_settings()
    lineage = LineageEngine(settings.lineage_path)
    simulator = BigDataSimulator(settings, lineage)
    orchestrator = DataTroubleshootingOrchestrator(settings, lineage)
    patrol_engine = DailyPatrolEngine(settings, lineage, orchestrator)
    scheduler_info: dict[str, Any] = {"running": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        simulator.ensure_initialized()
        if start_scheduler:
            scheduler_info.update(patrol_engine.start_scheduler())
        try:
            yield
        finally:
            if start_scheduler:
                patrol_engine.stop_scheduler()

    app = FastAPI(
        title="DataScope-MAS API",
        description="Multi-Agent Big Data Full-Lineage Root-Cause Troubleshooting & Daily Patrol System",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        html_path = STATIC_DIR / "index.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        return {
            "simulator": simulator.get_state(),
            "llm_mode": "openai" if orchestrator.llm.is_live_mode else "mock",
            "llm_model": settings.llm_model if orchestrator.llm.is_live_mode else "deterministic-mock",
            "scheduler": scheduler_info,
        }

    @app.get("/api/lineage")
    async def get_lineage() -> dict[str, Any]:
        return lineage.export_graph_payload()

    @app.get("/api/scenarios")
    async def list_scenarios() -> list[dict[str, Any]]:
        return [
            {
                "id": s.id,
                "name": s.name,
                "layer": s.layer,
                "component": s.component,
                "fault_type": s.fault_type,
                "description": s.description,
                "sample_query": s.sample_query,
                "expected_affected_features": list(s.expected_affected_features),
                "is_compound": s.is_compound,
            }
            for s in FAULT_SCENARIOS.values()
        ]

    @app.post("/api/simulator/inject")
    async def inject_fault(req: InjectRequest) -> dict[str, Any]:
        if req.scenario_id not in FAULT_SCENARIOS:
            raise HTTPException(status_code=400, detail=f"Unknown scenario_id: {req.scenario_id}")
        state = simulator.inject_scenario(req.scenario_id, reset_first=True)
        spec = FAULT_SCENARIOS[req.scenario_id]
        return {
            "state": state,
            "scenario": {
                "id": spec.id,
                "name": spec.name,
                "description": spec.description,
                "sample_query": spec.sample_query,
            },
        }

    @app.post("/api/diagnose")
    async def diagnose(req: DiagnoseRequest) -> dict[str, Any]:
        report = await asyncio.to_thread(orchestrator.diagnose, req.query)
        return report.model_dump(mode="json")

    @app.post("/api/diagnose/stream")
    async def diagnose_stream(req: DiagnoseRequest) -> StreamingResponse:
        """SSE streaming endpoint emitting live multi-agent TraceEvents followed by the final report."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def on_event(ev: TraceEvent) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("trace", ev.model_dump(mode="json")))

        def worker() -> None:
            try:
                report = orchestrator.diagnose(req.query, on_event=on_event)
                loop.call_soon_threadsafe(queue.put_nowait, ("report", report.model_dump(mode="json")))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": str(exc)}))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", {}))

        loop.run_in_executor(None, worker)

        async def event_gen() -> AsyncGenerator[str, None]:
            while True:
                ev_type, payload = await queue.get()
                if ev_type == "done":
                    yield "event: done\ndata: {}\n\n"
                    break
                data_str = json.dumps(payload, ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {data_str}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/patrol/run")
    async def run_patrol() -> dict[str, Any]:
        report = await asyncio.to_thread(patrol_engine.run_patrol)
        return report.model_dump(mode="json")

    @app.get("/api/traces")
    async def list_traces() -> list[dict[str, Any]]:
        if not settings.trace_dir.exists():
            return []
        files = sorted(settings.trace_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items = []
        for f in files[:20]:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                items.append(
                    {
                        "trace_id": data.get("trace_id"),
                        "query": data.get("query"),
                        "started_at": data.get("started_at"),
                        "total_latency_ms": data.get("total_latency_ms"),
                        "events_count": len(data.get("events", [])),
                    }
                )
            except Exception:
                continue
        return items

    @app.get("/api/traces/{trace_id}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        path = settings.trace_dir / f"{trace_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Trace not found")
        return json.loads(path.read_text(encoding="utf-8"))

    return app


app = create_app()
