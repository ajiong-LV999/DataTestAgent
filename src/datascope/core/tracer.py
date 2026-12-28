"""LLMOps execution trace recorder with JSON persistence and callback streaming."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from datascope.core.config import get_settings
from datascope.core.models import DiagnosisTrace, TraceEvent


EventCallback = Callable[[TraceEvent], None]


class TraceRecorder:
    """Captures graph node transitions, tool calls, decisions, and token metrics."""

    def __init__(
        self,
        query: str,
        trace_id: str | None = None,
        on_event: EventCallback | None = None,
        trace_dir: Path | None = None,
    ) -> None:
        self.trace_id = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        self.trace = DiagnosisTrace(trace_id=self.trace_id, query=query)
        self._start_perf = time.perf_counter()
        self._step = 0
        self._on_event = on_event
        self._trace_dir = trace_dir

    def record(
        self,
        node: str,
        event_type: str,
        message: str,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        self._step += 1
        event = TraceEvent(
            step=self._step,
            node=node,
            event_type=event_type,  # type: ignore[arg-type]
            message=message,
            latency_ms=round(latency_ms, 2),
            metadata=metadata or {},
        )
        self.trace.events.append(event)
        if self._on_event is not None:
            self._on_event(event)
        return event

    def add_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.trace.prompt_tokens += prompt_tokens
        self.trace.completion_tokens += completion_tokens

    def finish(self, persist: bool = True) -> DiagnosisTrace:
        self.trace.ended_at = datetime.now().isoformat(timespec="seconds")
        self.trace.total_latency_ms = round((time.perf_counter() - self._start_perf) * 1000, 2)
        if persist:
            self.save()
        return self.trace

    def save(self, trace_dir: Path | None = None) -> Path:
        target_dir = trace_dir or self._trace_dir or get_settings().trace_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{self.trace_id}.json"
        path.write_text(
            json.dumps(self.trace.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
