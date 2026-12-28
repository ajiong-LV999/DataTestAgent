"""Hybrid BM25 + Dense-Hashed Vector RAG retrieval over SOP runbooks and historical incident cases."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from datascope.core.config import get_settings
from datascope.core.models import SOPMatch


def _tokenize_mixed(text: str) -> list[str]:
    """Mixed Chinese/English tokenizer producing word tokens + CJK bigrams for high recall."""
    text = text.lower()
    latin_tokens = re.findall(r"[a-z0-9_.\-]+", text)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text)
    cjk_tokens: list[str] = []
    for run in cjk_runs:
        cjk_tokens.extend(list(run))
        for i in range(len(run) - 1):
            cjk_tokens.append(run[i : i + 2])
    return latin_tokens + cjk_tokens


def _embed_hashed(tokens: list[str], dim: int = 256) -> list[float]:
    """Deterministic lightweight feature-hashing vector (zero external download, offline-ready)."""
    vec = [0.0] * dim
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SOPKnowledgeBase:
    """
    Hybrid retrieval engine combining:
      1. BM25Okapi lexical scoring over CJK+English mixed tokens
      2. Cosine similarity over dense hashed embeddings
      3. Reciprocal Rank Fusion (RRF) + Layer/Fault-Type metadata boost
    """

    def __init__(self, knowledge_path: Path | None = None) -> None:
        self.knowledge_path = knowledge_path or get_settings().sop_knowledge_path
        self.cases: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._vectors: list[list[float]] = []
        self._load()

    def _load(self) -> None:
        with self.knowledge_path.open("r", encoding="utf-8") as f:
            self.cases = json.load(f)
        self._rebuild_index()

    def _doc_text(self, case: dict[str, Any]) -> str:
        parts = [
            case.get("case_id", ""),
            case.get("layer", ""),
            case.get("fault_type", ""),
            case.get("title", ""),
            " ".join(case.get("symptoms", [])),
            " ".join(case.get("error_keywords", [])),
            case.get("root_cause_pattern", ""),
        ]
        return " ".join(parts)

    def _rebuild_index(self) -> None:
        tokenized_corpus = [_tokenize_mixed(self._doc_text(c)) for c in self.cases]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._vectors = [_embed_hashed(toks) for toks in tokenized_corpus]

    def add_case(self, case: dict[str, Any]) -> None:
        """Append a newly learned incident case into runtime memory and refresh index."""
        self.cases.append(case)
        self._rebuild_index()

    def search(
        self,
        query: str,
        layer_hint: str | None = None,
        fault_type_hint: str | None = None,
        top_k: int = 3,
    ) -> list[SOPMatch]:
        if not self.cases or self._bm25 is None:
            return []

        q_tokens = _tokenize_mixed(query)
        q_vec = _embed_hashed(q_tokens)

        bm25_scores = list(self._bm25.get_scores(q_tokens))
        vec_scores = [_cosine(q_vec, v) for v in self._vectors]

        # Ranks for Reciprocal Rank Fusion (RRF, k=10)
        bm25_order = sorted(range(len(self.cases)), key=lambda i: bm25_scores[i], reverse=True)
        vec_order = sorted(range(len(self.cases)), key=lambda i: vec_scores[i], reverse=True)
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

        max_bm25 = max(bm25_scores) if bm25_scores else 1.0
        max_bm25 = max_bm25 if max_bm25 > 0 else 1.0

        scored: list[tuple[float, dict[str, Any]]] = []
        for i, case in enumerate(self.cases):
            rrf = (1.0 / (10 + bm25_rank[i])) + (1.0 / (10 + vec_rank[i]))
            norm_bm25 = bm25_scores[i] / max_bm25
            norm_vec = max(0.0, vec_scores[i])
            raw_score = 0.45 * norm_bm25 + 0.25 * norm_vec + 1.5 * rrf
            if layer_hint and case.get("layer") == layer_hint:
                raw_score += 0.35
            if fault_type_hint and case.get("fault_type") == fault_type_hint:
                raw_score += 0.65
            scored.append((raw_score, case))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_raw = scored[0][0] if scored and scored[0][0] > 0 else 1.0
        results: list[SOPMatch] = []
        for raw_score, c in scored[:top_k]:
            display_score = round(min(raw_score / max(top_raw, 1.0), 1.0), 4)
            results.append(
                SOPMatch(
                    case_id=c["case_id"],
                    layer=c["layer"],
                    fault_type=c["fault_type"],
                    title=c["title"],
                    score=display_score,
                    root_cause_pattern=c["root_cause_pattern"],
                    remediation_steps=list(c.get("remediation_steps", [])),
                    owner_team=c.get("owner_team", "DataPlatform-值班团队"),
                )
            )
        return results
