"""Typed pipeline contracts and data transfer objects (DTOs) for ResearchGraph AI.

Replaces ad-hoc in-place dict mutations with explicit, strongly-typed models
while preserving dictionary conversion helpers for UI and test compatibility.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceScores:
    """Explicit scoring breakdown attached to a retrieved evidence candidate."""

    computed_score: float = 0.0
    content_score: float = 0.0
    matched_terms_count: int = 0
    has_bigram: bool = False
    lexical_score: float = 0.0
    graph_score: float = 0.0
    semantic_score: float = 0.0
    final_rank_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Export legacy underscore-prefixed score fields for downstream compatibility."""
        return {
            "_computed_score": self.computed_score,
            "_content_score": self.content_score,
            "_matched_terms_count": self.matched_terms_count,
            "_has_bigram": self.has_bigram,
            "_lexical_score": self.lexical_score,
            "_graph_score": self.graph_score,
            "_semantic_score": self.semantic_score,
            "_final_rank_score": self.final_rank_score,
        }


@dataclass
class ScoredEvidence:
    """Typed wrapper pairing a raw evidence record with its scoring breakdown."""

    raw: Dict[str, Any]
    scores: EvidenceScores = field(default_factory=EvidenceScores)

    @property
    def passage(self) -> str:
        return self.raw.get("passage", "")

    @property
    def section(self) -> str:
        return self.raw.get("section", "")

    @property
    def paper_id(self) -> str:
        return self.raw.get("paper_id", "")

    @property
    def embedding(self) -> Optional[List[float]]:
        return self.raw.get("embedding")

    @embedding.setter
    def embedding(self, value: List[float]) -> None:
        self.raw["embedding"] = value

    def to_dict(self) -> Dict[str, Any]:
        """Return a merged dictionary containing raw fields and score metadata."""
        merged = dict(self.raw)
        merged.update(self.scores.to_dict())
        return merged


@dataclass(frozen=True)
class CitationRecord:
    """Verified page-anchored citation record surfaced in UI and evaluators."""

    paper_id: str
    paper: str
    section: str
    page: int
    url: str
    passage: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "paper": self.paper,
            "section": self.section,
            "page": self.page,
            "url": self.url,
            "passage": self.passage,
        }


@dataclass
class RetrievalResult:
    """Structured output of the staged GraphRAG retrieval pipeline."""

    invoked_tools: List[str]
    graph_paths: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    raw_ranked_evidence: List[Dict[str, Any]]
    comparison: List[Dict[str, Any]]
    matching_papers: List[Dict[str, Any]]
    retrieval_strategy: str
    effective_retrieval_mode: str
    related: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to the legacy orchestrator retrieval dictionary format."""
        data: Dict[str, Any] = {
            "comparison": self.comparison,
            "matching_papers": self.matching_papers,
            "evidence": self.evidence,
            "raw_ranked_evidence": self.raw_ranked_evidence,
            "retrieval_strategy": self.retrieval_strategy,
            "effective_retrieval_mode": self.effective_retrieval_mode,
        }
        if self.related:
            data["related"] = self.related
        return {
            "invoked_tools": self.invoked_tools,
            "graph_paths": self.graph_paths,
            "data": data,
        }
