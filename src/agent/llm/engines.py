"""Pluggable AnswerEngine strategies for ResearchGraph AI.

Encapsulates Ollama, Gemini, and Deterministic synthesis behind a single
Protocol so new LLM backends can be added without modifying orchestrator logic.
"""

from dataclasses import dataclass
import logging
from typing import Any, Callable, Dict, List, Optional, Protocol

from src.agent.prompts import RESEARCH_AGENT_SYSTEM_PROMPT, RESEARCH_SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SynthesisContext:
    """Immutable bundle of retrieval outputs passed to an AnswerEngine."""

    question: str
    paper_id: Optional[str]
    data: Dict[str, Any]
    evidence_list: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    graph_paths: List[Dict[str, Any]]
    target_record: Dict[str, Any]
    base_meta: Dict[str, Any]


class AnswerEngine(Protocol):
    """Strategy interface for answer synthesis backends."""

    name: str

    def synthesize(self, ctx: SynthesisContext) -> Optional[Dict[str, Any]]:
        """Generate a grounded answer dict, or return None if unavailable/failed."""
        ...


class OllamaAnswerEngine:
    """Local Ollama structured JSON synthesis engine."""

    name = "ollama"

    def __init__(self, synthesizer: Any):
        self._synthesizer = synthesizer

    def synthesize(self, ctx: SynthesisContext) -> Optional[Dict[str, Any]]:
        if not self._synthesizer:
            return None
        try:
            p_title = ctx.target_record.get("paper_title", "Uploaded Document")
            llm_res = self._synthesizer.synthesize(
                question=ctx.question,
                evidence_list=ctx.evidence_list,
                paper_id=ctx.paper_id,
                paper_title=p_title,
                graph_entities=ctx.target_record,
            )
            return {
                "question": ctx.question,
                "answer": llm_res["answer"],
                "summary": llm_res.get("summary", ""),
                "claims": llm_res.get("claims", []),
                "limitations": llm_res.get("limitations", []),
                "unanswered_aspects": llm_res.get("unanswered_aspects", []),
                "citations": llm_res.get("citations", ctx.citations),
                "graph_paths": ctx.graph_paths,
                "evidence": ctx.evidence_list[:5],
                "evidence_manifest": llm_res.get("evidence_manifest", []),
                "is_grounded": True,
                "is_out_of_scope": llm_res.get("is_out_of_scope", False),
                "is_llm_powered": True,
                "answer_engine": self.name,
                "model_name": llm_res.get("model_name", "qwen3:4b"),
                "validation_stats": llm_res.get("validation_stats", {}),
                **ctx.base_meta,
            }
        except Exception as e:
            logger.warning("Local Ollama synthesis failed (%s), safely falling back.", str(e))
            return None


class GeminiAnswerEngine:
    """Google Gemini synthesis engine."""

    name = "gemini"

    def __init__(self, gemini_client: Any, sdk_type: Optional[str], model_name: str):
        self._client = gemini_client
        self._sdk_type = sdk_type
        self._model_name = model_name

    def synthesize(self, ctx: SynthesisContext) -> Optional[Dict[str, Any]]:
        if self._client is None:
            return None

        graph_context_lines = []
        for rec in ctx.data.get("comparison", [])[:5]:
            lims = "; ".join(
                f"{l['category']}: {l['description']}"
                for l in rec.get("limitations", [])
                if l.get("description")
            )
            concs = ", ".join(c["name"] for c in rec.get("concepts", []) if c.get("name"))
            graph_context_lines.append(
                f"Paper: {rec['paper_title']} ({rec['paper_id']})\n"
                f"  - Proposed Method: {rec['method_name']}\n"
                f"  - Key Concepts: {concs}\n"
                f"  - Documented Limitations: {lims if lims else 'None documented in text.'}\n"
            )

        evidence_context_lines = [
            f"[{ev['paper']} | Page {ev['page']} | {ev['section']}]\nExcerpt: \"{ev['passage']}\"\n"
            for ev in ctx.citations[:6]
        ]
        prompt = RESEARCH_SYNTHESIS_PROMPT.format(
            question=ctx.question,
            graph_context="\n".join(graph_context_lines),
            evidence_context="\n".join(evidence_context_lines),
        )
        try:
            if self._sdk_type == "google-genai":
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config={"system_instruction": RESEARCH_AGENT_SYSTEM_PROMPT},
                )
                answer_text = response.text
            else:
                response = self._client.generate_content(
                    f"{RESEARCH_AGENT_SYSTEM_PROMPT}\n\n{prompt}"
                )
                answer_text = response.text

            return {
                "question": ctx.question,
                "answer": answer_text,
                "citations": ctx.citations,
                "graph_paths": ctx.graph_paths,
                "evidence": ctx.evidence_list[:5],
                "is_grounded": True,
                "is_out_of_scope": False,
                "is_llm_powered": True,
                "answer_engine": self.name,
                **ctx.base_meta,
            }
        except Exception as e:
            logger.warning("Gemini generation failed (%s), safely falling back.", str(e))
            return None


class DeterministicAnswerEngine:
    """Offline-safe deterministic grounded synthesis engine."""

    name = "deterministic"

    def __init__(self, generator_fn: Callable[[str, Dict[str, Any], List[Dict[str, Any]], Optional[str]], str]):
        self._generator_fn = generator_fn

    def synthesize(self, ctx: SynthesisContext) -> Dict[str, Any]:
        answer_text = self._generator_fn(
            ctx.question, ctx.data, ctx.citations, ctx.paper_id
        )
        return {
            "question": ctx.question,
            "answer": answer_text,
            "citations": ctx.citations,
            "graph_paths": ctx.graph_paths,
            "evidence": ctx.evidence_list[:5],
            "is_grounded": True,
            "is_out_of_scope": False,
            "is_llm_powered": False,
            "answer_engine": self.name,
            **ctx.base_meta,
        }
