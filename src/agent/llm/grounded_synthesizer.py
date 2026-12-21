"""Grounded Research Synthesizer.
Integrates ContextBuilder, OllamaProvider, and ClaimVerifier to deliver
fluent, question-specific, and strictly grounded research explanations.
"""

import logging
import time
from typing import Dict, Any, List, Optional, Tuple

from src.agent.llm.base import BaseLLMProvider, LLMProviderError
from src.agent.llm.ollama_provider import get_ollama_provider
from src.agent.llm.context_builder import ContextBuilder
from src.agent.llm.claim_verifier import ClaimVerifier
from src.agent.llm.schemas import (
    GroundedAnswerResponse,
    GROUNDED_RESPONSE_JSON_SCHEMA,
    EvidenceItem,
    Claim,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ResearchGraph AI, a precision scientific research reasoning engine.
Your task is to answer the user's research inquiry strictly and exclusively using the provided [TRUSTED EVIDENCE MANIFEST].

CRITICAL GROUNDING RULES:
1. Answer the question directly, fluently, and factually based strictly on the provided evidence passages.
2. Every factual claim in the claims array MUST cite one or more valid Evidence IDs (e.g. ["E1"], ["E1", "E2"]) from the manifest.
3. NEVER invent facts, numerical values, equations, authors, citations, or causal relationships.
4. PARTIAL SUPPORT & COMPOSITE INQUIRIES: When the question asks whether a supported paper mechanism fulfills an unmentioned goal, premise, or benefit (e.g. asking whether virtual context management reduces datacenter cooling costs):
   - You MUST NOT refuse. Set answer_status to "partially_answered".
   - In summary and claims, explain what the paper DOES state regarding the mechanism (e.g. virtual context management), citing valid Evidence IDs.
   - List the unmentioned goal or premise (e.g. datacenter electrical cooling costs) in unanswered_aspects.
5. CONCISE EVIDENCE: If the evidence provides a high-level or concise description of a mechanism (e.g., "2-hop personalized random walk"), formulate the grounded claim for that fact and list any deeper mechanical details in unanswered_aspects; do NOT refuse simply because the evidence description is concise.
6. HONEST ABSENCE: If the user asks whether something is documented (such as limitations or negative results) and none are stated in the text, set answer_status to "honest_absence" and state clearly that the document does not mention it.
7. COMPLETE ABSENCE / OUT OF SCOPE: ONLY set answer_status to "refused" when the evidence manifest contains ZERO relevant information or the topic is entirely unrelated to the paper.
8. Output strictly valid JSON conforming to the schema.
"""


class GroundedSynthesizer:
    """Orchestrates evidence manifest construction, local LLM generation, and claim validation."""

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        context_builder: Optional[ContextBuilder] = None,
        claim_verifier: Optional[ClaimVerifier] = None,
    ):
        self.llm_provider = llm_provider or get_ollama_provider()
        self.context_builder = context_builder or ContextBuilder()
        self.claim_verifier = claim_verifier or ClaimVerifier()

    def synthesize(
        self,
        question: str,
        evidence_list: List[Dict[str, Any]],
        paper_id: Optional[str] = None,
        paper_title: Optional[str] = None,
        graph_entities: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate a verified, evidence-grounded research answer.
        Returns a rich answer dictionary or signals insufficient evidence.
        """
        t0 = time.perf_counter()

        # 1. Build trusted evidence manifest
        manifest_items, manifest_prompt = self.context_builder.build_manifest(
            evidence_list=evidence_list,
            paper_id=paper_id,
            paper_title=paper_title,
            graph_entities=graph_entities,
        )

        if not manifest_items:
            return {
                "question": question,
                "answer": "Insufficient verified evidence exists in the uploaded document to answer this inquiry.",
                "summary": "No verified evidence passages retrieved.",
                "claims": [],
                "citations": [],
                "is_grounded": True,
                "is_out_of_scope": True,
                "is_llm_powered": False,
                "answer_engine": "ollama_fallback",
                "validation_stats": {"has_verified_content": False},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2. Construct prompt
        prompt = (
            f"{manifest_prompt}\n\n"
            f"USER QUESTION: {question}\n\n"
            f"Generate a strictly grounded response in JSON adhering to the specified schema."
        )

        # 3. Generate structured response via local LLM
        gen_result = self.llm_provider.generate_structured(
            prompt=prompt,
            schema=GROUNDED_RESPONSE_JSON_SCHEMA,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=600,
        )

        parsed_dict = gen_result.get("parsed", {})
        try:
            raw_response = GroundedAnswerResponse.model_validate(parsed_dict)
        except Exception as ve:
            logger.warning("Pydantic validation of LLM output failed: %s", str(ve))
            # Graceful recovery for minor schema discrepancies
            raw_response = GroundedAnswerResponse(
                answer_status="answered" if parsed_dict.get("summary") else "refused",
                summary=parsed_dict.get("summary") or "Unable to synthesize answer.",
                claims=[
                    Claim(claim_id=c.get("claim_id", f"C{i+1}"), text=c.get("text", ""), evidence_ids=c.get("evidence_ids", []))
                    for i, c in enumerate(parsed_dict.get("claims", []))
                    if isinstance(c, dict)
                ],
                limitations=parsed_dict.get("limitations", []),
                unanswered_aspects=parsed_dict.get("unanswered_aspects", []),
            )

        # 4. Multi-layer verification
        verified_resp, val_stats = self.claim_verifier.verify_response(
            response=raw_response,
            manifest_items=manifest_items,
            active_paper_id=paper_id,
        )

        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 5. Format citations list compatible with existing UI & evaluators
        manifest_map = {item.citation_id: item for item in manifest_items}
        citations_output = []
        for item in manifest_items:
            citations_output.append({
                "citation_id": item.citation_id,
                "paper": item.paper_title or "Uploaded Paper",
                "paper_id": item.paper_id,
                "page": item.page,
                "section": item.section,
                "passage": item.source_text,
                "score": item.retrieval_score,
            })

        # 6. Assemble Markdown answer text
        is_refusal = verified_resp.answer_status == "refused" or not val_stats["has_verified_content"]
        is_honest_absence = verified_resp.answer_status == "honest_absence"
        formatted_answer = self._format_markdown_answer(
            verified_resp=verified_resp,
            manifest_map=manifest_map,
            is_refusal=is_refusal,
            is_honest_absence=is_honest_absence,
        )

        meta = self.llm_provider.model_metadata()

        return {
            "question": question,
            "answer": formatted_answer,
            "summary": verified_resp.summary,
            "claims": [c.model_dump() for c in verified_resp.claims],
            "limitations": verified_resp.limitations,
            "unanswered_aspects": verified_resp.unanswered_aspects,
            "citations": [] if is_refusal else citations_output,
            "evidence_manifest": [item.model_dump() for item in manifest_items],
            "is_grounded": True,
            "is_out_of_scope": is_refusal,
            "is_llm_powered": True,
            "answer_engine": "ollama",
            "model_name": meta.get("model_name", "local_ollama"),
            "prompt_tokens": gen_result.get("prompt_eval_count", 0),
            "generated_tokens": gen_result.get("eval_count", 0),
            "validation_stats": val_stats,
            "latency_ms": total_latency_ms,
        }

    def _format_markdown_answer(
        self,
        verified_resp: GroundedAnswerResponse,
        manifest_map: Dict[str, EvidenceItem],
        is_refusal: bool,
        is_honest_absence: bool,
    ) -> str:
        """Render fluent, structured Markdown with inline citation badges and claim breakdowns."""
        if is_refusal:
            return (
                "**Insufficient Evidence in Uploaded Document**\n\n"
                f"{verified_resp.summary}\n\n"
                "The active paper does not contain sufficient verified passages to answer this question."
            )

        lines = [f"{verified_resp.summary}\n"]

        if verified_resp.claims:
            lines.append("### Grounded Scientific Findings")
            for c in verified_resp.claims:
                cit_badges = " ".join(f"[{eid}]" for eid in c.evidence_ids)
                lines.append(f"- {c.text} {cit_badges}")

        if verified_resp.limitations:
            lines.append("\n### Documented Limitations")
            for lim in verified_resp.limitations:
                lines.append(f"- {lim}")

        if verified_resp.unanswered_aspects:
            lines.append("\n### Unanswered Aspects (Missing Evidence)")
            for unans in verified_resp.unanswered_aspects:
                lines.append(f"- {unans}")

        return "\n".join(lines)
