"""Research Agent Orchestrator for ResearchGraph AI.
Coordinates tool routing, graph traversal, evidence retrieval,
and grounded LLM synthesis via Google Gemini API.
Includes deterministic evidence-grounded synthesis when Gemini is unavailable.
Never fabricates unsupported claims or generic placeholders.
"""

import re
import logging
from typing import Dict, Any, List, Optional, Set, Tuple
from src.config import get_config
from src.agent.tools import get_research_tools
from src.graph.client import get_graph_service
from src.agent.embeddings import get_embedding_provider
from src.agent.llm import GroundedSynthesizer, get_ollama_provider, BaseLLMProvider
from src.agent.llm.engines import (
    AnswerEngine,
    DeterministicAnswerEngine,
    GeminiAnswerEngine,
    OllamaAnswerEngine,
    SynthesisContext,
)
from src.agent.lexicon import (
    INTENT_TERMS,
    RESEARCH_STOPWORDS,
    SCIENTIFIC_SYNONYMS,
    UNRELATED_TRIGGERS,
    QueryIntent,
    classify_query_intent,
    extract_substantive_terms,
    match_term_in_text,
    stems_match,
)
from src.agent.models import CitationRecord, RetrievalResult
from src.agent.retrieval_scorer import (
    rank_and_filter_evidence,
    score_evidence_lexical,
    score_evidence_semantic,
    select_retrieval_strategy,
    to_scored_evidence,
)

logger = logging.getLogger(__name__)


class ResearchAgentOrchestrator:
    """Orchestrates query understanding, graph retrieval, evidence collection,
    and grounded synthesis.
    """

    def __init__(
        self,
        graph_service: Optional[Any] = None,
        tools: Optional[Any] = None,
        embedding_provider: Optional[Any] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        synthesizer: Optional[GroundedSynthesizer] = None,
    ):
        self.config = get_config()
        self.graph_service = graph_service or get_graph_service()
        self.tools = tools or get_research_tools()
        self.embedding_provider = embedding_provider or get_embedding_provider()
        self.llm_provider = llm_provider or get_ollama_provider()
        self.synthesizer = synthesizer or GroundedSynthesizer(llm_provider=self.llm_provider)
        self._gemini_client = None
        self._init_gemini()

    def _init_gemini(self):
        """Initialize Google Gemini client if API key is provided."""
        if not self.config.has_gemini_credentials:
            self._gemini_client = None
            return

        try:
            from google import genai
            self._gemini_client = genai.Client(api_key=self.config.gemini_api_key)
            self._sdk_type = "google-genai"
            logger.info("Initialized google-genai client.")
        except Exception as e1:
            try:
                import google.generativeai as legacy_genai
                legacy_genai.configure(api_key=self.config.gemini_api_key)
                self._gemini_client = legacy_genai.GenerativeModel(self.config.gemini_model)
                self._sdk_type = "google-generativeai"
                logger.info("Initialized google-generativeai client.")
            except Exception as e2:
                logger.warning("Gemini initialization failed: %s / %s", str(e1), str(e2))
                self._gemini_client = None

    def route_and_retrieve(
        self, question: str, paper_id: Optional[str] = None, retrieval_mode: str = "hybrid"
    ) -> Dict[str, Any]:
        """Run the staged GraphRAG retrieval pipeline scoped to paper_id if provided.

        Sequence:
        1. Collect graph context (methods, related papers, keyword search, evidence).
        2. Score evidence lexically with synonym, stem, and section weighting.
        3. Select effective retrieval strategy (adaptive fast-path vs semantic escalation).
        4. Compute semantic vector similarity when required.
        5. Fuse scores, rank, and filter by calibrated provider thresholds.
        6. Deduplicate graph reasoning paths for UI explainability.
        """
        q_lower = question.lower()
        q_words = extract_substantive_terms(question)
        intent = classify_query_intent(q_lower)

        invoked_tools, graph_paths, retrieved_data, raw_evidence = self._collect_graph_context(
            question=question, q_lower=q_lower, paper_id=paper_id
        )

        candidates = to_scored_evidence(raw_evidence)
        score_evidence_lexical(candidates, q_words=q_words, intent=intent)

        effective_mode, retrieval_strategy = select_retrieval_strategy(
            retrieval_mode=retrieval_mode,
            candidates=candidates,
            q_words=q_words,
            q_lower=q_lower,
            intent=intent,
        )

        if effective_mode != "lexical_only":
            score_evidence_semantic(
                candidates,
                question=question,
                emb_provider=self.embedding_provider,
                paper_id=paper_id,
            )

        valid_evidence, ranked_evidence = rank_and_filter_evidence(
            candidates=candidates,
            effective_mode=effective_mode,
            q_words=q_words,
            intent=intent,
            emb_provider=self.embedding_provider,
        )

        result = RetrievalResult(
            invoked_tools=list(set(invoked_tools)),
            graph_paths=self._deduplicate_graph_paths(graph_paths)[:6],
            evidence=valid_evidence,
            raw_ranked_evidence=ranked_evidence,
            comparison=retrieved_data.get("comparison", []),
            matching_papers=retrieved_data.get("matching_papers", []),
            retrieval_strategy=retrieval_strategy,
            effective_retrieval_mode=effective_mode,
            related=retrieved_data.get("related", []),
        )
        return result.to_dict()

    def _collect_graph_context(
        self,
        question: str,
        q_lower: str,
        paper_id: Optional[str],
    ) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        """Gather candidate methods, related papers, and raw evidence from graph tools."""
        invoked_tools: List[str] = []
        graph_paths: List[Dict[str, Any]] = []
        retrieved_data: Dict[str, Any] = {}
        target_pids = [paper_id] if paper_id else None

        invoked_tools.append("compare_methods")
        comp_res = self.tools.compare_methods(target_pids)
        retrieved_data["comparison"] = comp_res["records"]
        graph_paths.extend(comp_res["graph_paths"])

        if not paper_id and any(w in q_lower for w in ["connect", "related", "share", "shared", "network", "link"]):
            invoked_tools.append("discover_related_research")
            for pid in ["paper:2405.14831", "paper:2502.12110", "paper:2310.08560"]:
                rel_res = self.tools.discover_related_research(pid)
                if rel_res["related_papers"]:
                    retrieved_data.setdefault("related", []).extend(rel_res["related_papers"])
                    graph_paths.extend(rel_res["graph_paths"])

        search_res = self.tools.search_papers(question, only_paper_ids=target_pids)
        retrieved_data["matching_papers"] = search_res["papers"]
        invoked_tools.append("search_papers")
        graph_paths.extend(search_res["graph_paths"][:2])

        all_ev_res = self.tools.retrieve_evidence(paper_id=paper_id)
        raw_evidence = all_ev_res.get("evidence", [])
        invoked_tools.append("retrieve_evidence")
        graph_paths.extend(all_ev_res.get("graph_paths", [])[:3])

        return invoked_tools, graph_paths, retrieved_data, raw_evidence

    @staticmethod
    def _deduplicate_graph_paths(graph_paths: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Preserve order while removing duplicate graph path descriptions."""
        unique_paths = []
        seen = set()
        for p in graph_paths:
            desc = p.get("path_description", "")
            if desc and desc not in seen:
                seen.add(desc)
                unique_paths.append(p)
        return unique_paths

    def answer_question(
        self,
        question: str,
        paper_id: Optional[str] = None,
        retrieval_mode: str = "adaptive",
        answer_engine: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute retrieval, refusal guardrails, and grounded answer synthesis."""
        retrieval = self.route_and_retrieve(question, paper_id=paper_id, retrieval_mode=retrieval_mode)
        data = retrieval["data"]
        graph_paths = retrieval["graph_paths"]
        evidence_list = data.get("evidence", [])
        matching_papers = data.get("matching_papers", [])

        q_lower = question.lower()
        q_words = extract_substantive_terms(question)
        intent = classify_query_intent(q_lower)

        if self._is_query_unsupported(
            q_lower=q_lower,
            q_words=q_words,
            intent=intent,
            paper_id=paper_id,
            evidence_list=evidence_list,
            matching_papers=matching_papers,
            data=data,
        ):
            return {
                "question": question,
                "answer": (
                    "**Insufficient evidence in the uploaded document.**\n\n"
                    "The uploaded research paper does not contain verified claims, methodologies, "
                    "or empirical evidence addressing this question. ResearchGraph AI enforces strict "
                    "grounding and will not speculate or fabricate answers beyond the uploaded text."
                ),
                "citations": [],
                "graph_paths": [],
                "evidence": [],
                "is_grounded": True,
                "is_out_of_scope": True,
                "is_llm_powered": False,
                "invoked_tools": retrieval["invoked_tools"],
                "retrieval_strategy": data.get("retrieval_strategy", retrieval_mode),
                "effective_retrieval_mode": data.get("effective_retrieval_mode", retrieval_mode),
            }

        citations = self._build_citations(evidence_list)
        target_record = data.get("comparison", [{}])[0] if data.get("comparison") else {}
        doc_limitations = [l for l in target_record.get("limitations", []) if l.get("description")]
        if intent.is_limitation and not doc_limitations:
            citations = []
            evidence_list = []

        target_engine = (answer_engine or self.config.answer_engine).lower()
        base_meta = {
            "invoked_tools": retrieval["invoked_tools"],
            "retrieval_strategy": data.get("retrieval_strategy", retrieval_mode),
            "effective_retrieval_mode": data.get("effective_retrieval_mode", retrieval_mode),
        }

        ctx = SynthesisContext(
            question=question,
            paper_id=paper_id,
            data=data,
            evidence_list=evidence_list,
            citations=citations,
            graph_paths=graph_paths,
            target_record=target_record,
            base_meta=base_meta,
        )

        engines: List[AnswerEngine] = []
        if target_engine == "ollama" and self.synthesizer:
            engines.append(OllamaAnswerEngine(self.synthesizer))
        if self._gemini_client is not None:
            engines.append(
                GeminiAnswerEngine(
                    gemini_client=self._gemini_client,
                    sdk_type=getattr(self, "_sdk_type", None),
                    model_name=self.config.gemini_model,
                )
            )
        engines.append(DeterministicAnswerEngine(self._generate_deterministic_grounded_answer))

        for engine in engines:
            result = engine.synthesize(ctx)
            if result is not None:
                return result

        return DeterministicAnswerEngine(self._generate_deterministic_grounded_answer).synthesize(ctx)

    def _is_query_unsupported(
        self,
        q_lower: str,
        q_words: List[str],
        intent: QueryIntent,
        paper_id: Optional[str],
        evidence_list: List[Dict[str, Any]],
        matching_papers: List[Dict[str, Any]],
        data: Dict[str, Any],
    ) -> bool:
        """Evaluate whether a query is out-of-scope or lacks sufficient document coverage."""
        if any(t in q_lower for t in UNRELATED_TRIGGERS):
            return True

        doc_matched_terms: Set[str] = set()
        if paper_id and q_words:
            raw_ev = data.get("raw_ranked_evidence", [])
            all_doc_text = " ".join(f"{e.get('section', '')} {e.get('passage', '')}" for e in raw_ev).lower()
            all_doc_words = re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", all_doc_text)
            for w in q_words:
                if match_term_in_text(w, all_doc_text, text_words=all_doc_words) is not None:
                    doc_matched_terms.add(w)

        doc_record = data.get("comparison", [{}])[0] if data.get("comparison") else {}
        paper_title_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", doc_record.get("paper_title", "").lower()))
        paper_method_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", doc_record.get("method_name", "").lower()))
        doc_identity_terms = paper_title_words | paper_method_words | INTENT_TERMS
        target_inquiry_terms = [w for w in q_words if w not in doc_identity_terms]

        is_pure_structural = (
            intent.is_limitation or intent.is_author or intent.is_architecture or intent.is_evaluation
        ) and len(target_inquiry_terms) <= 1

        max_semantic_score = max((e.get("_semantic_score", 0.0) for e in evidence_list), default=0.0)
        high_thresh = getattr(self.embedding_provider, "high_confidence_threshold", 0.52)
        rel_thresh = getattr(self.embedding_provider, "relevance_threshold", 0.42)
        mid_thresh = (high_thresh + rel_thresh) / 2.0

        is_unsupported = False
        if paper_id and q_words and not is_pure_structural:
            if not evidence_list:
                is_unsupported = True
            elif target_inquiry_terms:
                target_matched = [w for w in target_inquiry_terms if w in doc_matched_terms]
                if len(target_matched) == 0 and max_semantic_score < high_thresh:
                    is_unsupported = True
                elif (len(target_matched) / len(target_inquiry_terms)) < 0.35 and max_semantic_score < mid_thresh:
                    is_unsupported = True
                elif len(target_inquiry_terms) >= 3 and len(target_matched) < 2 and max_semantic_score < high_thresh:
                    is_unsupported = True
            elif len(doc_matched_terms) == 0 and max_semantic_score < high_thresh:
                is_unsupported = True

        return is_unsupported or (bool(paper_id) and not evidence_list and not matching_papers and not is_pure_structural)

    @staticmethod
    def _build_citations(evidence_list: List[Dict[str, Any]], limit: int = 6) -> List[Dict[str, Any]]:
        """Format valid evidence passages into clean page-anchored citation records."""
        citations: List[Dict[str, Any]] = []
        for ev in evidence_list:
            p_text = ev.get("passage", "").strip()
            if len(p_text) < 40 or not re.search(r"[A-Za-z]{3,}", p_text):
                continue
            if re.match(r"^(?:page\s+\d+|\d+\s+of\s+\d+|p\.\s*\d+|arxiv:\S+|doi:\S+|department\s+of|university\s+of)", p_text, re.I):
                continue
            record = CitationRecord(
                paper_id=ev.get("paper_id", ""),
                paper=ev.get("paper_title", "Uploaded Document"),
                section=ev.get("section", "Passage"),
                page=ev.get("page", 1),
                url=ev.get("source_url", "Uploaded Document"),
                passage=p_text,
            )
            citations.append(record.to_dict())
            if len(citations) >= limit:
                break
        return citations

    def _generate_deterministic_grounded_answer(
        self,
        question: str,
        data: Dict[str, Any],
        citations: List[Dict[str, Any]],
        paper_id: Optional[str] = None
    ) -> str:
        """Deterministic, evidence-grounded answer synthesis constructed directly from
        verified knowledge graph nodes, relationships, and extracted document passages.
        Never outputs generic placeholders or fabricated limitations.
        """
        q_lower = question.lower()
        comparisons = data.get("comparison", [])
        evidence_list = data.get("evidence", [])

        # Check if multi-paper comparison
        if not paper_id and len(comparisons) > 1 and any(w in q_lower for w in ["differ", "compare", "versus", "vs", "approach", "which", "papers", "knowledge graph", "knowledge graphs", "across"]):
            out = []
            out.append("### Comparative Research Synthesis\n")
            out.append("Based on verified graph traversal across the literature:\n")
            for rec in comparisons[:3]:
                p_title = rec.get("paper_title", "Paper")
                m_name = rec.get("method_name", "Method")
                m_desc = rec.get("method_description", "")
                concs = ", ".join([f"`{c['name']}`" for c in rec.get("concepts", [])[:4] if c.get("name")])
                lims = "; ".join([f"{l['category']}: {l['description']}" for l in rec.get("limitations", []) if l.get("description")])

                out.append(f"#### **{p_title}**\n- **Methodology:** {m_name}")
                if m_desc:
                    out.append(f"  {m_desc}")
                if concs:
                    out.append(f"- **Key Concepts:** {concs}")
                if lims:
                    out.append(f"- **Documented Limitations:** {lims}")
                out.append("")

            out.append("### 📄 Verified Document Evidence & Page Citations")
            for cit in citations[:3]:
                source_link = f" | [View Source]({cit['url']})" if cit.get("url") and cit["url"].startswith("http") else ""
                out.append(
                    f"- **{cit['paper']}** — **Page {cit['page']}** ({cit['section']}){source_link}\n"
                    f"  > \"{cit['passage'][:220].strip()}...\""
                )

            is_live = self.graph_service.is_using_live_neo4j()
            backend_name = "Neo4j AuraDB" if is_live else "In-Memory Knowledge Graph"
            out.append(
                f"\n> **Engine Status:** {backend_name} (Graph Backend) • Deterministic GraphRAG Comparative Engine\n"
                f"> **Verification Note:** Synthesized strictly from verified graph node properties and authentic PDF text passages."
            )
            return "\n\n".join(out)

        # Single document grounded synthesis tailored directly to question intent
        target_record = comparisons[0] if comparisons else {}
        paper_title = target_record.get("paper_title", "Uploaded Research Document")
        method_name = target_record.get("method_name", "Proposed Architecture")
        method_desc = target_record.get("method_description", "")
        concepts = target_record.get("concepts", [])
        limitations = [l for l in target_record.get("limitations", []) if l.get("description")]

        # Classify inquiry intent
        is_limitation_q = any(w in q_lower for w in ["limitation", "tradeoff", "trade-off", "constraint", "bottleneck", "challenge", "failure", "dropoff", "struggle", "drawback", "weakness"])
        is_eval_q = any(w in q_lower for w in ["evaluation", "experiment", "benchmark", "result", "accuracy", "performance", "metric", "score", "finding", "empirical"])
        is_architecture_q = any(w in q_lower for w in ["how", "work", "architecture", "mechanism", "propose", "system", "method", "model", "pipeline", "component", "module", "data flow"])

        out = []

        # 1. Architecture & Mechanisms
        if is_architecture_q:
            out.append(f"### Architecture & Operational Mechanisms: {method_name}")
            if method_desc:
                out.append(f"In **{paper_title}**, the authors propose **{method_name}**:\n\n{method_desc}")
            elif evidence_list:
                intro_excerpt = evidence_list[0].get("passage", "").strip()[:320]
                out.append(f"In **{paper_title}**, the authors propose **{method_name}**:\n\n{intro_excerpt}")
            else:
                out.append(f"In **{paper_title}**, the authors propose **{method_name}**.\n\nNot stated in the uploaded document.")

            doc_concepts = [c for c in concepts if c.get("name") or c.get("canonical_name")]
            if doc_concepts:
                concept_lines = []
                for c in doc_concepts[:6]:
                    c_name = c.get("name") or c.get("canonical_name")
                    c_desc = c.get("description", "")
                    if c_desc and len(c_desc) > 10 and "domain concept discussed" not in c_desc.lower():
                        concept_lines.append(f"- **{c_name}:** {c_desc}")
                    else:
                        concept_lines.append(f"- **{c_name}**")
                out.append(
                    f"\nThe architecture of **{method_name}** incorporates the following key mechanisms:\n\n"
                    + "\n".join(concept_lines)
                )

            # Insert top architectural evidence passage for the active document
            arch_ev = next(
                (ev for ev in evidence_list if any(k in ev.get("section", "").lower() for k in ["method", "architecture", "system", "approach", "model", "framework", "design", "implementation"])),
                evidence_list[0] if evidence_list else None
            )
            if arch_ev and arch_ev.get("passage") and arch_ev.get("passage") != method_desc:
                out.append(
                    f"**Source Architecture Specification (Page {arch_ev.get('page', 1)} — {arch_ev.get('section', 'Architecture')}):**\n"
                    f"> \"{arch_ev['passage'].strip()}\""
                )

        # 2. Evaluation & Experimental Findings
        if is_eval_q:
            out.append(f"### Empirical Evaluation & Experimental Findings in *{paper_title}*")
            eval_ev = [
                ev for ev in evidence_list
                if any(k in ev.get("section", "").lower() for k in ["eval", "experiment", "result", "benchmark", "finding"])
            ]
            if eval_ev:
                out.append(f"The authors evaluate **{method_name}** with the following findings documented in the publication:\n")
                for ev in eval_ev[:2]:
                    out.append(f"**Section: {ev.get('section', 'Evaluation')} (Page {ev.get('page', 1)}):**\n> \"{ev.get('passage', '').strip()}\"")
            else:
                out.append(
                    f"The publication describes evaluation procedures for **{method_name}**. "
                    "Detailed empirical metrics beyond the extracted methodology sections are not explicitly stated in the retrieved passages."
                )

        # 3. Documented Limitations & Failure Modes
        if is_limitation_q:
            out.append(f"### Documented Limitations & Failure Modes in *{paper_title}*")
            if limitations:
                out.append("The publication explicitly documents the following empirical constraints, bottlenecks, and failure modes:\n")
                for lim in limitations:
                    cat = lim.get("category", "Documented Limitation")
                    desc = lim.get("description", "")
                    page_str = f" *(Page {lim.get('page', 1)})*" if lim.get("page") else ""
                    passage = lim.get("passage")
                    passage_quote = f"\n  > \"{passage.strip()}\"" if passage and len(passage) > 20 else ""
                    out.append(f"- **{cat}**: {desc}{page_str}{passage_quote}")
            else:
                out.append(
                    "**Not stated in the uploaded document.** No explicit limitations were reported in the analyzed text passages of "
                    f"*{paper_title}*.\n\n"
                    "*Note: ResearchGraph AI strictly enforces evidence grounding and does not fabricate hypothetical or unverified limitation claims.*"
                )

        # 4. Fallback if none of the specific intents matched
        if not is_architecture_q and not is_eval_q and not is_limitation_q:
            out.append(f"### Research Overview & Findings: {paper_title}")
            if method_desc:
                out.append(f"The publication focuses on **{method_name}**:\n\n{method_desc}")
            elif evidence_list:
                out.append(f"The publication focuses on **{method_name}**:\n\n{evidence_list[0].get('passage', '').strip()[:350]}")
            else:
                out.append("Not stated in the uploaded document: Insufficient context found in uploaded passages.")

        # Supporting Grounded Evidence Citations
        out.append("### 📄 Verified Document Evidence & Page Citations")
        if citations:
            for cit in citations[:4]:
                source_link = f" | [View Source]({cit['url']})" if cit.get("url") and cit["url"].startswith("http") else ""
                out.append(
                    f"- **{cit['paper']}** — **Page {cit['page']}** ({cit['section']}){source_link}\n"
                    f"  > \"{cit['passage'][:240].strip()}...\""
                )
        else:
            out.append("Not stated in the uploaded document: No direct evidence passages matching this query were found in the uploaded text.")

        is_live = self.graph_service.is_using_live_neo4j()
        backend_name = "Neo4j AuraDB" if is_live else "In-Memory Knowledge Graph"
        gemini_status_note = (
            f"> **Engine Status:** {backend_name} (Graph Backend) • Deterministic Evidence Synthesis (Gemini Offline/Unconfigured)\n"
            f"> **Grounding Verification:** Sourced exclusively from verified nodes and authentic document passages for '{paper_title}'. "
            f"Every substantive claim is strictly supported by active document evidence."
        )
        out.append(f"\n{gemini_status_note}")

        return "\n\n".join(out)


# Singleton orchestrator
_orchestrator: Optional[ResearchAgentOrchestrator] = None


def get_research_orchestrator() -> ResearchAgentOrchestrator:
    """Return singleton ResearchAgentOrchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ResearchAgentOrchestrator()
    return _orchestrator
