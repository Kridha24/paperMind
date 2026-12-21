"""Modular retrieval scoring, adaptive strategy routing, and candidate filtering.

Uses typed ScoredEvidence and EvidenceScores DTOs internally so each pipeline
stage operates on explicit fields rather than mutating raw dictionaries in-place.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from src.agent.lexicon import (
    PARAPHRASE_INDICATORS,
    QueryIntent,
    match_term_in_text,
)
from src.agent.models import EvidenceScores, ScoredEvidence

PENALTY_TERMS = (
    "user:", "assistant:", "system prompt", "instruction to annotator",
    "test prompt", "eval prompt", "birthday", "cake", "party", "appendix",
)


def to_scored_evidence(raw_evidence: List[Dict[str, Any]]) -> List[ScoredEvidence]:
    """Wrap raw evidence dicts in typed ScoredEvidence containers."""
    return [ScoredEvidence(raw=dict(ev), scores=EvidenceScores()) for ev in raw_evidence]


def score_evidence_lexical(
    candidates: List[ScoredEvidence],
    q_words: List[str],
    intent: QueryIntent,
) -> None:
    """Compute lexical, content, and structural graph scores on ScoredEvidence items."""
    for item in candidates:
        passage = item.passage
        section = item.section
        sec_lower = section.lower()
        full_text = f"{section} {passage}".lower()
        p_words = re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", full_text)

        score = 0.0
        content_score = 0.0
        matched_terms_count = 0

        for w in q_words:
            match_kind = match_term_in_text(w, full_text, text_words=p_words)
            if match_kind == "exact":
                score += 15
                content_score += 15
                matched_terms_count += 1
                if w in sec_lower:
                    score += 8
            elif match_kind == "synonym":
                score += 12
                content_score += 12
                matched_terms_count += 1
            elif match_kind == "stem":
                score += 8
                content_score += 8
                matched_terms_count += 1

        has_bigram = False
        if len(q_words) >= 2:
            for i in range(len(q_words) - 1):
                if f"{q_words[i]} {q_words[i + 1]}" in full_text:
                    score += 30
                    content_score += 30
                    has_bigram = True

        # Academic section weighting
        if content_score > 0 or not q_words or len(q_words) <= 2:
            if intent.is_architecture and any(
                s in sec_lower for s in ["method", "architecture", "system", "approach", "model", "framework", "design", "implementation"]
            ):
                score += 20
            if intent.is_limitation and any(
                s in sec_lower for s in ["limitation", "discussion", "threat", "failure", "constraint", "bottleneck"]
            ):
                score += 25
            if intent.is_evaluation and any(
                s in sec_lower for s in ["evaluation", "experiment", "result", "benchmark", "analysis", "finding"]
            ):
                score += 25
            if any(s in sec_lower for s in ["abstract", "introduction", "overview"]):
                score += 10
        elif not q_words:
            if intent.is_architecture and any(s in sec_lower for s in ["method", "architecture", "system"]):
                score += 15
            if intent.is_limitation and any(s in sec_lower for s in ["limitation", "threat"]):
                score += 15

        for pt in PENALTY_TERMS:
            if pt in full_text:
                score -= 30

        if re.match(r"^(?:page\s+\d+|\d+\s+of\s+\d+|p\.\s*\d+|department\s+of|university\s+of|@)", passage.strip(), re.I):
            score -= 100
        if len(passage.strip()) < 45 or not re.search(r"[A-Za-z]{3,}", passage):
            score -= 100

        s_graph = _compute_graph_section_score(sec_lower, intent)
        s_lex = max(0.0, min(1.0, score / 60.0))

        item.scores.computed_score = score
        item.scores.content_score = content_score
        item.scores.matched_terms_count = matched_terms_count
        item.scores.has_bigram = has_bigram
        item.scores.lexical_score = round(s_lex, 4)
        item.scores.graph_score = round(s_graph, 4)
        item.scores.semantic_score = 0.0


def _compute_graph_section_score(sec_lower: str, intent: QueryIntent) -> float:
    """Return structural graph relevance weight for a passage section."""
    if intent.is_architecture and any(s in sec_lower for s in ["method", "architecture", "system", "approach"]):
        return 1.0
    if intent.is_limitation and any(s in sec_lower for s in ["limitation", "threat", "failure", "constraint"]):
        return 1.0
    if intent.is_evaluation and any(s in sec_lower for s in ["evaluation", "experiment", "result", "benchmark"]):
        return 1.0
    if any(s in sec_lower for s in ["abstract", "introduction"]):
        return 0.4
    return 0.0


def select_retrieval_strategy(
    retrieval_mode: str,
    candidates: List[ScoredEvidence],
    q_words: List[str],
    q_lower: str,
    intent: QueryIntent,
) -> Tuple[str, str]:
    """Determine (effective_mode, retrieval_strategy) for adaptive or explicit retrieval."""
    if retrieval_mode != "adaptive":
        return retrieval_mode, retrieval_mode

    max_c_score = max((c.scores.content_score for c in candidates), default=0.0)
    max_matched = max((c.scores.matched_terms_count for c in candidates), default=0)
    has_bigram_match = any(c.scores.has_bigram for c in candidates)
    min_terms_for_conf = 2 if len(q_words) >= 3 else 1
    is_pure_struct = (intent.is_limitation and len(q_words) <= 3) or (intent.is_author and len(q_words) <= 3)
    is_potential_paraphrase = any(ind in q_lower for ind in PARAPHRASE_INDICATORS)

    if not is_potential_paraphrase and (
        (max_c_score >= 30 and (has_bigram_match or max_matched >= min_terms_for_conf))
        or (is_pure_struct and max_c_score >= 15)
    ):
        return "lexical_only", "adaptive_fast_path"

    return "hybrid", "adaptive_semantic_escalated"


def score_evidence_semantic(
    candidates: List[ScoredEvidence],
    question: str,
    emb_provider: Any,
    paper_id: Optional[str],
) -> None:
    """Compute cosine similarity between the query and each evidence candidate."""
    q_vec = emb_provider.embed_text(question)
    for item in candidates:
        e_vec = item.embedding
        if not e_vec:
            sec = item.section
            pas = item.passage
            txt = f"{sec}: {pas}" if sec else pas
            cid = item.raw.get("chunk_id") or emb_provider.generate_chunk_id(
                paper_id or "unknown", item.raw.get("evidence_id", "p"), txt
            )
            item.raw["chunk_id"] = cid
            e_vec = emb_provider.embed_text(txt, chunk_id=cid)
            item.embedding = e_vec
        s_sem = max(0.0, emb_provider.similarity(q_vec, e_vec))
        item.scores.semantic_score = round(s_sem, 4)


def rank_and_filter_evidence(
    candidates: List[ScoredEvidence],
    effective_mode: str,
    q_words: List[str],
    intent: QueryIntent,
    emb_provider: Any,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fuse scores, rank candidates, and return (valid_dicts, ranked_dicts)."""
    for item in candidates:
        sc = item.scores
        if effective_mode == "lexical_only":
            final_rank_score = sc.computed_score
        elif effective_mode == "vector_only":
            final_rank_score = sc.semantic_score * 100.0
        else:
            fused = (0.45 * sc.semantic_score) + (0.45 * sc.lexical_score) + (0.10 * sc.graph_score)
            final_rank_score = fused * 100.0 if sc.computed_score > -50 else sc.computed_score
        sc.final_rank_score = round(final_rank_score, 4)

    ranked = sorted(candidates, key=lambda c: c.scores.final_rank_score, reverse=True)
    rel_thresh = getattr(emb_provider, "relevance_threshold", 0.42)
    high_thresh = getattr(emb_provider, "high_confidence_threshold", 0.52)

    if effective_mode == "vector_only":
        valid = [
            c for c in ranked
            if c.scores.semantic_score >= rel_thresh and c.scores.computed_score > -50
        ]
    elif effective_mode == "lexical_only":
        if q_words and not intent.has_structural_focus:
            min_terms_required = 2 if len(q_words) >= 3 else 1
            valid = [
                c for c in ranked
                if c.scores.computed_score > 0 and (
                    c.scores.has_bigram
                    or c.scores.matched_terms_count >= min_terms_required
                    or c.scores.content_score >= 25
                )
            ]
        else:
            valid = [c for c in ranked if c.scores.computed_score > 0]
    else:
        valid = [
            c for c in ranked
            if c.scores.semantic_score >= high_thresh or (
                (c.scores.computed_score > 0 or c.scores.content_score > 0)
                and c.scores.final_rank_score > 25.0
            )
        ]

    return [c.to_dict() for c in valid], [c.to_dict() for c in ranked]
