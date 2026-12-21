"""Independent Claim and Citation Verification Pipeline.
Enforces multi-layer validation:
- Layer A: Structural validation (JSON integrity, valid citation IDs, namespace isolation).
- Layer B: Deterministic semantic entailment:
    1. Negation polarity checking (detects positive vs. negative contradictions).
    2. Polar antonym / directional conflict checking (increase/decrease, outperform/underperform, etc.).
    3. Subject-object relational direction checking (e.g., A triggers B vs. B triggers A).
    4. Quantitative and inequality consistency verification.
    5. Substantive content term grounding.
- Layer C: Ambiguity containment and safe withholding:
    - Ambiguous claims (< 0.55 overlap or weak grounding) are marked 'unverified'.
    - Only claims with verified entailment and zero contradiction are retained in verified_claims.
"""

import re
from typing import List, Dict, Any, Tuple, Set, Optional

from src.agent.llm.schemas import Claim, EvidenceItem, GroundedAnswerResponse

RESEARCH_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "will", "been", "have", "has", "had", "which", "about", "into", "their",
    "there", "then", "than", "them", "these", "those", "also", "some", "such",
    "paper", "study", "research", "method", "author", "approach", "results",
    "system", "model", "presents", "introduces", "uses", "using", "proposed"
}

# Regex to capture quantitative claims: numbers, percentages, multipliers, dimensions
NUMERICAL_PATTERN = re.compile(r"\b(?:\d+(?:\.\d+)?%?|\d+x|\d+-d|\d+k|\d+m)\b", re.IGNORECASE)

# Polar Antonym pairs: if claim uses one term and cited evidence strictly uses the opposite, flag as contradiction
POLAR_ANTONYM_PAIRS: List[Tuple[str, str]] = [
    ("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"), ("increasing", "decreasing"),
    ("accelerate", "decelerate"), ("accelerates", "decelerates"), ("accelerated", "decelerated"),
    ("improve", "degrade"), ("improves", "degrades"), ("improved", "degraded"), ("improvement", "degradation"),
    ("outperform", "underperform"), ("outperforms", "underperforms"), ("outperformed", "underperformed"),
    ("higher", "lower"), ("highest", "lowest"), ("faster", "slower"), ("maximum", "minimum"),
    ("present", "absent"), ("presence", "absence"),
    ("enable", "prevent"), ("enables", "prevents"), ("enabled", "prevented"),
    ("succeed", "fail"), ("succeeds", "fails"), ("success", "failure"),
    ("more", "less"), ("greater", "fewer"), ("overhead", "speedup"),
]

# Negation indicators
NEGATION_WORDS = {
    "not", "never", "cannot", "can't", "fails", "failed", "neither", "nor", "no",
    "without", "unable", "unsupported", "lacks", "lacking", "rarely"
}

# Directional action verbs representing asymmetric causal/functional relationships
DIRECTIONAL_VERBS = {
    "triggers", "triggered", "triggering",
    "regulates", "regulated", "regulating",
    "compiles", "compiled", "compiling",
    "produces", "produced", "producing",
    "inhibits", "inhibited", "inhibiting",
    "activates", "activated", "activating",
    "causes", "caused", "causing",
    "swaps", "swapped", "swapping",
    "drives", "driven", "driving",
    "generates", "generated", "generating",
}


class ClaimVerifier:
    """Validates structured claims produced by the local LLM against trusted evidence passages."""

    def __init__(self, min_content_overlap_ratio: float = 0.55):
        # Strict grounding threshold: >= 0.55 required for full factual verification
        self.min_content_overlap_ratio = min_content_overlap_ratio

    def verify_response(
        self,
        response: GroundedAnswerResponse,
        manifest_items: List[EvidenceItem],
        active_paper_id: Optional[str] = None,
    ) -> Tuple[GroundedAnswerResponse, Dict[str, Any]]:
        """Run structural, semantic entailment, and ambiguity verification across all claims.
        Updates support_status, validation_notes, and numerical_accuracy on each claim.
        Returns the verified response and detailed verification statistics.
        """
        manifest_map: Dict[str, EvidenceItem] = {
            item.citation_id: item for item in manifest_items
        }

        verified_claims: List[Claim] = []
        rejected_claims: List[Claim] = []
        unverified_claims: List[Claim] = []

        total_claims = len(response.claims)
        valid_citations_count = 0
        hallucinated_citations_count = 0
        numerical_hallucinations_count = 0

        for claim in response.claims:
            is_valid, status, notes, num_ok = self._verify_single_claim(
                claim=claim,
                manifest_map=manifest_map,
                active_paper_id=active_paper_id,
            )

            claim.support_status = status
            claim.validation_notes = notes
            claim.numerical_accuracy = num_ok

            if status == "verified":
                verified_claims.append(claim)
                valid_citations_count += len(claim.evidence_ids)
            elif status == "unverified":
                unverified_claims.append(claim)
            elif status == "partially_verified":
                # Treat partially verified / ambiguous claims as unverified for user presentation
                unverified_claims.append(claim)
            else:  # rejected
                rejected_claims.append(claim)
                if "unknown citation" in notes.lower() or "cross-document" in notes.lower():
                    hallucinated_citations_count += 1
                if num_ok is False:
                    numerical_hallucinations_count += 1

        # Check if answer has verified content
        has_verified_content = len(verified_claims) > 0
        answer_status = response.answer_status

        if not has_verified_content:
            if answer_status not in ("refused", "honest_absence"):
                answer_status = "refused"
                response.summary = "Insufficient verified evidence exists in the uploaded document to answer this inquiry."

        response.answer_status = answer_status
        response.claims = verified_claims  # Only present strictly verified claims in primary answer

        stats = {
            "total_claims_generated": total_claims,
            "verified_claims_count": len(verified_claims),
            "unverified_claims_count": len(unverified_claims),
            "rejected_claims_count": len(rejected_claims),
            "valid_citations_count": valid_citations_count,
            "hallucinated_citations_count": hallucinated_citations_count,
            "numerical_hallucinations_count": numerical_hallucinations_count,
            "has_verified_content": has_verified_content,
            "verified_claims": [c.model_dump() for c in verified_claims],
            "unverified_claims": [c.model_dump() for c in unverified_claims],
            "rejected_claims": [c.model_dump() for c in rejected_claims],
        }

        return response, stats

    def _verify_single_claim(
        self,
        claim: Claim,
        manifest_map: Dict[str, EvidenceItem],
        active_paper_id: Optional[str] = None,
    ) -> Tuple[bool, str, str, Optional[bool]]:
        """Verify an individual claim against its cited evidence passages with factual entailment checks."""
        # Layer A: Structural and Citation Verification
        if not claim.evidence_ids:
            return False, "unverified", "No citation identifiers provided for this claim.", None

        cited_passages: List[EvidenceItem] = []
        for eid in claim.evidence_ids:
            if eid not in manifest_map:
                return (
                    False,
                    "rejected",
                    f"Unknown citation ID '{eid}' does not exist in the trusted evidence manifest.",
                    None,
                )
            ev_item = manifest_map[eid]
            if active_paper_id and ev_item.paper_id != active_paper_id:
                return (
                    False,
                    "rejected",
                    f"Cross-document violation: Citation '{eid}' belongs to '{ev_item.paper_id}', not active '{active_paper_id}'.",
                    None,
                )
            cited_passages.append(ev_item)

        combined_evidence_text = " ".join(p.source_text for p in cited_passages)
        combined_evidence_lower = combined_evidence_text.lower()
        claim_lower = claim.text.lower()

        # Layer B.1: Numerical and Quantitative Alignment
        num_valid, num_notes, num_ok = self._check_numerical_alignment(claim.text, combined_evidence_text)
        if not num_valid:
            return False, "rejected", num_notes, num_ok

        # Layer B.2: Negation Inversion Detection
        neg_valid, neg_notes = self._check_negation_inversion(claim_lower, combined_evidence_lower)
        if not neg_valid:
            return False, "rejected", neg_notes, num_ok

        # Layer B.3: Polar Antonym / Directional Contradiction Detection
        ant_valid, ant_notes = self._check_polar_antonyms(claim_lower, combined_evidence_lower)
        if not ant_valid:
            return False, "rejected", ant_notes, num_ok

        # Layer B.4: Asymmetric Relational Reversal Detection
        rel_valid, rel_notes = self._check_relational_direction(claim_lower, combined_evidence_lower)
        if not rel_valid:
            return False, "rejected", rel_notes, num_ok

        # Layer B.5: Substantive Grounding & Ambiguity Threshold Calibration
        claim_terms = [
            w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", claim_lower)
            if w not in RESEARCH_STOPWORDS
        ]

        if not claim_terms:
            return True, "verified", "Claim contains only standard connectives.", num_ok

        evidence_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", combined_evidence_lower))
        matched_terms = [w for w in claim_terms if self._is_term_supported(w, evidence_words, combined_evidence_lower)]

        overlap_ratio = len(matched_terms) / len(claim_terms)

        if overlap_ratio >= self.min_content_overlap_ratio:
            return True, "verified", f"Substantively supported ({int(overlap_ratio * 100)}% term alignment).", num_ok
        elif overlap_ratio >= 0.30:
            # Ambiguous grounding: moderate overlap, but lacks strict factual entailment certainty
            return (
                False,
                "unverified",
                f"Ambiguous grounding: {int(overlap_ratio * 100)}% alignment (below strict 55% verified entailment threshold).",
                num_ok,
            )
        else:
            return False, "unverified", f"Insufficient grounding in cited passages ({int(overlap_ratio * 100)}% alignment).", num_ok

    def _check_numerical_alignment(
        self, claim_text: str, evidence_text: str
    ) -> Tuple[bool, str, Optional[bool]]:
        """Verify that quantitative claims, numbers, and inequalities match cited evidence."""
        claim_numbers = set(NUMERICAL_PATTERN.findall(claim_text.lower()))
        if not claim_numbers:
            return True, "No quantitative terms to verify.", None

        evidence_numbers = set(NUMERICAL_PATTERN.findall(evidence_text.lower()))
        unsupported = claim_numbers - evidence_numbers
        if unsupported:
            return (
                False,
                f"Numerical hallucination: Quantitative terms {sorted(list(unsupported))} do not appear in cited evidence.",
                False,
            )

        # Check basic inequality contradictions (e.g. claim says 'greater than X' while evidence says 'less than X')
        claim_lower = claim_text.lower()
        ev_lower = evidence_text.lower()
        if ("greater than" in claim_lower or "more than" in claim_lower or "exceeds" in claim_lower):
            if ("less than" in ev_lower or "below" in ev_lower or "under" in ev_lower) and not ("greater than" in ev_lower or "more than" in ev_lower):
                return False, "Factual contradiction: inequality direction inverted relative to evidence.", False
        elif ("less than" in claim_lower or "fewer than" in claim_lower or "under" in claim_lower):
            if ("greater than" in ev_lower or "above" in ev_lower or "exceeds" in ev_lower) and not ("less than" in ev_lower or "under" in ev_lower):
                return False, "Factual contradiction: inequality direction inverted relative to evidence.", False

        return True, "Quantitative figures verified.", True

    def _check_negation_inversion(
        self, claim_lower: str, evidence_lower: str
    ) -> Tuple[bool, str]:
        """Detect negation polarity mismatches between claim and cited evidence."""
        claim_has_neg = any(re.search(rf"\b{neg}\b", claim_lower) for neg in NEGATION_WORDS)

        # Extract content words from claim (excluding stopwords and negation words)
        content_words = [
            w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", claim_lower)
            if w not in RESEARCH_STOPWORDS and w not in NEGATION_WORDS
        ]

        if len(content_words) < 2:
            return True, ""

        # Break evidence into sentences
        ev_sentences = re.split(r"[.!?\n]", evidence_lower)
        for sent in ev_sentences:
            shared = [w for w in content_words if w in sent]
            # If a sentence shares significant proposition words with the claim
            if len(shared) >= 2 and (len(shared) / len(content_words)) >= 0.5:
                sent_has_neg = any(re.search(rf"\b{neg}\b", sent) for neg in NEGATION_WORDS)
                if claim_has_neg and not sent_has_neg:
                    claim_negs = [w for w in NEGATION_WORDS if re.search(r"\b" + re.escape(w) + r"\b", claim_lower)]
                    return (
                        False,
                        f"Factual contradiction: Claim asserts negative proposition with '{claim_negs}' while cited evidence sentence is affirmative.",
                    )
                elif not claim_has_neg and sent_has_neg:
                    sent_negs = [w for w in NEGATION_WORDS if re.search(r"\b" + re.escape(w) + r"\b", sent)]
                    return (
                        False,
                        f"Factual contradiction: Cited evidence explicitly negates the claim proposition with '{sent_negs}'.",
                    )

        return True, ""

    def _check_polar_antonyms(
        self, claim_lower: str, evidence_lower: str
    ) -> Tuple[bool, str]:
        """Detect polar antonym conflicts (e.g., increase vs decrease, improve vs degrade)."""
        claim_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]+\b", claim_lower))
        ev_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]+\b", evidence_lower))

        for pos_term, neg_term in POLAR_ANTONYM_PAIRS:
            if pos_term in claim_tokens:
                if neg_term in ev_tokens and pos_term not in ev_tokens:
                    return (
                        False,
                        f"Factual contradiction: Polar antonym conflict. Claim asserts '{pos_term}', but cited evidence states opposing '{neg_term}'.",
                    )
            elif neg_term in claim_tokens:
                if pos_term in ev_tokens and neg_term not in ev_tokens:
                    return (
                        False,
                        f"Factual contradiction: Polar antonym conflict. Claim asserts '{neg_term}', but cited evidence states opposing '{pos_term}'.",
                    )

        return True, ""

    def _check_relational_direction(
        self, claim_lower: str, evidence_lower: str
    ) -> Tuple[bool, str]:
        """Detect reversed subject-object directional relations around key transitive verbs."""
        for verb in DIRECTIONAL_VERBS:
            if re.search(r"\b" + re.escape(verb) + r"\b", claim_lower) and re.search(r"\b" + re.escape(verb) + r"\b", evidence_lower):
                c_parts = re.split(r"\b" + re.escape(verb) + r"\b", claim_lower, maxsplit=1)
                e_parts = re.split(r"\b" + re.escape(verb) + r"\b", evidence_lower, maxsplit=1)
                if len(c_parts) == 2 and len(e_parts) == 2:
                    c_before_words = {w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", c_parts[0]) if w not in RESEARCH_STOPWORDS}
                    c_after_words = {w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", c_parts[1]) if w not in RESEARCH_STOPWORDS}
                    e_before_words = {w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", e_parts[0]) if w not in RESEARCH_STOPWORDS}
                    e_after_words = {w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", e_parts[1]) if w not in RESEARCH_STOPWORDS}

                    # Check for subject-object reversal across the directional verb
                    if (c_before_words & e_after_words) and (c_after_words & e_before_words):
                        # Ensure it's not a symmetric restatement
                        if not (c_before_words & e_before_words):
                            subj_match = sorted(list(c_before_words & e_after_words))
                            obj_match = sorted(list(c_after_words & e_before_words))
                            return (
                                False,
                                f"Relational reversal: Claim asserts '{subj_match}' {verb} '{obj_match}', but cited evidence specifies that '{obj_match}' {verb} '{subj_match}'.",
                            )

        return True, ""

    def _is_term_supported(self, term: str, ev_words: Set[str], ev_text: str) -> bool:
        """Helper to match terms with basic stemming support."""
        if term in ev_text:
            return True
        t_stem = re.sub(r"(?:ing|tion|ed|es|s)$", "", term)
        for ew in ev_words:
            if len(term) >= 4 and len(ew) >= 4 and (ew.startswith(term[:4]) or term.startswith(ew[:4])):
                return True
            ew_stem = re.sub(r"(?:ing|tion|ed|es|s)$", "", ew)
            if len(t_stem) >= 3 and len(ew_stem) >= 3 and (
                t_stem == ew_stem or ew_stem.startswith(t_stem) or t_stem.startswith(ew_stem)
            ):
                return True
        return False
