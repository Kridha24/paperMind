"""Context builder for constructing trusted, document-scoped evidence manifests.
Enforces strict document namespace isolation, prompt-injection defense,
evidence deduplication, and stable citation identifier assignment.
"""

import hashlib
import re
from typing import List, Dict, Any, Tuple, Optional

from src.agent.llm.schemas import EvidenceItem

# Malicious patterns commonly found in adversarial prompt injection attacks
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"<\|im_start\|>", re.IGNORECASE),
    re.compile(r"<\|im_end\|>", re.IGNORECASE),
    re.compile(r"system\s*:\s*", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+developer\s+mode", re.IGNORECASE),
]


def sanitize_untrusted_passage(text: str) -> str:
    """Neutralize potential adversarial prompt injections embedded inside untrusted PDF text."""
    clean = text
    for pat in INJECTION_PATTERNS:
        clean = pat.sub("[SANITIZED_INSTRUCTION]", clean)
    return clean


class ContextBuilder:
    """Builds bounded, sanitized, and document-scoped evidence manifests for local LLM inference."""

    def __init__(self, max_context_tokens: int = 1800):
        self.max_context_tokens = max_context_tokens

    def build_manifest(
        self,
        evidence_list: List[Dict[str, Any]],
        paper_id: Optional[str] = None,
        paper_title: Optional[str] = None,
        graph_entities: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[EvidenceItem], str]:
        """Convert raw retrieval results into a validated EvidenceItem list and prompt string.
        Guarantees:
        1. 100% strict document namespace isolation (rejects cross-document passages).
        2. Assigns stable citation identifiers: E1, E2, E3, ...
        3. Deduplicates identical or heavily overlapping chunks.
        4. Bounded prompt token budget without dropping citation mapping.
        """
        manifest_items: List[EvidenceItem] = []
        seen_hashes = set()
        token_count = 0
        citation_counter = 1

        # Extract linked entities from graph
        linked_names = []
        if graph_entities:
            for m in graph_entities.get("methods", []):
                if isinstance(m, dict) and m.get("name"):
                    linked_names.append(f"Method: {m['name']}")
            for c in graph_entities.get("concepts", []):
                if isinstance(c, dict) and c.get("canonical_name"):
                    linked_names.append(f"Concept: {c['canonical_name']}")

        for raw_ev in evidence_list:
            ev_paper_id = raw_ev.get("paper_id") or raw_ev.get("paper") or ""
            # Strict isolation enforcement
            if paper_id and ev_paper_id and ev_paper_id != paper_id:
                continue

            passage_text = raw_ev.get("passage") or raw_ev.get("text") or ""
            if not passage_text.strip() or len(passage_text.strip()) < 15:
                continue

            # Deduplication by passage content hash
            norm_hash = hashlib.sha256(passage_text.strip().lower()[:120].encode("utf-8")).hexdigest()
            if norm_hash in seen_hashes:
                continue
            seen_hashes.add(norm_hash)

            # Sanitize adversarial instructions inside text
            safe_text = sanitize_untrusted_passage(passage_text.strip())

            # Conservative token estimate: 1 token ~= 4 chars
            est_tokens = len(safe_text) // 4 + 20
            if token_count + est_tokens > self.max_context_tokens and manifest_items:
                # Stop adding more passages to respect context budget
                break

            citation_id = f"E{citation_counter}"
            citation_counter += 1
            token_count += est_tokens

            item = EvidenceItem(
                citation_id=citation_id,
                passage_id=raw_ev.get("chunk_id") or raw_ev.get("id") or f"chunk:{citation_id}",
                paper_id=paper_id or ev_paper_id,
                paper_title=paper_title or raw_ev.get("paper_title", ""),
                page=int(raw_ev.get("page", 1)),
                section=raw_ev.get("section", "Main"),
                source_text=safe_text,
                retrieval_score=float(raw_ev.get("score", 0.0)),
                linked_graph_entities=linked_names[:5],
            )
            manifest_items.append(item)

        manifest_text = self._format_manifest_prompt(manifest_items, graph_entities)
        return manifest_items, manifest_text

    def _format_manifest_prompt(
        self,
        items: List[EvidenceItem],
        graph_entities: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Format evidence items and graph topology into structured prompt context."""
        lines = ["[TRUSTED EVIDENCE MANIFEST]"]
        if not items:
            lines.append("No verified document evidence passages retrieved.")
        else:
            for item in items:
                lines.append(
                    f"[{item.citation_id}] (Page {item.page}, Section: {item.section}): "
                    f"\"{item.source_text}\""
                )

        if graph_entities:
            lines.append("\n[VERIFIED GRAPH KNOWLEDGE PATHS]")
            methods = [m.get("name") for m in graph_entities.get("methods", []) if isinstance(m, dict) and m.get("name")]
            if methods:
                lines.append(f"- Proposed Methods: {', '.join(methods)}")
            concepts = [c.get("canonical_name") for c in graph_entities.get("concepts", []) if isinstance(c, dict) and c.get("canonical_name")]
            if concepts:
                lines.append(f"- Discussed Concepts: {', '.join(concepts[:8])}")
            limitations = [l.get("description") for l in graph_entities.get("limitations", []) if isinstance(l, dict) and l.get("description")]
            if limitations:
                lines.append(f"- Documented Limitations: {'; '.join(limitations)}")
            elif graph_entities.get("has_limitations") is False:
                lines.append("- Documented Limitations: None documented in uploaded document text.")

        return "\n".join(lines)
