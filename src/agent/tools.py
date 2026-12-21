"""Research Agent Tools for ResearchGraph AI.
Provides structured, graph-backed retrieval tools:
- Tool A: search_papers
- Tool B: compare_methods
- Tool C: discover_related_research
- Tool D: retrieve_evidence
Also extracts concrete, multi-hop graph reasoning paths for explainability.
"""

from typing import List, Dict, Any, Optional
from src.graph.queries import get_query_manager


class ResearchTools:
    """Encapsulates graph retrieval tools for research question answering and explainability."""

    def __init__(self):
        self.qm = get_query_manager()

    def search_papers(self, query: str, only_paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Tool A: Search papers, concepts, methods, and metadata by keywords.
        Returns matching papers and the relevant graph nodes discovered.
        """
        results = self.qm.search_papers(query, only_paper_ids=only_paper_ids)
        graph_paths = []
        for p in results[:3]:
            methods_str = ", ".join(p.get("methods", [])) or "Architecture"
            concepts_str = ", ".join(p.get("concepts", [])[:2]) or "Memory"
            graph_paths.append({
                "source": p["title"],
                "path_description": f"Paper ({p['title']}) ──[:PROPOSES]──> Method ({methods_str}) ──[:DISCUSSES]──> Concept ({concepts_str})",
                "nodes": [
                    {"label": "Paper", "name": p["title"], "id": p["id"], "url": p.get("url")},
                    {"label": "Method", "name": methods_str},
                    {"label": "Concept", "name": concepts_str},
                ]
            })

        return {
            "query": query,
            "count": len(results),
            "papers": results,
            "graph_paths": graph_paths,
        }

    def compare_methods(self, paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Tool B: Multi-paper methodology and limitation comparison.
        Compares proposed methods, addressed concepts, reported limitations,
        and supporting evidence across selected papers.
        """
        comparison_records = self.qm.compare_methods(paper_ids)
        graph_paths = []

        for rec in comparison_records:
            method_name = rec.get("method_name", "Method")
            paper_title = rec.get("paper_title", "Paper")
            limitations = rec.get("limitations", [])
            concepts = rec.get("concepts", [])

            if limitations:
                lim_text = limitations[0]["description"]
                graph_paths.append({
                    "source": paper_title,
                    "path_description": f"Paper ({paper_title}) ──[:PROPOSES]──> Method ({method_name}) ──[:HAS_LIMITATION]──> Limitation ({lim_text[:60]}...)",
                    "nodes": [
                        {"label": "Paper", "name": paper_title, "id": rec["paper_id"], "url": rec.get("paper_url")},
                        {"label": "Method", "name": method_name},
                        {"label": "Limitation", "name": lim_text},
                    ]
                })
            elif concepts:
                concept_name = concepts[0]["name"] if isinstance(concepts[0], dict) else str(concepts[0])
                graph_paths.append({
                    "source": paper_title,
                    "path_description": f"Paper ({paper_title}) ──[:PROPOSES]──> Method ({method_name}) ──[:DISCUSSES]──> Concept ({concept_name})",
                    "nodes": [
                        {"label": "Paper", "name": paper_title, "id": rec["paper_id"], "url": rec.get("paper_url")},
                        {"label": "Method", "name": method_name},
                        {"label": "Concept", "name": concept_name},
                    ]
                })
            else:
                graph_paths.append({
                    "source": paper_title,
                    "path_description": f"Paper ({paper_title}) ──[:PROPOSES]──> Method ({method_name})",
                    "nodes": [
                        {"label": "Paper", "name": paper_title, "id": rec["paper_id"], "url": rec.get("paper_url")},
                        {"label": "Method", "name": method_name},
                    ]
                })

        return {
            "papers_compared": len(comparison_records),
            "records": comparison_records,
            "graph_paths": graph_paths,
        }

    def discover_related_research(self, paper_id: str) -> Dict[str, Any]:
        """Tool C: Discover related research connected through verified concepts,
        methods, and explicitly documented inter-paper relationships.
        Does NOT fabricate citations; all returned links are verified.
        """
        related_records = self.qm.discover_related_research(paper_id)
        graph_paths = []

        for rel in related_records:
            graph_paths.append({
                "source": paper_id,
                "path_description": f"Source Paper ──[:RELATED_TO ({rel['shared_dimension']})]──> Related Paper ({rel['related_paper_title']})",
                "connection_description": rel["connection_description"],
                "verified": rel["verified"],
                "nodes": [
                    {"label": "Source Paper", "id": paper_id},
                    {"label": "Relationship", "name": f"RELATED_TO ({rel['shared_dimension']})"},
                    {"label": "Related Paper", "name": rel["related_paper_title"], "id": rel["related_paper_id"], "url": rel.get("related_paper_url")},
                ]
            })

        return {
            "source_paper_id": paper_id,
            "count": len(related_records),
            "related_papers": related_records,
            "graph_paths": graph_paths,
        }

    def retrieve_evidence(
        self, paper_id: Optional[str] = None, keyword: Optional[str] = None
    ) -> Dict[str, Any]:
        """Tool D: Retrieve authentic evidence excerpts, source URLs, and section locations.
        Grounds every factual claim in explicit paper passages.
        """
        evidence_records = self.qm.retrieve_evidence(paper_id=paper_id, keyword=keyword)
        graph_paths = []

        for ev in evidence_records[:4]:
            graph_paths.append({
                "source": ev["paper_title"],
                "path_description": f"Paper ({ev['paper_title']}) ──[:CONTAINS]──> Evidence ({ev['section']}) ──[:PROVENANCE]──> Source URL",
                "nodes": [
                    {"label": "Paper", "name": ev["paper_title"], "id": ev["paper_id"]},
                    {"label": "Evidence", "name": ev["section"], "id": ev["evidence_id"], "excerpt": ev["passage"][:120]},
                    {"label": "Source", "url": ev["source_url"]},
                ]
            })

        return {
            "count": len(evidence_records),
            "evidence": evidence_records,
            "graph_paths": graph_paths,
        }

    def search_evidence_vectors(
        self, query_embedding: List[float], paper_id: Optional[str] = None, top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Tool E: Retrieve evidence passages using semantic vector similarity."""
        return self.qm.search_evidence_vectors(query_embedding=query_embedding, paper_id=paper_id, top_k=top_k)


# Singleton tools instance
_tools_instance: Optional[ResearchTools] = None


def get_research_tools() -> ResearchTools:
    """Return singleton ResearchTools instance."""
    global _tools_instance
    if _tools_instance is None:
        _tools_instance = ResearchTools()
    return _tools_instance
