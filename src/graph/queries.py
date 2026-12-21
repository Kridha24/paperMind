"""Parameterized Cypher queries and query operations for ResearchGraph AI.
Defines verified graph queries and provides a dual-execution layer supporting
both live Neo4j AuraDB instances and the high-fidelity in-memory graph engine.
"""

import logging
from typing import List, Dict, Any, Optional
from src.graph.client import get_graph_service

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Parameterized Cypher Query Templates
# -----------------------------------------------------------------------------

CYPHER_GET_STATS = """
MATCH (p:Paper) WITH count(p) AS papers
MATCH (a:Author) WITH papers, count(a) AS authors
MATCH (c:Concept) WITH papers, authors, count(c) AS concepts
MATCH (m:Method) WITH papers, authors, concepts, count(m) AS methods
MATCH (l:Limitation) WITH papers, authors, concepts, methods, count(l) AS limitations
MATCH (e:Evidence) WITH papers, authors, concepts, methods, limitations, count(e) AS evidence
MATCH (cl:Claim) WITH papers, authors, concepts, methods, limitations, evidence, count(cl) AS claims
MATCH ()-[r]->() WITH papers, authors, concepts, methods, limitations, evidence, claims, count(r) AS relationships
RETURN {
    papers: papers,
    authors: authors,
    concepts: concepts,
    methods: methods,
    limitations: limitations,
    evidence: evidence,
    claims: claims,
    relationships: relationships
} AS stats
"""

CYPHER_SEARCH_PAPERS = """
MATCH (p:Paper)
WHERE toLower(p.title) CONTAINS toLower($keyword)
   OR toLower(p.abstract_summary) CONTAINS toLower($keyword)
OPTIONAL MATCH (p)-[:AUTHORED_BY]->(a:Author)
OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
OPTIONAL MATCH (p)-[:DISCUSSES]->(c:Concept)
RETURN p.id AS id,
       p.title AS title,
       p.publication_year AS year,
       p.url AS url,
       p.abstract_summary AS abstract,
       collect(DISTINCT a.name) AS authors,
       collect(DISTINCT m.name) AS methods,
       collect(DISTINCT c.canonical_name) AS concepts
ORDER BY p.publication_year DESC
"""

CYPHER_GET_ALL_PAPERS = """
MATCH (p:Paper)
OPTIONAL MATCH (p)-[:AUTHORED_BY]->(a:Author)
OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
OPTIONAL MATCH (p)-[:DISCUSSES]->(c:Concept)
RETURN p.id AS id,
       p.title AS title,
       p.publication_year AS year,
       p.url AS url,
       null AS doi,
       p.abstract_summary AS abstract,
       collect(DISTINCT a.name) AS authors,
       collect(DISTINCT m.name) AS methods,
       collect(DISTINCT c.canonical_name) AS concepts
ORDER BY p.publication_year DESC
"""

CYPHER_COMPARE_METHODS = """
MATCH (p:Paper)
WHERE p.id IN $paper_ids OR size($paper_ids) = 0
OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
OPTIONAL MATCH (m)-[:ADDRESSES]->(c:Concept)
OPTIONAL MATCH (m)-[:HAS_LIMITATION]->(l:Limitation)
OPTIONAL MATCH (p)-[:CONTAINS]->(e:Evidence)
RETURN p.id AS paper_id,
       p.title AS paper_title,
       p.url AS paper_url,
       m.name AS method_name,
       m.description AS method_description,
       [x IN collect(DISTINCT CASE WHEN c IS NOT NULL THEN {name: c.canonical_name, description: c.description} END) WHERE x IS NOT NULL] AS concepts,
       [x IN collect(DISTINCT CASE WHEN l IS NOT NULL THEN {description: l.description, category: l.category} END) WHERE x IS NOT NULL] AS limitations,
       [x IN collect(DISTINCT CASE WHEN e IS NOT NULL THEN {section: e.section, passage: e.passage, page: e.page, url: e.source_url} END) WHERE x IS NOT NULL] AS evidence
"""

CYPHER_DISCOVER_RELATED = """
MATCH (p:Paper {id: $paper_id})-[r:RELATED_TO]-(target:Paper)
OPTIONAL MATCH (target)-[:PROPOSES]->(m:Method)
OPTIONAL MATCH (target)-[:DISCUSSES]->(c:Concept)
RETURN target.id AS related_paper_id,
       target.title AS related_paper_title,
       target.url AS related_paper_url,
       r.shared_dimension AS shared_dimension,
       r.description AS connection_description,
       r.verified AS verified,
       collect(DISTINCT m.name) AS methods,
       collect(DISTINCT c.canonical_name) AS concepts
"""

CYPHER_RETRIEVE_EVIDENCE = """
MATCH (p:Paper)-[:CONTAINS]->(e:Evidence)
WHERE ($paper_id IS NULL OR p.id = $paper_id)
  AND ($keyword IS NULL OR toLower(e.passage) CONTAINS toLower($keyword) OR toLower(e.section) CONTAINS toLower($keyword))
RETURN p.id AS paper_id,
       p.title AS paper_title,
       e.id AS evidence_id,
       e.section AS section,
       coalesce(e.page, 1) AS page,
       e.passage AS passage,
       e.source_url AS source_url,
       'full_text' AS provenance_type,
       [] AS supported_claims
"""

CYPHER_GET_MULTI_HOP_PATHS = """
MATCH (p:Paper)-[:PROPOSES]->(m:Method)-[:ADDRESSES]->(c:Concept)
WHERE ($paper_id IS NULL OR p.id = $paper_id)
OPTIONAL MATCH (m)-[:HAS_LIMITATION]->(l:Limitation)
OPTIONAL MATCH (p)-[:CONTAINS]->(e:Evidence)
RETURN p.title AS paper,
       m.name AS method,
       c.canonical_name AS concept,
       l.description AS limitation,
       e.passage AS evidence_excerpt,
       e.section AS evidence_section
LIMIT 25
"""

CYPHER_GET_GRAPH_VISUALIZATION = """
MATCH (n)
OPTIONAL MATCH (n)-[r]->(m)
RETURN labels(n)[0] AS source_label,
       n.id AS source_id,
       coalesce(n.title, n.name, n.canonical_name, n.description, n.statement, n.id) AS source_name,
       type(r) AS rel_type,
       labels(m)[0] AS target_label,
       m.id AS target_id,
       coalesce(m.title, m.name, m.canonical_name, m.description, m.statement, m.id) AS target_name
"""


# -----------------------------------------------------------------------------
# Graph Query Manager with Hybrid Backend (Neo4j / In-Memory Fallback)
# -----------------------------------------------------------------------------

class GraphQueryManager:
    """Provides high-level graph querying methods, delegating to live Neo4j when available
    or executing against the authentic in-memory graph dataset.
    """

    def __init__(self):
        self.service = get_graph_service()

    def get_stats(self) -> Dict[str, int]:
        """Fetch node and relationship counts."""
        if self.service.is_using_live_neo4j():
            try:
                res = self.service.neo4j_client.execute_query(CYPHER_GET_STATS)
                if res and "stats" in res[0]:
                    return res[0]["stats"]
            except Exception as e:
                logger.error("Live stats query failed: %s", str(e))
        return self.service.in_memory_client.get_stats()

    def get_all_papers(self) -> List[Dict[str, Any]]:
        """Return all papers with metadata, authors, methods, and concepts."""
        if self.service.is_using_live_neo4j():
            try:
                return self.service.neo4j_client.execute_query(CYPHER_GET_ALL_PAPERS)
            except Exception as e:
                logger.error("Live get_all_papers query failed: %s", str(e))

    def get_all_papers(self, only_paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Return all papers with metadata, authors, methods, and concepts."""
        if self.service.is_using_live_neo4j():
            try:
                papers = self.service.neo4j_client.execute_query(CYPHER_GET_ALL_PAPERS)
                if only_paper_ids:
                    return [p for p in papers if p["id"] in only_paper_ids]
                return papers
            except Exception as e:
                logger.error("Live get_all_papers query failed: %s", str(e))

        # In-memory execution: read from in_memory_client nodes
        client = self.service.in_memory_client
        papers_list = []
        for n_id, n in client.nodes.items():
            if n.get("label") == "Paper":
                if only_paper_ids and n["id"] not in only_paper_ids:
                    continue
                authors = [
                    client.nodes[r["target"]]["name"]
                    for r in client.relationships
                    if r["source"] == n["id"] and r["type"] == "AUTHORED_BY" and r["target"] in client.nodes
                ]
                methods = [
                    client.nodes[r["target"]]["name"]
                    for r in client.relationships
                    if r["source"] == n["id"] and r["type"] == "PROPOSES" and r["target"] in client.nodes
                ]
                concepts = [
                    client.nodes[r["target"]]["canonical_name"]
                    for r in client.relationships
                    if r["source"] == n["id"] and r["type"] == "DISCUSSES" and r["target"] in client.nodes
                ]
                papers_list.append({
                    "id": n["id"],
                    "title": n.get("title", ""),
                    "year": n.get("publication_year", 2024),
                    "url": n.get("url", "Uploaded Document"),
                    "doi": n.get("doi"),
                    "abstract": n.get("abstract_summary", ""),
                    "authors": authors,
                    "methods": methods,
                    "concepts": concepts,
                })
        return papers_list

    def search_papers(self, keyword: str, only_paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Search papers and concepts matching keyword."""
        keyword_clean = keyword.strip().lower()
        all_papers = self.get_all_papers(only_paper_ids=only_paper_ids)
        if not keyword_clean:
            return all_papers

        matches = []
        for p in all_papers:
            text = (
                f"{p['title']} {p['abstract']} {' '.join(p['authors'])} "
                f"{' '.join(p['methods'])} {' '.join(p['concepts'])}"
            ).lower()
            if keyword_clean in text:
                matches.append(p)
        return matches

    def compare_methods(self, paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Compare methodologies, concepts, limitations, and evidence across papers."""
        p_ids = paper_ids or []
        if self.service.is_using_live_neo4j():
            try:
                return self.service.neo4j_client.execute_query(
                    CYPHER_COMPARE_METHODS, {"paper_ids": p_ids}
                )
            except Exception as e:
                logger.error("Live compare_methods query failed: %s", str(e))

        client = self.service.in_memory_client
        results = []
        target_papers = [
            n for n in client.nodes.values()
            if n.get("label") == "Paper" and (not p_ids or n["id"] in p_ids)
        ]

        for p in target_papers:
            method_ids = [
                r["target"] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "PROPOSES" and r["target"] in client.nodes
            ]
            concept_ids = [
                r["target"] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "DISCUSSES" and r["target"] in client.nodes
            ]
            concepts = [
                {"name": client.nodes[c_id].get("canonical_name", ""), "description": client.nodes[c_id].get("description", "")}
                for c_id in concept_ids if c_id in client.nodes
            ]
            limitation_ids = [
                r["target"] for r in client.relationships
                if r["source"] in method_ids and r["type"] == "HAS_LIMITATION" and r["target"] in client.nodes
            ]
            limitations = [
                {"description": client.nodes[l_id].get("description", ""), "category": client.nodes[l_id].get("category", "Scope")}
                for l_id in limitation_ids if l_id in client.nodes
            ]
            evidence_ids = [
                r["target"] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "CONTAINS" and r["target"] in client.nodes
            ]
            evidence = [
                {
                    "section": client.nodes[e_id].get("section", ""),
                    "page": client.nodes[e_id].get("page", 1),
                    "passage": client.nodes[e_id].get("passage", ""),
                    "url": client.nodes[e_id].get("source_url", "Uploaded Document")
                }
                for e_id in evidence_ids if e_id in client.nodes
            ]

            method_names = [client.nodes[m_id].get("name", "") for m_id in method_ids if m_id in client.nodes]
            method_desc = "; ".join([client.nodes[m_id].get("description", "") for m_id in method_ids if m_id in client.nodes])

            results.append({
                "paper_id": p["id"],
                "paper_title": p.get("title", ""),
                "paper_url": p.get("url", "Uploaded Document"),
                "method_name": ", ".join(method_names) or "Proposed Architecture",
                "method_description": method_desc,
                "concepts": concepts,
                "limitations": limitations,
                "evidence": evidence,
            })
        return results

    def discover_related_research(self, paper_id: str) -> List[Dict[str, Any]]:
        """Discover verified research relationships connecting to paper_id."""
        if self.service.is_using_live_neo4j():
            try:
                return self.service.neo4j_client.execute_query(
                    CYPHER_DISCOVER_RELATED, {"paper_id": paper_id}
                )
            except Exception as e:
                logger.error("Live discover_related_research query failed: %s", str(e))

        client = self.service.in_memory_client
        related = []
        for r in client.relationships:
            if r.get("type") == "RELATED_TO":
                target_id = None
                if r["source"] == paper_id:
                    target_id = r["target"]
                elif r["target"] == paper_id:
                    target_id = r["source"]
                if target_id and target_id in client.nodes:
                    target_paper = client.nodes[target_id]
                    related.append({
                        "related_paper_id": target_paper["id"],
                        "related_paper_title": target_paper.get("title", ""),
                        "related_paper_url": target_paper.get("url", "Uploaded Document"),
                        "shared_dimension": r.get("properties", {}).get("shared_dimension", "Shared Methodology"),
                        "connection_description": r.get("properties", {}).get("description", "Related research"),
                        "verified": r.get("properties", {}).get("verified", True),
                        "methods": [],
                        "concepts": [],
                    })
        return related

    def retrieve_evidence(
        self, paper_id: Optional[str] = None, keyword: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve original supporting evidence excerpts, sections, pages, and source URLs."""
        clean_kw = keyword.strip().lower() if keyword else None

        if self.service.is_using_live_neo4j():
            try:
                return self.service.neo4j_client.execute_query(
                    CYPHER_RETRIEVE_EVIDENCE, {"paper_id": paper_id, "keyword": clean_kw}
                )
            except Exception as e:
                logger.error("Live retrieve_evidence query failed: %s", str(e))

        client = self.service.in_memory_client
        ev_results = []
        for n_id, n in client.nodes.items():
            if n.get("label") == "Evidence":
                if paper_id and n.get("paper_id") != paper_id:
                    continue
                passage = n.get("passage", "")
                section = n.get("section", "")
                if clean_kw and (clean_kw not in passage.lower() and clean_kw not in section.lower()):
                    continue

                parent_paper = client.nodes.get(n.get("paper_id", ""), {})
                paper_title = parent_paper.get("title", "Uploaded Document")

                ev_results.append({
                    "paper_id": n.get("paper_id", ""),
                    "paper_title": paper_title,
                    "evidence_id": n["id"],
                    "section": section,
                    "page": n.get("page", 1),
                    "passage": passage,
                    "source_url": n.get("source_url", "Uploaded Document"),
                    "provenance_type": n.get("provenance_type", "full_text"),
                    "supported_claims": [],
                    "embedding": n.get("embedding"),
                    "chunk_id": n.get("chunk_id"),
                })
        return ev_results

    def get_multi_hop_paths(self, paper_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Extract multi-hop graph paths for explainable reasoning:
        Paper -> Method -> Concept -> Limitation -> Evidence.
        """
        if self.service.is_using_live_neo4j():
            try:
                return self.service.neo4j_client.execute_query(
                    CYPHER_GET_MULTI_HOP_PATHS, {"paper_id": paper_id}
                )
            except Exception as e:
                logger.error("Live multi-hop paths query failed: %s", str(e))

        client = self.service.in_memory_client
        paths = []
        target_papers = [
            n for n in client.nodes.values()
            if n.get("label") == "Paper" and (not paper_id or n["id"] == paper_id)
        ]
        for p in target_papers:
            methods = [
                client.nodes[r["target"]] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "PROPOSES" and r["target"] in client.nodes
            ]
            concepts = [
                client.nodes[r["target"]] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "DISCUSSES" and r["target"] in client.nodes
            ]
            evidence = [
                client.nodes[r["target"]] for r in client.relationships
                if r["source"] == p["id"] and r["type"] == "CONTAINS" and r["target"] in client.nodes
            ]

            for m in (methods or [{"name": "Proposed Method", "id": "m1"}]):
                limitations = [
                    client.nodes[r["target"]] for r in client.relationships
                    if r["source"] == m.get("id") and r["type"] == "HAS_LIMITATION" and r["target"] in client.nodes
                ]
                lim = limitations[0] if limitations else {}
                ev = evidence[0] if evidence else {}
                concept_name = concepts[0].get("canonical_name", "Research Concept") if concepts else "Concept"

                paths.append({
                    "paper": p.get("title", ""),
                    "paper_id": p["id"],
                    "method": m.get("name", "Methodology"),
                    "method_id": m.get("id", ""),
                    "concept": concept_name,
                    "concept_id": "",
                    "limitation": lim.get("description", "Not documented"),
                    "limitation_category": lim.get("category", "Scope"),
                    "evidence_excerpt": ev.get("passage", "Extracted text"),
                    "evidence_section": ev.get("section", "Passage"),
                    "page": ev.get("page", 1),
                    "source_url": p.get("url", "Uploaded Document"),
                })
        return paths

    def get_graph_elements_for_viz(self, paper_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Return all nodes and edges formatted for Plotly visualization, optionally filtered by paper_ids."""
        client = self.service.in_memory_client
        label_colors = {
            "Paper": "#8B5CF6",       # Violet
            "Author": "#38BDF8",      # Sky Blue
            "Method": "#34D399",      # Emerald Green
            "Concept": "#22D3EE",     # Cyan
            "Limitation": "#F87171",  # Rose
            "Evidence": "#A78BFA",    # Lavender
            "Claim": "#FBBF24",       # Amber
        }

        allowed_node_ids = set()
        if paper_ids:
            for pid in paper_ids:
                if pid in client.nodes:
                    allowed_node_ids.add(pid)
                    for r in client.relationships:
                        if r["source"] == pid:
                            allowed_node_ids.add(r["target"])
                            for r2 in client.relationships:
                                if r2["source"] == r["target"]:
                                    allowed_node_ids.add(r2["target"])
                        elif r["target"] == pid:
                            allowed_node_ids.add(r["source"])

        nodes_out = []
        for n_id, n in client.nodes.items():
            if allowed_node_ids and n_id not in allowed_node_ids:
                continue

            grp = n.get("label", "Entity")
            title_val = n.get("title") or n.get("name") or n.get("canonical_name") or n.get("description", "") or n_id
            disp_label = title_val[:28] + "..." if len(title_val) > 30 else title_val

            nodes_out.append({
                "id": n_id,
                "label": disp_label,
                "full_label": title_val,
                "group": grp,
                "color": label_colors.get(grp, "#00B4D8"),
                "size": 25 if grp == "Paper" else (20 if grp == "Method" else 15),
                "url": n.get("url") or n.get("source_url", ""),
                "details": f"[{grp}] {title_val}\n" + (f"Page: {n.get('page')}\n" if n.get('page') else "") + (n.get("passage", "")[:120] if n.get("passage") else ""),
            })

        edges_out = []
        node_id_set = {n["id"] for n in nodes_out}
        for r in client.relationships:
            if r["source"] in node_id_set and r["target"] in node_id_set:
                edges_out.append({
                    "from": r["source"],
                    "to": r["target"],
                    "label": r.get("type", "RELATED"),
                })

        return {
            "nodes": nodes_out,
            "edges": edges_out,
            "legend": label_colors,
        }

    def search_evidence_vectors(self, query_embedding: List[float], paper_id: Optional[str] = None, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search evidence vectors scoped strictly to paper_id."""
        return self.service.search_evidence_vectors(query_embedding, paper_id, top_k)


# Singleton query manager
_query_manager: Optional[GraphQueryManager] = None


def get_query_manager() -> GraphQueryManager:
    """Return singleton GraphQueryManager instance."""
    global _query_manager
    if _query_manager is None:
        _query_manager = GraphQueryManager()
    return _query_manager
