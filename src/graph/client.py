"""Neo4j Database Client and fallback graph engine for ResearchGraph AI.
Provides real Neo4j driver connectivity, parameterized Cypher execution,
and an in-memory graph driver fallback when credentials are not configured.
"""

import logging
import time
from typing import List, Dict, Any, Optional, Protocol, runtime_checkable
from neo4j import GraphDatabase, Driver, Session
import numpy as np
from src.config import get_config, AppConfig
from src.graph.schema import SCHEMA_CONSTRAINTS, SCHEMA_INDEXES

logger = logging.getLogger(__name__)


@runtime_checkable
class GraphStore(Protocol):
    """Unified contract for graph storage backends (live Neo4j or in-memory)."""

    def is_connected(self) -> bool:
        ...


class Neo4jClient:
    """Manages connections and queries to a real Neo4j graph database."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or get_config()
        self._driver: Optional[Driver] = None
        self._connected: bool = False

    def connect(self) -> bool:
        """Attempt connection to Neo4j instance using credentials in configuration."""
        if not self.config.has_neo4j_credentials:
            self._connected = False
            return False

        try:
            self._driver = GraphDatabase.driver(
                self.config.neo4j_uri,
                auth=(self.config.neo4j_username, self.config.neo4j_password),
            )
            self._driver.verify_connectivity()
            self._connected = True
            logger.info("Successfully connected to Neo4j database at %s", self.config.neo4j_uri)
            return True
        except Exception as e:
            logger.warning("Failed to connect to Neo4j: %s", str(e))
            self._connected = False
            if self._driver:
                try:
                    self._driver.close()
                except Exception:
                    pass
                self._driver = None
            return False

    def is_connected(self) -> bool:
        """Return true if driver is active and verified."""
        if not self._connected or self._driver is None:
            return False
        try:
            self._driver.verify_connectivity()
            return True
        except Exception:
            self._connected = False
            return False

    def close(self):
        """Close Neo4j driver session pool."""
        if self._driver:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None
            self._connected = False

    def init_schema(self) -> Dict[str, Any]:
        """Apply uniqueness constraints and indexes to the Neo4j instance."""
        if not self.is_connected():
            return {"status": "skipped", "message": "Neo4j not connected"}

        results = {"constraints": [], "indexes": []}
        with self._driver.session(database=self.config.neo4j_database) as session:
            for query in SCHEMA_CONSTRAINTS:
                try:
                    session.run(query)
                    results["constraints"].append({"query": query, "status": "success"})
                except Exception as e:
                    results["constraints"].append({"query": query, "status": "error", "error": str(e)})

            for query in SCHEMA_INDEXES:
                try:
                    session.run(query)
                    results["indexes"].append({"query": query, "status": "success"})
                except Exception as e:
                    results["indexes"].append({"query": query, "status": "error", "error": str(e)})

        return {"status": "completed", "details": results}

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute a parameterized Cypher read/write query and return a list of dicts."""
        if not self.is_connected():
            raise ConnectionError("Neo4j client is not connected to a live database.")

        params = parameters or {}
        with self._driver.session(database=self.config.neo4j_database) as session:
            result = session.run(query, params)
            return [record.data() for record in result]

    def execute_write_tx(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> Any:
        """Execute a write transaction with automatic retry support."""
        if not self.is_connected():
            raise ConnectionError("Neo4j client is not connected to a live database.")

        params = parameters or {}

        def _tx_work(tx):
            res = tx.run(query, params)
            return [rec.data() for rec in res]

        with self._driver.session(database=self.config.neo4j_database) as session:
            return session.execute_write(_tx_work)


class InMemoryGraphClient:
    """High-fidelity in-memory graph engine used when Neo4j credentials are not configured.
    Provides deterministic graph operations based on the authentic seed dataset so the MVP
    remains completely functional and inspectable in all environments.
    """

    def __init__(self):
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.relationships: List[Dict[str, Any]] = []
        self._load_seed_data()

    def _load_seed_data(self):
        """Populate the in-memory graph from the authentic seed dataset."""
        try:
            from src.ingestion.seed_data import SEED_PAPERS, INTER_PAPER_RELATIONSHIPS

            for item in SEED_PAPERS:
                p = item["paper"]
                self.nodes[p["id"]] = {"label": "Paper", **p}

                for a in item.get("authors", []):
                    self.nodes[a["id"]] = {"label": "Author", **a}
                    self.relationships.append({
                        "source": p["id"],
                        "target": a["id"],
                        "type": "AUTHORED_BY",
                        "properties": {}
                    })

                for m in item.get("methods", []):
                    self.nodes[m["id"]] = {"label": "Method", **m}
                    self.relationships.append({
                        "source": p["id"],
                        "target": m["id"],
                        "type": "PROPOSES",
                        "properties": {}
                    })

                for c in item.get("concepts", []):
                    self.nodes[c["id"]] = {"label": "Concept", **c}
                    self.relationships.append({
                        "source": p["id"],
                        "target": c["id"],
                        "type": "DISCUSSES",
                        "properties": {}
                    })
                    # Link method to concept
                    for m in item.get("methods", []):
                        self.relationships.append({
                            "source": m["id"],
                            "target": c["id"],
                            "type": "ADDRESSES",
                            "properties": {}
                        })

                for lim in item.get("limitations", []):
                    self.nodes[lim["id"]] = {"label": "Limitation", **lim}
                    for m in item.get("methods", []):
                        self.relationships.append({
                            "source": m["id"],
                            "target": lim["id"],
                            "type": "HAS_LIMITATION",
                            "properties": {}
                        })

                for ev in item.get("evidence", []):
                    self.nodes[ev["id"]] = {"label": "Evidence", **ev}
                    self.relationships.append({
                        "source": p["id"],
                        "target": ev["id"],
                        "type": "CONTAINS",
                        "properties": {}
                    })

                for cl in item.get("claims", []):
                    self.nodes[cl["id"]] = {"label": "Claim", **cl}
                    for ev in item.get("evidence", []):
                        self.relationships.append({
                            "source": cl["id"],
                            "target": ev["id"],
                            "type": "SUPPORTED_BY",
                            "properties": {}
                        })
                    for m in item.get("methods", []):
                        self.relationships.append({
                            "source": cl["id"],
                            "target": m["id"],
                            "type": "ABOUT",
                            "properties": {}
                        })

            for rel in INTER_PAPER_RELATIONSHIPS:
                self.relationships.append({
                    "source": rel["source_paper_id"],
                    "target": rel["target_paper_id"],
                    "type": "RELATED_TO",
                    "properties": {
                        "shared_dimension": rel["shared_dimension"],
                        "description": rel["description"],
                        "verified": rel["verified"]
                    }
                })
        except Exception as e:
            logger.error("Failed to load in-memory seed data: %s", str(e))

    def is_connected(self) -> bool:
        return True

    def get_stats(self) -> Dict[str, int]:
        """Return count breakdown by node label and total relationships."""
        label_counts = {
            "papers": sum(1 for n in self.nodes.values() if n.get("label") == "Paper"),
            "authors": sum(1 for n in self.nodes.values() if n.get("label") == "Author"),
            "concepts": sum(1 for n in self.nodes.values() if n.get("label") == "Concept"),
            "methods": sum(1 for n in self.nodes.values() if n.get("label") == "Method"),
            "limitations": sum(1 for n in self.nodes.values() if n.get("label") == "Limitation"),
            "evidence": sum(1 for n in self.nodes.values() if n.get("label") == "Evidence"),
            "claims": sum(1 for n in self.nodes.values() if n.get("label") == "Claim"),
            "relationships": len(self.relationships),
        }
        return label_counts


    def remove_document_nodes(self, paper_id: str):
        """Remove nodes and relationships scoped strictly to a paper_id."""
        rel_to_keep = []
        nodes_to_remove = set([paper_id])
        for r in self.relationships:
            if r["source"] == paper_id or r["target"] == paper_id:
                if r["target"] != paper_id and self.nodes.get(r["target"], {}).get("label") in ("Method", "Concept", "Limitation", "Evidence", "Author"):
                    nodes_to_remove.add(r["target"])
            else:
                rel_to_keep.append(r)
        
        # Second pass: remove method-attached limitations or addresses
        final_rel = []
        for r in rel_to_keep:
            if r["source"] in nodes_to_remove or r["target"] in nodes_to_remove:
                if self.nodes.get(r["target"], {}).get("label") in ("Limitation", "Concept"):
                    nodes_to_remove.add(r["target"])
            else:
                final_rel.append(r)

        self.relationships = [r for r in final_rel if r["source"] not in nodes_to_remove and r["target"] not in nodes_to_remove]
        for nid in nodes_to_remove:
            self.nodes.pop(nid, None)

        try:
            from src.agent.embedding_cache import get_embedding_cache
            get_embedding_cache().invalidate_document(paper_id)
        except Exception:
            pass

    def search_evidence_vectors(self, query_embedding: List[float], paper_id: Optional[str] = None, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search evidence nodes using cosine similarity against query_embedding.
        Scoped strictly to paper_id if provided.
        """
        results = []
        if not query_embedding:
            return results

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm < 1e-9:
            return results

        for n in self.nodes.values():
            if n.get("label") == "Evidence" and (not paper_id or n.get("paper_id") == paper_id):
                emb = n.get("embedding")
                if emb:
                    e_vec = np.array(emb, dtype=np.float32)
                    e_norm = np.linalg.norm(e_vec)
                    sim = float(np.dot(q_vec, e_vec) / (q_norm * e_norm)) if e_norm > 1e-9 else 0.0
                    results.append({
                        "node": n,
                        "score": sim,
                        "paper_id": n.get("paper_id", ""),
                        "passage": n.get("passage", ""),
                        "section": n.get("section", ""),
                        "page": n.get("page", 1),
                        "chunk_id": n.get("chunk_id", ""),
                    })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def ingest_document(self, item: Dict[str, Any]):
        """Ingest an uploaded paper and its extracted entities into the in-memory graph."""
        p = item["paper"]
        self.nodes[p["id"]] = {"label": "Paper", **p}

        for a in item.get("authors", []):
            if not a.get("name") or a["name"].lower() in ("unknown", "none", "n/a", "lead researcher", "page"):
                continue
            author_id = a.get("id") or f"author:{a['name'].lower().replace(' ', '_')}"
            self.nodes[author_id] = {"label": "Author", "id": author_id, "name": a["name"]}
            self.relationships.append({
                "source": p["id"],
                "target": author_id,
                "type": "AUTHORED_BY",
                "properties": {}
            })

        method_ids = []
        for i, m in enumerate(item.get("methods", [])):
            method_id = m.get("id") or f"method:{p['id'].replace('paper:', '')}_{i+1}"
            self.nodes[method_id] = {"label": "Method", "id": method_id, **m}
            self.relationships.append({
                "source": p["id"],
                "target": method_id,
                "type": "PROPOSES",
                "properties": {}
            })
            method_ids.append(method_id)

        for c in item.get("concepts", []):
            concept_id = c.get("id") or f"concept:{c['canonical_name'].lower().replace(' ', '_')}"
            self.nodes[concept_id] = {"label": "Concept", "id": concept_id, **c}
            self.relationships.append({
                "source": p["id"],
                "target": concept_id,
                "type": "DISCUSSES",
                "properties": {}
            })
            for m_id in method_ids:
                self.relationships.append({
                    "source": m_id,
                    "target": concept_id,
                    "type": "ADDRESSES",
                    "properties": {}
                })

        for i, lim in enumerate(item.get("limitations", [])):
            lim_id = lim.get("id") or f"limitation:{p['id'].replace('paper:', '')}_{i+1}"
            self.nodes[lim_id] = {"label": "Limitation", "id": lim_id, **lim}
            for m_id in method_ids:
                self.relationships.append({
                    "source": m_id,
                    "target": lim_id,
                    "type": "HAS_LIMITATION",
                    "properties": {}
                })

        # Precompute passage embeddings with stable chunk IDs
        raw_evidence = item.get("evidence", [])
        if raw_evidence:
            try:
                from src.agent.embeddings import get_embedding_provider
                emb_prov = get_embedding_provider()
                uncached_cids = []
                uncached_texts = []
                uncached_indices = []

                for idx, ev in enumerate(raw_evidence):
                    ev_id = ev.get("id") or f"evidence:{p['id'].replace('paper:', '')}_{idx+1}"
                    sec = ev.get("section", "")
                    passage = ev.get("passage", "")
                    txt = f"{sec}: {passage}" if sec else passage
                    cid = ev.get("chunk_id") or emb_prov.generate_chunk_id(p["id"], ev_id, txt)
                    ev["chunk_id"] = cid

                    if not ev.get("embedding"):
                        uncached_indices.append(idx)
                        uncached_cids.append(cid)
                        uncached_texts.append(txt)

                if uncached_indices:
                    computed_vecs = emb_prov.embed_batch(uncached_texts, chunk_ids=uncached_cids)
                    for orig_idx, vec in zip(uncached_indices, computed_vecs):
                        raw_evidence[orig_idx]["embedding"] = vec
            except Exception as e:
                logger.warning("Optional embedding precomputation at ingestion skipped: %s", str(e))

        for i, ev in enumerate(raw_evidence):
            ev_id = ev.get("id") or f"evidence:{p['id'].replace('paper:', '')}_{i+1}"
            ev_dict = dict(ev)
            ev_dict["paper_id"] = p["id"]
            self.nodes[ev_id] = {"label": "Evidence", "id": ev_id, **ev_dict}
            self.relationships.append({
                "source": p["id"],
                "target": ev_id,
                "type": "CONTAINS",
                "properties": {}
            })

        evidence_nodes = [self.nodes[e.get("id") or f"evidence:{p['id'].replace('paper:', '')}_{i+1}"] for i, e in enumerate(raw_evidence)]

        # Link Method to Evidence via SUPPORTED_BY
        for m_id in method_ids:
            m_node = self.nodes.get(m_id, {})
            for ev_node in evidence_nodes:
                if ev_node.get("page") == m_node.get("page") or (m_node.get("name") and m_node["name"].lower() in ev_node.get("passage", "").lower()):
                    self.relationships.append({
                        "source": m_id,
                        "target": ev_node["id"],
                        "type": "SUPPORTED_BY",
                        "properties": {}
                    })

        # Link Concept to Evidence via SUPPORTED_BY
        for c in item.get("concepts", []):
            c_id = c.get("id") or f"concept:{c['canonical_name'].lower().replace(' ', '_')}"
            c_node = self.nodes.get(c_id, {})
            for ev_node in evidence_nodes:
                if ev_node.get("page") == c_node.get("page") or (c_node.get("canonical_name") and c_node["canonical_name"].lower() in ev_node.get("passage", "").lower()):
                    self.relationships.append({
                        "source": c_id,
                        "target": ev_node["id"],
                        "type": "SUPPORTED_BY",
                        "properties": {}
                    })

        # Link Limitation to Evidence via SUPPORTED_BY
        for i, lim in enumerate(item.get("limitations", [])):
            lim_id = lim.get("id") or f"limitation:{p['id'].replace('paper:', '')}_{i+1}"
            l_node = self.nodes.get(lim_id, {})
            for ev_node in evidence_nodes:
                if ev_node.get("page") == l_node.get("page") or (l_node.get("category") and l_node["category"].lower() in ev_node.get("passage", "").lower()):
                    self.relationships.append({
                        "source": lim_id,
                        "target": ev_node["id"],
                        "type": "SUPPORTED_BY",
                        "properties": {}
                    })


class GraphService:
    """Unified Graph Service facade.
    Automatically uses real Neo4j if connected and credentials exist;
    falls back cleanly to the in-memory graph driver if credentials are not configured.
    """

    _last_connect_attempt: float = 0.0
    _connect_cooldown_seconds: float = 30.0

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or get_config()
        self.neo4j_client = Neo4jClient(self.config)
        self.in_memory_client = InMemoryGraphClient()
        self._live_neo4j: bool = False
        self._last_connect_attempt = time.time()

        # Attempt connection to live database if configured
        if self.config.has_neo4j_credentials and not self.config.use_mock_fallback:
            self._live_neo4j = self.neo4j_client.connect()

    def is_using_live_neo4j(self) -> bool:
        if not self._live_neo4j or not self.neo4j_client.is_connected():
            now = time.time()
            if (now - self._last_connect_attempt) < self._connect_cooldown_seconds:
                return False
            self._last_connect_attempt = now
            self.config = get_config(reload=True)
            if self.config.has_neo4j_credentials and not self.config.use_mock_fallback:
                self.neo4j_client = Neo4jClient(self.config)
                self._live_neo4j = self.neo4j_client.connect()
        return self._live_neo4j and self.neo4j_client.is_connected()

    def get_connection_status(self) -> Dict[str, Any]:
        """Return connectivity status information for UI/health checks."""
        is_live = self.is_using_live_neo4j()
        return {
            "mode": "Neo4j AuraDB (Live)" if is_live else "Offline Graph Demo",
            "is_live_neo4j": is_live,
            "has_credentials": self.config.has_neo4j_credentials,
            "uri": self.config.neo4j_uri if self.config.has_neo4j_credentials else "N/A",
            "database": self.config.neo4j_database,
            "disclosure": "" if is_live else "Data is held in-memory for this session and not saved to AuraDB.",
        }

    def inspect_graph_schema(self) -> Dict[str, Any]:
        """Run read-only Cypher queries to inspect node labels, relationship types, and counts.
        Does NOT modify or seed any data.
        """
        if not self.is_using_live_neo4j():
            return {
                "is_live_neo4j": False,
                "message": "Neo4j AuraDB is not currently connected.",
                "labels": [],
                "relationship_types": [],
                "node_count": 0,
                "relationship_count": 0,
            }

        try:
            node_count_res = self.neo4j_client.execute_query("MATCH (n) RETURN count(n) AS total_nodes")
            node_count = node_count_res[0]["total_nodes"] if node_count_res else 0

            rel_count_res = self.neo4j_client.execute_query("MATCH ()-[r]->() RETURN count(r) AS total_relationships")
            rel_count = rel_count_res[0]["total_relationships"] if rel_count_res else 0

            labels_res = self.neo4j_client.execute_query("CALL db.labels() YIELD label RETURN label ORDER BY label")
            labels = [r["label"] for r in labels_res] if labels_res else []

            rel_types_res = self.neo4j_client.execute_query(
                "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType ORDER BY relationshipType"
            )
            rel_types = [r["relationshipType"] for r in rel_types_res] if rel_types_res else []

            return {
                "is_live_neo4j": True,
                "node_count": node_count,
                "relationship_count": rel_count,
                "labels": labels,
                "relationship_types": rel_types,
            }
        except Exception as e:
            logger.error("Failed to inspect Neo4j schema: %s", str(e))
            return {
                "is_live_neo4j": True,
                "error": str(e),
                "node_count": 0,
                "relationship_count": 0,
            }

    def init_schema(self) -> Dict[str, Any]:
        if self.is_using_live_neo4j():
            return self.neo4j_client.init_schema()
        return {"status": "completed", "mode": "in-memory"}

    def repair_document_graph(self, paper_id: str, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """Safely clean up existing extracted nodes strictly scoped to paper_id
        and re-ingest fresh factual entities, preserving database integrity.
        """
        if self.is_using_live_neo4j():
            try:
                cleanup_query = """
                MATCH (p:Paper {id: $paper_id})
                OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
                OPTIONAL MATCH (m)-[:HAS_LIMITATION]->(l:Limitation)
                OPTIONAL MATCH (p)-[:CONTAINS]->(e:Evidence)
                OPTIONAL MATCH (p)-[:DISCUSSES]->(c:Concept)
                OPTIONAL MATCH (p)-[:AUTHORED_BY]->(a:Author)
                DETACH DELETE m, l, e, c, a
                """
                self.neo4j_client.execute_query(cleanup_query, {"paper_id": paper_id})
                logger.info("Cleaned up scoped nodes for %s in live Neo4j.", paper_id)
            except Exception as e:
                logger.error("Failed to clean up scoped nodes in Neo4j for %s: %s", paper_id, str(e))

        self.in_memory_client.remove_document_nodes(paper_id)
        return self.ingest_document(doc_data)

    def remove_document(self, paper_id: str):
        """Remove an uploaded document and its scoped entities from live Neo4j and in-memory engine."""
        if self.is_using_live_neo4j():
            try:
                cleanup_query = """
                MATCH (p:Paper {id: $paper_id})
                OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
                OPTIONAL MATCH (m)-[:HAS_LIMITATION]->(l:Limitation)
                OPTIONAL MATCH (p)-[:CONTAINS]->(e:Evidence)
                OPTIONAL MATCH (p)-[:DISCUSSES]->(c:Concept)
                OPTIONAL MATCH (p)-[:AUTHORED_BY]->(a:Author)
                DETACH DELETE p, m, l, e, c, a
                """
                self.neo4j_client.execute_query(cleanup_query, {"paper_id": paper_id})
            except Exception as e:
                logger.error("Failed to remove paper %s in live Neo4j: %s", paper_id, str(e))

        self.in_memory_client.remove_document_nodes(paper_id)

    def ingest_document(self, doc_data: Dict[str, Any]) -> Dict[str, Any]:
        """Ingest document into Neo4j AuraDB if connected, or In-Memory graph engine."""
        p = doc_data["paper"]
        paper_id = p["id"]

        if self.is_using_live_neo4j():
            try:
                cypher_merge_paper = """
                MERGE (p:Paper {id: $id})
                SET p.title = $title,
                    p.publication_year = $publication_year,
                    p.url = $url,
                    p.abstract_summary = $abstract_summary
                RETURN p.id
                """
                self.neo4j_client.execute_query(cypher_merge_paper, {
                    "id": p["id"],
                    "title": p.get("title", ""),
                    "publication_year": p.get("publication_year", 2024),
                    "url": p.get("url", "Uploaded Document"),
                    "abstract_summary": p.get("abstract_summary", ""),
                })

                for a in doc_data.get("authors", []):
                    if not a.get("name") or a["name"].lower() in ("unknown", "none", "n/a", "lead researcher", "page"):
                        continue
                    author_id = a.get("id") or f"author:{a['name'].lower().replace(' ', '_')}"
                    cypher_author = """
                    MERGE (a:Author {id: $id})
                    SET a.name = $name
                    WITH a
                    MATCH (p:Paper {id: $paper_id})
                    MERGE (p)-[:AUTHORED_BY]->(a)
                    """
                    self.neo4j_client.execute_query(cypher_author, {
                        "id": author_id, "name": a["name"], "paper_id": paper_id
                    })

                primary_method_id = None
                for i, m in enumerate(doc_data.get("methods", [])):
                    m_id = m.get("id") or f"method:{paper_id.replace('paper:', '')}_{i+1}"
                    if not primary_method_id:
                        primary_method_id = m_id
                    cypher_method = """
                    MERGE (m:Method {id: $id})
                    SET m.name = $name,
                        m.description = $description,
                        m.paper_id = $paper_id,
                        m.passage = $passage,
                        m.page = $page,
                        m.evidence_status = $evidence_status
                    WITH m
                    MATCH (p:Paper {id: $paper_id})
                    MERGE (p)-[:PROPOSES]->(m)
                    """
                    self.neo4j_client.execute_query(cypher_method, {
                        "id": m_id,
                        "name": m["name"],
                        "description": m.get("description", ""),
                        "paper_id": paper_id,
                        "passage": m.get("passage", ""),
                        "page": m.get("page", 1),
                        "evidence_status": m.get("evidence_status", "verified")
                    })

                for c in doc_data.get("concepts", []):
                    c_id = c.get("id") or f"concept:{c['canonical_name'].lower().replace(' ', '_')}"
                    cypher_concept = """
                    MERGE (c:Concept {id: $id})
                    SET c.canonical_name = $canonical_name,
                        c.description = $description,
                        c.paper_id = $paper_id,
                        c.passage = $passage,
                        c.page = $page,
                        c.evidence_status = $evidence_status
                    WITH c
                    MATCH (p:Paper {id: $paper_id})
                    MERGE (p)-[:DISCUSSES]->(c)
                    """
                    self.neo4j_client.execute_query(cypher_concept, {
                        "id": c_id,
                        "canonical_name": c["canonical_name"],
                        "description": c.get("description", ""),
                        "paper_id": paper_id,
                        "passage": c.get("passage", ""),
                        "page": c.get("page", 1),
                        "evidence_status": c.get("evidence_status", "verified")
                    })
                    if primary_method_id:
                        cypher_address = """
                        MATCH (m:Method {id: $method_id})
                        MATCH (c:Concept {id: $concept_id})
                        MERGE (m)-[:ADDRESSES]->(c)
                        """
                        self.neo4j_client.execute_query(cypher_address, {
                            "method_id": primary_method_id, "concept_id": c_id
                        })

                # Only persist limitations if explicitly extracted
                for i, lim in enumerate(doc_data.get("limitations", [])):
                    lim_id = lim.get("id") or f"limitation:{paper_id.replace('paper:', '')}_{i+1}"
                    if primary_method_id:
                        cypher_lim = """
                        MERGE (l:Limitation {id: $id})
                        SET l.description = $description,
                            l.category = $category,
                            l.paper_id = $paper_id,
                            l.passage = $passage,
                            l.page = $page,
                            l.evidence_status = $evidence_status
                        WITH l
                        MATCH (m:Method {id: $method_id})
                        MERGE (m)-[:HAS_LIMITATION]->(l)
                        """
                        self.neo4j_client.execute_query(cypher_lim, {
                            "id": lim_id,
                            "description": lim["description"],
                            "category": lim.get("category", "Documented Limitation"),
                            "method_id": primary_method_id,
                            "paper_id": paper_id,
                            "passage": lim.get("passage", ""),
                            "page": lim.get("page", 1),
                            "evidence_status": lim.get("evidence_status", "verified")
                        })

                for ev in doc_data.get("evidence", []):
                    cypher_ev = """
                    MERGE (e:Evidence {id: $id})
                    SET e.paper_id = $paper_id,
                        e.section = $section,
                        e.page = $page,
                        e.passage = $passage,
                        e.source_url = $source_url,
                        e.evidence_status = $evidence_status
                    WITH e
                    MATCH (p:Paper {id: $paper_id})
                    MERGE (p)-[:CONTAINS]->(e)
                    """
                    self.neo4j_client.execute_query(cypher_ev, {
                        "id": ev["id"],
                        "paper_id": paper_id,
                        "section": ev.get("section", "Passage"),
                        "page": ev.get("page", 1),
                        "passage": ev.get("passage", ""),
                        "source_url": ev.get("source_url", "Uploaded Document"),
                        "evidence_status": ev.get("evidence_status", "verified")
                    })

                # Establish queryable SUPPORTED_BY relationships scoped strictly to this document
                cypher_link_supported = """
                MATCH (p:Paper {id: $paper_id})
                OPTIONAL MATCH (p)-[:PROPOSES]->(m:Method)
                OPTIONAL MATCH (p)-[:DISCUSSES]->(c:Concept)
                OPTIONAL MATCH (m)-[:HAS_LIMITATION]->(l:Limitation)
                OPTIONAL MATCH (p)-[:CONTAINS]->(e:Evidence)
                WITH m, c, l, e
                FOREACH (_ IN CASE WHEN m IS NOT NULL AND e IS NOT NULL AND (m.page = e.page OR toLower(e.passage) CONTAINS toLower(m.name) OR toLower(e.section) CONTAINS toLower(m.name)) THEN [1] ELSE [] END |
                    MERGE (m)-[:SUPPORTED_BY]->(e)
                )
                FOREACH (_ IN CASE WHEN c IS NOT NULL AND e IS NOT NULL AND (c.page = e.page OR toLower(e.passage) CONTAINS toLower(c.canonical_name) OR toLower(e.section) CONTAINS toLower(c.canonical_name)) THEN [1] ELSE [] END |
                    MERGE (c)-[:SUPPORTED_BY]->(e)
                )
                FOREACH (_ IN CASE WHEN l IS NOT NULL AND e IS NOT NULL AND (l.page = e.page OR toLower(e.passage) CONTAINS toLower(l.category)) THEN [1] ELSE [] END |
                    MERGE (l)-[:SUPPORTED_BY]->(e)
                )
                """
                self.neo4j_client.execute_query(cypher_link_supported, {"paper_id": paper_id})

                self.in_memory_client.ingest_document(doc_data)
                return {
                    "status": "success",
                    "mode": "Neo4j AuraDB (Live)",
                    "is_live_neo4j": True,
                    "paper_id": paper_id,
                    "message": "Successfully ingested into live Neo4j AuraDB."
                }
            except Exception as e:
                logger.error("Live Neo4j ingestion failed: %s", str(e))
                self.in_memory_client.ingest_document(doc_data)
                return {
                    "status": "fallback",
                    "mode": "Offline Graph Demo",
                    "is_live_neo4j": False,
                    "paper_id": paper_id,
                    "message": f"AuraDB write failed ({str(e)}). Stored in Offline Graph Demo (in-memory for current session)."
                }

        self.in_memory_client.ingest_document(doc_data)
        return {
            "status": "success",
            "mode": "Offline Graph Demo",
            "is_live_neo4j": False,
            "paper_id": paper_id,
            "message": "Stored in Offline Graph Demo (data kept in-memory for this session; not saved to AuraDB)."
        }

    def run_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Run Cypher query if connected to live Neo4j."""
        if self.is_using_live_neo4j():
            return self.neo4j_client.execute_query(query, parameters)
        raise NotImplementedError("Arbitrary Cypher query execution requires a live Neo4j connection.")

    @property
    def active_store(self) -> GraphStore:
        """Return the currently active polymorphic GraphStore backend."""
        return self.neo4j_client if self.is_using_live_neo4j() else self.in_memory_client

    def search_evidence_vectors(self, query_embedding: List[float], paper_id: Optional[str] = None, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search evidence vectors scoped strictly to paper_id.
        In this local implementation phase, vector search executes over in-memory evidence
        nodes to preserve live AuraDB state non-destructively until index creation is approved.
        """
        return self.in_memory_client.search_evidence_vectors(query_embedding, paper_id, top_k)



# Singleton instance
_graph_service: Optional[GraphService] = None


def get_graph_service() -> GraphService:
    """Return singleton GraphService instance."""
    global _graph_service
    if _graph_service is None:
        _graph_service = GraphService()
    return _graph_service
