"""Idempotent Neo4j Knowledge Graph Seeder for ResearchGraph AI.
Populates the Neo4j database with 5 authentic seminal AI Agent Memory papers,
their authors, concepts, methods, limitations, evidence excerpts, and claims.
Can be run via CLI: python -m src.ingestion.seed
"""

import sys
import logging
from typing import Dict, Any
from src.config import get_config
from src.graph.client import get_graph_service
from src.ingestion.seed_data import SEED_PAPERS, INTER_PAPER_RELATIONSHIPS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def seed_database(force_refresh: bool = False) -> Dict[str, Any]:
    """Idempotently seed the knowledge graph using MERGE Cypher statements.
    Ensures safe repeated runs without creating duplicate nodes or edges.
    """
    service = get_graph_service()
    config = get_config()

    if not service.is_using_live_neo4j():
        logger.info(
            "Live Neo4j instance not connected. In-memory graph engine is ready with 5 authentic papers."
        )
        stats = service.in_memory_client.get_stats()
        return {
            "status": "success",
            "mode": "in_memory",
            "message": "In-memory graph initialized with authentic seed dataset.",
            "stats": stats,
        }

    logger.info("Starting idempotent seeding on live Neo4j database: %s", config.neo4j_uri)
    client = service.neo4j_client

    # 1. Initialize constraints and indexes
    schema_res = client.init_schema()
    logger.info("Schema constraints applied: %s", schema_res.get("status"))

    total_inserted = {
        "papers": 0,
        "authors": 0,
        "methods": 0,
        "concepts": 0,
        "limitations": 0,
        "evidence": 0,
        "claims": 0,
        "relationships": 0,
    }

    # Cypher MERGE queries for idempotent node and edge creation
    cypher_merge_paper = """
    MERGE (p:Paper {id: $id})
    SET p.title = $title,
        p.publication_year = $publication_year,
        p.url = $url,
        p.doi = $doi,
        p.abstract_summary = $abstract_summary
    RETURN p.id
    """

    cypher_merge_author = """
    MERGE (a:Author {id: $id})
    SET a.name = $name
    WITH a
    MATCH (p:Paper {id: $paper_id})
    MERGE (p)-[:AUTHORED_BY]->(a)
    """

    cypher_merge_method = """
    MERGE (m:Method {id: $id})
    SET m.name = $name,
        m.description = $description
    WITH m
    MATCH (p:Paper {id: $paper_id})
    MERGE (p)-[:PROPOSES]->(m)
    """

    cypher_merge_concept = """
    MERGE (c:Concept {id: $id})
    SET c.canonical_name = $canonical_name,
        c.description = $description
    WITH c
    MATCH (p:Paper {id: $paper_id})
    MERGE (p)-[:DISCUSSES]->(c)
    WITH c
    MATCH (m:Method {id: $method_id})
    MERGE (m)-[:ADDRESSES]->(c)
    """

    cypher_merge_limitation = """
    MERGE (l:Limitation {id: $id})
    SET l.description = $description,
        l.category = $category
    WITH l
    MATCH (m:Method {id: $method_id})
    MERGE (m)-[:HAS_LIMITATION]->(l)
    """

    cypher_merge_evidence = """
    MERGE (e:Evidence {id: $id})
    SET e.paper_id = $paper_id,
        e.section = $section,
        e.passage = $passage,
        e.source_url = $source_url,
        e.provenance_type = $provenance_type
    WITH e
    MATCH (p:Paper {id: $paper_id})
    MERGE (p)-[:CONTAINS]->(e)
    """

    cypher_merge_claim = """
    MERGE (cl:Claim {id: $id})
    SET cl.statement = $statement,
        cl.verification_status = $verification_status
    WITH cl
    MATCH (e:Evidence {id: $evidence_id})
    MERGE (cl)-[:SUPPORTED_BY]->(e)
    WITH cl
    MATCH (m:Method {id: $method_id})
    MERGE (cl)-[:ABOUT]->(m)
    """

    cypher_merge_inter_paper = """
    MATCH (p1:Paper {id: $source_id})
    MATCH (p2:Paper {id: $target_id})
    MERGE (p1)-[r:RELATED_TO]->(p2)
    SET r.shared_dimension = $dimension,
        r.description = $description,
        r.verified = $verified
    """

    # Execute ingestion per paper
    for item in SEED_PAPERS:
        p = item["paper"]
        client.execute_query(cypher_merge_paper, p)
        total_inserted["papers"] += 1

        for a in item.get("authors", []):
            client.execute_query(cypher_merge_author, {**a, "paper_id": p["id"]})
            total_inserted["authors"] += 1
            total_inserted["relationships"] += 1

        primary_method_id = None
        for m in item.get("methods", []):
            client.execute_query(cypher_merge_method, {**m, "paper_id": p["id"]})
            total_inserted["methods"] += 1
            total_inserted["relationships"] += 1
            primary_method_id = m["id"]

        for c in item.get("concepts", []):
            client.execute_query(cypher_merge_concept, {
                **c,
                "paper_id": p["id"],
                "method_id": primary_method_id
            })
            total_inserted["concepts"] += 1
            total_inserted["relationships"] += 2  # DISCUSSES + ADDRESSES

        for lim in item.get("limitations", []):
            client.execute_query(cypher_merge_limitation, {
                **lim,
                "method_id": primary_method_id
            })
            total_inserted["limitations"] += 1
            total_inserted["relationships"] += 1

        primary_evidence_id = None
        for ev in item.get("evidence", []):
            client.execute_query(cypher_merge_evidence, ev)
            total_inserted["evidence"] += 1
            total_inserted["relationships"] += 1
            primary_evidence_id = ev["id"]

        for cl in item.get("claims", []):
            client.execute_query(cypher_merge_claim, {
                **cl,
                "evidence_id": primary_evidence_id,
                "method_id": primary_method_id
            })
            total_inserted["claims"] += 1
            total_inserted["relationships"] += 2

    # Ingest verified inter-paper relationships
    for rel in INTER_PAPER_RELATIONSHIPS:
        client.execute_query(cypher_merge_inter_paper, {
            "source_id": rel["source_paper_id"],
            "target_id": rel["target_paper_id"],
            "dimension": rel["shared_dimension"],
            "description": rel["description"],
            "verified": rel["verified"]
        })
        total_inserted["relationships"] += 1

    logger.info("Idempotent seeding completed successfully: %s", total_inserted)
    return {
        "status": "success",
        "mode": "neo4j_live",
        "message": "Neo4j database successfully seeded with 5 research publications.",
        "stats": total_inserted,
    }


if __name__ == "__main__":
    result = seed_database()
    print(f"Seed execution finished: {result['status']} ({result['mode']})")
    print(f"Stats: {result.get('stats')}")
