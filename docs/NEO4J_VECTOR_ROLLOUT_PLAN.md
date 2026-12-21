# ResearchGraph AI — Neo4j AuraDB Vector Rollout Plan

> **STATUS:** DRY-RUN READY — PENDING USER APPROVAL  
> **AuraDB Instance:** `62661f60` (Neo4j Kernel 5.27-aura, Enterprise)  
> **Execution Constraint:** Zero mutation or deletion of existing graph nodes until explicitly approved.

---

## 1. Verified Instance Capabilities

A read-only capability audit of the live Neo4j AuraDB instance `62661f60` confirmed the following:
- **Neo4j Kernel:** `5.27-aura` (Enterprise Edition)
- **Cypher Runtime:** `5` / `25`
- **Supported Vector Procedures:**
  - `db.index.vector.queryNodes`
  - `db.index.vector.queryRelationships`
  - `genai.vector.encodeBatch`
- **Supported Vector Functions:**
  - `vector.similarity.cosine`
  - `vector.similarity.euclidean`
  - `vector_dimension_count`
  - `vector_distance`
  - `vector_norm`
- **Existing Production Graph State:**
  - **267 Nodes**, **703 Relationships** across all historical papers.
  - Zero existing vector indexes (currently only 3 Range indexes and 2 Lookup indexes).

---

## 2. Vector Index Specification

The vector index will be created on the `embedding` property of `Evidence` nodes using cosine similarity:

```cypher
CREATE VECTOR INDEX evidence_embeddings IF NOT EXISTS
FOR (e:Evidence)
ON (e.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 384,
  `vector.similarity_function`: 'cosine'
}};
```

### Parameter Specification
- **Index Name:** `evidence_embeddings`
- **Target Node Label:** `Evidence`
- **Target Property:** `e.embedding`
- **Dimension:** `384` (Matches `local-scibert-projector-384`, `BAAI/bge-small-en-v1.5`, and `all-MiniLM-L6-v2`)
- **Metric:** `cosine`
- **Index Type:** Hierarchical Navigable Small World (HNSW)

---

## 3. Document-Scoped Backfill Strategy

To ensure zero risk of cross-document contamination or transaction timeouts, backfilling will execute strictly per `paper_id` in small batches ($\le 50$ passages per transaction).

### Step 1: Pre-flight Audit (Read-Only)
```cypher
MATCH (p:Paper {id: $paper_id})-[:CONTAINS]->(e:Evidence)
RETURN p.title AS title,
       count(e) AS total_evidence,
       count(e.embedding) AS embedded_evidence,
       count(e) - count(e.embedding) AS pending_backfill;
```

### Step 2: Idempotent Batch Update
```cypher
UNWIND $batch AS item
MATCH (e:Evidence {id: item.evidence_id, paper_id: $paper_id})
SET e.embedding = item.embedding,
    e.embedding_model = item.embedding_model,
    e.embedding_dim = item.embedding_dim,
    e.chunk_id = item.chunk_id
RETURN count(e) AS updated_count;
```

---

## 4. Vector Query Procedure

Once indexed, hybrid retrieval will query Neo4j vector search with document isolation:

```cypher
CALL db.index.vector.queryNodes('evidence_embeddings', $top_k, $query_embedding)
YIELD node, score
WHERE node.paper_id = $paper_id
RETURN node.id AS evidence_id,
       node.section AS section,
       node.page AS page,
       node.passage AS passage,
       node.source_url AS source_url,
       score AS semantic_score
ORDER BY score DESC;
```

---

## 5. Rollback and Disaster Recovery Plan

If index creation or backfill encounters unexpected errors:

### Immediate Index Removal
```cypher
DROP INDEX evidence_embeddings IF EXISTS;
```

### Clean Vector Property Reset (Document-Scoped)
```cypher
MATCH (p:Paper {id: $paper_id})-[:CONTAINS]->(e:Evidence)
REMOVE e.embedding, e.embedding_model, e.embedding_dim, e.chunk_id;
```

*Note: Existing paper nodes, method nodes, author nodes, and lexical relationships remain completely untouched.*

---

## 6. Pre-Rollout Approval Checklist

- [x] Local embedding provider implemented and verified (`DeterministicSemanticProjector`, 384-d, L2 normalized).
- [x] In-memory vector search operational and verified in regression suite.
- [x] Hybrid fusion (`0.45 * S_sem + 0.45 * S_lex + 0.10 * S_graph`) implemented in `orchestrator.py`.
- [x] Zero mutations performed on live AuraDB in this execution.
- [ ] **Awaiting User Consent:** Confirm authorization before running `CREATE VECTOR INDEX evidence_embeddings` and backfilling embeddings to live AuraDB instance `62661f60`.
