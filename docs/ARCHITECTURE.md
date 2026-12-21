# System Architecture & Graph Traversal Specification

## 1. Knowledge Graph Schema Design

The ResearchGraph AI schema is designed for multi-hop scientific reasoning and strict evidence provenance.

### Node Entities
- `Paper`: Represents the publication (`id`, `title`, `publication_year`, `url`, `doi`, `abstract_summary`).
- `Author`: Individual researchers (`id`, `name`).
- `Concept`: Scientific idea or technical construct (`id`, `canonical_name`, `description`).
- `Method`: Proposed algorithm, framework, or architecture (`id`, `name`, `description`).
- `Limitation`: Documented failure modes, computational boundaries, or evaluation constraints (`id`, `description`, `category`).
- `Evidence`: Verifiable text passage extracted directly from the paper (`id`, `paper_id`, `section`, `passage`, `source_url`, `provenance_type`).
- `Claim`: Specific scientific hypothesis or assertion (`id`, `statement`, `verification_status`).

### Relationship Types
```mermaid
graph TD
    Paper -->|AUTHORED_BY| Author
    Paper -->|PROPOSES| Method
    Paper -->|DISCUSSES| Concept
    Method -->|ADDRESSES| Concept
    Method -->|HAS_LIMITATION| Limitation
    Paper -->|CONTAINS| Evidence
    Claim -->|SUPPORTED_BY| Evidence
    Claim -->|ABOUT| Method
    Paper -->|RELATED_TO| Paper
```

---

## 2. Uniqueness Constraints & Performance Indexes
Idempotency and query latency are guaranteed via Neo4j schema definitions:
```cypher
CREATE CONSTRAINT paper_id_uniq IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE;
CREATE CONSTRAINT author_id_uniq IF NOT EXISTS FOR (a:Author) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT concept_id_uniq IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT method_id_uniq IF NOT EXISTS FOR (m:Method) REQUIRE m.id IS UNIQUE;
CREATE CONSTRAINT limitation_id_uniq IF NOT EXISTS FOR (l:Limitation) REQUIRE l.id IS UNIQUE;
CREATE CONSTRAINT evidence_id_uniq IF NOT EXISTS FOR (e:Evidence) REQUIRE e.id IS UNIQUE;
CREATE CONSTRAINT claim_id_uniq IF NOT EXISTS FOR (cl:Claim) REQUIRE cl.id IS UNIQUE;

CREATE INDEX paper_title_idx IF NOT EXISTS FOR (p:Paper) ON (p.title);
CREATE INDEX concept_name_idx IF NOT EXISTS FOR (c:Concept) ON (c.canonical_name);
CREATE INDEX method_name_idx IF NOT EXISTS FOR (m:Method) ON (m.name);
```

---

## 3. Explainable Multi-Hop Graph Traversal

When a user asks:
> *"How do MemGPT and Generative Agents approach memory differently?"*

The retrieval engine does not perform standard cosine text chunk matching. Instead, it performs the following parameterized multi-hop traversals:

1. **Methodology & Concept Retrieval:**
   ```cypher
   MATCH (p:Paper)-[:PROPOSES]->(m:Method)-[:ADDRESSES]->(c:Concept)
   WHERE p.id IN ['paper:2304.03442', 'paper:2310.08560']
   RETURN p.title, m.name, c.canonical_name
   ```
2. **Limitation Extraction:**
   ```cypher
   MATCH (p:Paper)-[:PROPOSES]->(m:Method)-[:HAS_LIMITATION]->(l:Limitation)
   WHERE p.id IN ['paper:2304.03442', 'paper:2310.08560']
   RETURN m.name, l.category, l.description
   ```
3. **Evidence Anchoring:**
   ```cypher
   MATCH (p:Paper)-[:CONTAINS]->(e:Evidence)
   WHERE p.id IN ['paper:2304.03442', 'paper:2310.08560']
   RETURN p.title, e.section, e.passage, e.source_url
   ```

The orchestrator combines these results into concrete paths displayed in the UI:
`Paper (Generative Agents) ──[:PROPOSES]──> Method (Memory Stream) ──[:HAS_LIMITATION]──> Limitation (Linear growth causes context pressure...)`
and passes them to Gemini for grounded synthesis.
