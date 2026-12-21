"""Schema definitions, Pydantic validation models, and Cypher constraints for ResearchGraph AI.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


# -------------------------------------------------------------
# Pydantic Models for Entities
# -------------------------------------------------------------

class AuthorNode(BaseModel):
    id: str = Field(description="Unique author ID, e.g., author:joon_sung_park")
    name: str = Field(description="Author's full canonical name")


class ConceptNode(BaseModel):
    id: str = Field(description="Unique concept ID, e.g., concept:episodic_memory")
    canonical_name: str = Field(description="Display name of the research concept")
    description: str = Field(description="Precise technical definition of the concept")


class MethodNode(BaseModel):
    id: str = Field(description="Unique method ID, e.g., method:generative_agent_architecture")
    name: str = Field(description="Name of the proposed research methodology")
    description: str = Field(description="Description of the mechanism and algorithmic approach")


class LimitationNode(BaseModel):
    id: str = Field(description="Unique limitation ID, e.g., limitation:memory_stream_scalability")
    description: str = Field(description="Specific limitation documented in the source publication")
    category: str = Field(
        description="Category such as Scalability, Reliability, Computational Cost, Latency"
    )


class EvidenceNode(BaseModel):
    id: str = Field(description="Unique evidence ID, e.g., evidence:ga_sec3_reflection")
    paper_id: str = Field(description="Associated paper ID")
    section: str = Field(description="Section heading or passage anchor")
    passage: str = Field(description="Authentic extracted excerpt or synthesis from paper")
    source_url: str = Field(description="Canonical arXiv or publisher URL")
    provenance_type: Literal["abstract", "full_text", "author_notes", "table", "figure"] = Field(
        default="full_text"
    )
    chunk_id: Optional[str] = Field(default=None, description="Stable idempotent chunk ID")
    embedding: Optional[List[float]] = Field(default=None, description="384-d normalized semantic embedding vector")
    embedding_model: Optional[str] = Field(default=None, description="Model name that generated embedding")
    embedding_dim: Optional[int] = Field(default=None, description="Vector dimension")


class ClaimNode(BaseModel):
    id: str = Field(description="Unique claim ID, e.g., claim:ga_reflection_reduces_hallucination")
    statement: str = Field(description="Specific scientific or empirical claim made")
    verification_status: Literal["verified", "inferred", "disputed"] = Field(
        default="verified"
    )


class PaperNode(BaseModel):
    id: str = Field(description="Unique paper ID, e.g., paper:2304.03442")
    title: str = Field(description="Full research paper title")
    publication_year: int = Field(description="Year of publication")
    url: str = Field(description="Canonical paper URL")
    doi: Optional[str] = Field(default=None, description="Digital Object Identifier if available")
    abstract_summary: str = Field(description="Accurate abstract summary")


# -------------------------------------------------------------
# Graph Relationship Models
# -------------------------------------------------------------

class PaperRelationship(BaseModel):
    source_paper_id: str
    target_paper_id: str
    relationship_type: str = "RELATED_TO"
    shared_dimension: str
    verified: bool = True
    description: str


# -------------------------------------------------------------
# Cypher Schema Constraints & Indexes
# -------------------------------------------------------------

SCHEMA_CONSTRAINTS = [
    # Neo4j 5+ syntax
    "CREATE CONSTRAINT paper_id_uniq IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT author_id_uniq IF NOT EXISTS FOR (a:Author) REQUIRE a.id IS UNIQUE",
    "CREATE CONSTRAINT concept_id_uniq IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT method_id_uniq IF NOT EXISTS FOR (m:Method) REQUIRE m.id IS UNIQUE",
    "CREATE CONSTRAINT limitation_id_uniq IF NOT EXISTS FOR (l:Limitation) REQUIRE l.id IS UNIQUE",
    "CREATE CONSTRAINT evidence_id_uniq IF NOT EXISTS FOR (e:Evidence) REQUIRE e.id IS UNIQUE",
    "CREATE CONSTRAINT claim_id_uniq IF NOT EXISTS FOR (cl:Claim) REQUIRE cl.id IS UNIQUE",
]

SCHEMA_INDEXES = [
    "CREATE INDEX paper_title_idx IF NOT EXISTS FOR (p:Paper) ON (p.title)",
    "CREATE INDEX concept_name_idx IF NOT EXISTS FOR (c:Concept) ON (c.canonical_name)",
    "CREATE INDEX method_name_idx IF NOT EXISTS FOR (m:Method) ON (m.name)",
]

# Neo4j 5.27+ Vector Index specification (Cosine similarity, 384 dimensions)
VECTOR_INDEX_NAME = "evidence_embeddings"
SCHEMA_VECTOR_INDEX = (
    "CREATE VECTOR INDEX evidence_embeddings IF NOT EXISTS "
    "FOR (e:Evidence) ON (e.embedding) "
    "OPTIONS {indexConfig: { "
    "`vector.dimensions`: 384, "
    "`vector.similarity_function`: 'cosine' "
    "}}"
)

