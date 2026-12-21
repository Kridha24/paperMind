# ResearchGraph AI — Technical Documentation

> **Upload-first, document-grounded GraphRAG research assistant** powered by **Neo4j**, **PyMuPDF**, **Local/Cloud Embeddings**, and **Ollama / Google Gemini**.

---

## 1. Overview

ResearchGraph AI transforms uploaded scientific PDFs into a structured **Knowledge Graph** and answers research questions strictly from verified document evidence. Unlike naive vector RAG—which splits text into flat chunks and risks hallucinating relationships or citations—ResearchGraph AI preserves structural links between papers, authors, methods, concepts, limitations, claims, and page-anchored evidence passages.

### Key Guarantees
- **Document Namespace Isolation:** Queries scoped to an active paper never leak evidence or claims from other papers.
- **Zero-Hallucination Guardrails:** Every synthesized claim is checked against cited evidence passages; unsupported or out-of-scope questions trigger safe refusal or honest-absence reporting.
- **Offline-Ready Dual Backends:** Runs seamlessly with live **Neo4j AuraDB + Gemini / Ollama**, or automatically falls back to an **in-memory graph engine**, **deterministic hash embeddings**, and **deterministic grounded synthesis**.

---

## 2. System Architecture

```mermaid
flowchart TD
    UI["Streamlit Studio UI (app.py)"] --> SM["SessionManager (src/agent/session_manager.py)"]
    UI --> ING["Ingestion Pipeline"]
    UI --> ORCH["ResearchAgentOrchestrator (src/agent/orchestrator.py)"]
    UI --> VIZ["Plotly + NetworkX Graph Viz (src/ui/graph_viz.py)"]

    subgraph ING_PIPE["1. Document Ingestion"]
        PDF["PDFParser (PyMuPDF geometric column sort)"] --> EXT["ResearchEntityExtractor (Gemini / Heuristic)"]
        EXT --> EMB["EmbeddingProvider + EmbeddingCache"]
    end

    ING --> ING_PIPE
    ING_PIPE --> GS["GraphService (src/graph/client.py)"]
    GS --> NEO["Neo4jClient (Live AuraDB)"]
    GS --> MEM["InMemoryGraphClient (Seeded Fallback)"]

    subgraph RAG_PIPE["2. Retrieval, Synthesis & Verification"]
        TOOLS["ResearchTools (search, compare, related, evidence)"] --> HYB["Adaptive Hybrid Scoring (Lexical + Synonyms + Vector)"]
        HYB --> CTX["ContextBuilder (Sanitize, Deduplicate, Isolate)"]
        CTX --> SYN["GroundedSynthesizer (Ollama / Gemini / Deterministic)"]
        SYN --> VER["ClaimVerifier (Structural, Polarity, Numerical, Overlap)"]
    end

    ORCH --> RAG_PIPE
    TOOLS --> GS
```

---

## 3. Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `app.py` | Main Streamlit application and multi-view workspace (`Overview`, `Upload & Library`, `Research Assistant`, `Knowledge Graph`, `Evidence Explorer`, `Compare Papers`, `History`, `Settings & Diagnostics`). |
| `src/config.py` | Pydantic `AppConfig` loading Neo4j, Gemini, Ollama, and `ANSWER_ENGINE` settings from `.env`. |
| `src/graph/schema.py` | Pydantic entity/relationship models, Neo4j uniqueness constraints, B-tree indexes, and 384-d cosine vector index definition. |
| `src/graph/client.py` | `Neo4jClient`, `InMemoryGraphClient`, and unified `GraphService` with `get_graph_service()`. |
| `src/graph/queries.py` | Parameterized Cypher templates and dual-execution `QueryManager`. |
| `src/ingestion/pdf_parser.py` | PyMuPDF (`fitz`) parser with multi-column geometric reading-order sorting and scanned-PDF detection. |
| `src/ingestion/extractor.py` | Schema-constrained entity & page-anchored evidence extractor (Gemini + deterministic heuristic fallback). |
| `src/ingestion/seed.py` & `seed_data.py` | Idempotent Neo4j seeder and 5 seminal AI Agent Memory seed papers. |
| `src/agent/embeddings.py` | `BaseEmbeddingProvider` supporting FastEmbed ONNX models and `DeterministicHashProjector`. |
| `src/agent/embedding_cache.py` | Thread-safe bounded LRU `EmbeddingCache` keyed by model, version, `chunk_id`, and content SHA-256 hash. |
| `src/agent/tools.py` | Graph retrieval tools (`search_papers`, `compare_methods`, `discover_related_research`, `retrieve_evidence`) with explainable `graph_paths`. |
| `src/agent/orchestrator.py` | `ResearchAgentOrchestrator` coordinating retrieval modes, stopword/synonym/stem scoring, LLM routing, and safe refusal. |
| `src/agent/session_manager.py` | Per-paper session state isolation, chat history, query audit log, and dynamic suggested queries. |
| `src/agent/llm/ollama_provider.py` | Local Ollama HTTP client (`/api/tags`, `/api/generate`, `/api/chat`) with semaphore concurrency control and JSON schema enforcement. |
| `src/agent/llm/context_builder.py` | Prompt-injection sanitization, content deduplication, token budgeting, and `E1, E2...` citation assignment. |
| `src/agent/llm/grounded_synthesizer.py` | End-to-end local LLM synthesis pipeline integrating `ContextBuilder`, `OllamaProvider`, and `ClaimVerifier`. |
| `src/agent/llm/claim_verifier.py` | Multi-layer claim validation (citation integrity, negation/antonym polarity, directional verbs, numerical accuracy, overlap threshold). |
| `src/agent/llm/schemas.py` | Pydantic schemas (`EvidenceItem`, `Claim`, `GroundedAnswerResponse`) and `GROUNDED_RESPONSE_JSON_SCHEMA`. |
| `src/ui/styles.py` | Dark/Light/System CSS design tokens and custom component styling injected via `st.html()`. |
| `src/ui/components.py` | Reusable UI cards, metric panels, citation cards, verified-claims panel, and explainable path tracer. |
| `src/ui/graph_viz.py` | 2D interactive Plotly + NetworkX (`spring_layout`) knowledge graph visualizer. |
| `eval_dataset/` & `scripts/` | Benchmark datasets and evaluation scripts for retrieval modes, adaptive thresholds, Ollama reasoning, and latency/fallback profiling. |
| `tests/` | Pytest suite covering schema, graph client, retrieval, safe refusal, claim verification, Ollama, upload workflow, and UI components. |

---

## 4. Core Concepts & Implementation Details

### 4.1 Knowledge Graph Schema
Defined in `src/graph/schema.py`:
- **Nodes:** `Paper`, `Author`, `Method`, `Concept`, `Limitation`, `Evidence`, `Claim`.
- **Relationships:**
  - `(Paper)-[:AUTHORED_BY]->(Author)`
  - `(Paper)-[:PROPOSES]->(Method)`
  - `(Paper)-[:DISCUSSES]->(Concept)`
  - `(Method)-[:ADDRESSES]->(Concept)`
  - `(Method)-[:HAS_LIMITATION]->(Limitation)`
  - `(Paper)-[:CONTAINS]->(Evidence)`
  - `(Claim)-[:SUPPORTED_BY]->(Evidence)` and `(Claim)-[:ABOUT]->(Method)`
  - `(Paper)-[:RELATED_TO]->(Paper)`
- **Constraints & Indexes:** Uniqueness constraints on `id` for all 7 node labels, property indexes on `Paper.title`, `Concept.canonical_name`, and `Method.name`, plus a Neo4j 5.27+ cosine vector index (`evidence_embeddings`, 384 dimensions).

### 4.2 Layout-Aware PDF Ingestion
1. **Validation (`PDFParser`):** Rejects empty files, files over 50 MB, and scanned/image-only PDFs without an embedded text layer.
2. **Geometric Column Sorting:** Sorts PyMuPDF text blocks per page by header/spanning region, left column, and right column so two-column academic papers preserve natural reading order.
3. **Entity Extraction (`ResearchEntityExtractor`):** De-hyphenates line-wrapped words (`clean_scientific_text`), extracts structured entities via Gemini (when configured) or deterministic heuristics, filters out generic placeholder limitations, and attaches page numbers and `paper_id` to every `Evidence` node.

### 4.3 Embeddings & Bounded LRU Cache
- **Providers (`src/agent/embeddings.py`):**
  - **Pretrained ONNX (FastEmbed):** `BAAI/bge-small-en-v1.5` and `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized).
  - **Offline Fallback:** `DeterministicHashProjector` (384-d subword n-gram feature hashing with domain vocabulary bridges; 0 MB model download).
- **Caching (`EmbeddingCache`):** Thread-safe `OrderedDict` LRU cache (default `max_entries=10000`) keyed by `model_name::model_version::chunk_id::content_hash`. Supports `invalidate_document(paper_id)` when a document is replaced.

### 4.4 Adaptive Hybrid Retrieval
`ResearchAgentOrchestrator.route_and_retrieve` supports `adaptive`, `hybrid`, `lexical_only`, and `vector_only` modes:
- **Lexical Scoring:** Filters generic academic stopwords (`RESEARCH_STOPWORDS`), expands domain terms via `SCIENTIFIC_SYNONYMS`, performs prefix stem matching (`stems_match`), awards bigram phrase bonuses, and applies academic section weighting (e.g., boosting `Method` or `Limitation` sections based on query intent).
- **Vector Scoring:** Computes cosine similarity between the query embedding and evidence embeddings.
- **Graph Path Tracing:** `ResearchTools` returns concrete `graph_paths` alongside retrieved records for the UI's **"How ResearchGraph Found This Answer"** panel.

### 4.5 Grounded Synthesis & Multi-Layer Claim Verification
1. **Context Construction (`ContextBuilder`):**
   - Enforces strict `paper_id` isolation.
   - Sanitizes untrusted PDF passages against prompt-injection patterns (`sanitize_untrusted_passage`).
   - Deduplicates passages by SHA-256 hash and bounds context to `max_context_tokens` (default 1800).
   - Assigns stable citation IDs (`E1`, `E2`, ...).
2. **Synthesis (`GroundedSynthesizer` / `ResearchAgentOrchestrator`):**
   - Supports **Ollama** (local structured JSON generation with `BoundedSemaphore` concurrency control), **Google Gemini**, and **deterministic grounded synthesis**.
3. **Verification (`ClaimVerifier`):**
   - **Layer A (Structural):** Rejects unknown citation IDs or cross-document references.
   - **Layer B (Semantic Entailment):** Checks negation polarity (`NEGATION_WORDS`), polar antonyms (`POLAR_ANTONYM_PAIRS`), asymmetric directional causality (`DIRECTIONAL_VERBS`), numerical consistency (`NUMERICAL_PATTERN`), and substantive content term overlap (`>= 0.55`).
   - **Layer C (Safe Refusal):** Withholds unverified claims and transitions `answer_status` to `refused` or `honest_absence` if no verified claims remain.

---

## 5. Configuration & Environment Variables

Configured via `.env` and loaded by `src/config.py`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `NEO4J_URI` | `neo4j+s://your-instance.databases.neo4j.io` | Neo4j AuraDB or self-hosted Bolt/Neo4j URI. |
| `NEO4J_USERNAME` | `neo4j` | Neo4j database username. |
| `NEO4J_PASSWORD` | `""` | Neo4j password (leave blank to use in-memory fallback). |
| `NEO4J_DATABASE` | `neo4j` | Target Neo4j database name. |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (optional). |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model identifier. |
| `USE_MOCK_FALLBACK` | `false` | Force in-memory graph fallback mode. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama server URL. |
| `OLLAMA_MODEL` | `qwen3:4b` | Local Ollama model name. |
| `OLLAMA_CONNECT_TIMEOUT` | `5.0` | Connection timeout in seconds. |
| `OLLAMA_INFERENCE_TIMEOUT` | `45.0` | Inference timeout in seconds. |
| `OLLAMA_TEMPERATURE` | `0.1` | Sampling temperature for grounded generation. |
| `ANSWER_ENGINE` | `deterministic` | Default answer synthesis engine (`deterministic` or `ollama`). |

---

## 6. Setup, Execution & Testing

### Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Seed Neo4j (Optional, if using live Neo4j)
```bash
python -m src.ingestion.seed
```

### Launch the Streamlit App
```bash
streamlit run app.py
```

### Run the Test Suite
```bash
pytest -v tests/
```
