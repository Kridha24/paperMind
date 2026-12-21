# PaperMind 🕸️

> **Upload-first, document-grounded GraphRAG research workspace.**  
> *Discover connections. Understand research. Verify every answer.*

PaperMind turns scientific PDFs into a structured **Knowledge Graph** and answers research questions strictly from verified document evidence. Instead of flat text chunking—which loses relationships and risks hallucinated citations—PaperMind preserves typed links between papers, authors, methods, concepts, limitations, claims, and page-anchored evidence passages.

---

## 📌 Why PaperMind? (Problem & Solution)

Standard RAG pipelines split PDFs into flat vector chunks, losing the structural relationships between methodologies, empirical limitations, and comparative benchmarks. Worse, unconstrained LLMs often hallucinate facts, mix up sections across papers, or fabricate citations.

**PaperMind** solves this with an **upload-first GraphRAG pipeline**:
1. **Layout-Aware PDF Parsing:** Extracts clean reading-order text from multi-column academic PDFs using PyMuPDF (`fitz`).
2. **Schema-Constrained Knowledge Graph:** Models extracted entities in Neo4j (or an in-memory fallback) with strict provenance:
   ```text
   (Paper) ──[:AUTHORED_BY]──> (Author)
   (Paper) ──[:PROPOSES]────> (Method) ──[:ADDRESSES]────> (Concept)
   (Method) ──[:HAS_LIMITATION]──> (Limitation)
   (Paper) ──[:CONTAINS]────> (Evidence {page: int})
   (Claim) ──[:SUPPORTED_BY]──> (Evidence)
   (Paper) ──[:RELATED_TO]──> (Paper)
   ```
3. **Zero-Hallucination Guardrails:** Every answer is synthesized from a sanitized, document-isolated evidence manifest and verified by a multi-layer `ClaimVerifier`. Unrelated or unsupported queries return *"Insufficient evidence in the uploaded document."*

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    UI["Streamlit Studio UI (app.py)"] --> SM["SessionManager"]
    UI --> ING["Ingestion Pipeline"]
    UI --> ORCH["ResearchAgentOrchestrator"]
    UI --> VIZ["Plotly + NetworkX Graph Explorer"]

    subgraph INGESTION["1. Document Ingestion"]
        PDF["PDFParser (PyMuPDF geometric column sort)"] --> EXT["ResearchEntityExtractor (Gemini / Heuristic)"]
        EXT --> EMB["EmbeddingProvider (FastEmbed / Hash) + LRU Cache"]
    end

    ING --> INGESTION
    INGESTION --> GS["GraphService (GraphStore Protocol)"]
    GS --> NEO["Neo4jClient (Live AuraDB)"]
    GS --> MEM["InMemoryGraphClient (Offline Seeded Fallback)"]

    subgraph RETRIEVAL["2. Adaptive GraphRAG & Verification"]
        TOOLS["ResearchTools (search, compare, related, evidence)"] --> SCORER["Adaptive Hybrid Scorer (Lexical + Synonyms + Vector)"]
        SCORER --> CTX["ContextBuilder (Sanitize, Deduplicate, Isolate)"]
        CTX --> ENG["AnswerEngine Chain (Ollama / Gemini / Deterministic)"]
        ENG --> VER["ClaimVerifier (Structural, Polarity, Numerical, Overlap)"]
    end

    ORCH --> RETRIEVAL
    TOOLS --> GS
```

---

## 🧠 Core Concepts Explained

### 1. Dual-Backend Graph Engine (`src/graph/`)
* **`GraphStore` Protocol ([client.py](src/graph/client.py)):** Unified interface shared by `Neo4jClient` (live Neo4j AuraDB with parameterized Cypher & write transactions) and `InMemoryGraphClient` (offline deterministic fallback pre-seeded with 5 seminal AI Agent Memory papers).
* **Schema & Vector Index ([schema.py](src/graph/schema.py)):** Pydantic models for all 7 node types, Neo4j uniqueness constraints, B-tree indexes, and a 384-d cosine vector index (`evidence_embeddings`).

### 2. Layout-Aware Ingestion (`src/ingestion/`)
* **Geometric Column Sorting ([pdf_parser.py](src/ingestion/pdf_parser.py)):** Sorts PyMuPDF text blocks per page (header banner → spanning blocks → left column → right column) so two-column papers keep natural reading order. Rejects empty, oversized (>50 MB), or scanned image-only PDFs.
* **Entity Extraction ([extractor.py](src/ingestion/extractor.py)):** De-hyphenates wrapped words, extracts structured entities via Gemini (when configured) or deterministic heuristics, filters generic placeholder limitations, and anchors every `Evidence` node to its real page number.

### 3. Embeddings & Bounded LRU Cache (`src/agent/embeddings.py`, `src/agent/embedding_cache.py`)
* **Modular Providers:** Supports FastEmbed ONNX models (`BAAI/bge-small-en-v1.5`, `sentence-transformers/all-MiniLM-L6-v2`) and a zero-dependency `DeterministicHashProjector` (384-d subword n-gram hashing) for offline environments.
* **Thread-Safe Caching:** `EmbeddingCache` (default 10,000 entries) keys vectors by `model_name :: model_version :: chunk_id :: sha256_content_hash` and supports `invalidate_document(paper_id)`.

### 4. Adaptive Hybrid Retrieval & Lexicon (`src/agent/lexicon.py`, `src/agent/retrieval_scorer.py`, `src/agent/orchestrator.py`)
* **Retrieval Modes:** Supports `adaptive`, `hybrid`, `lexical_only`, and `vector_only`.
* **Adaptive Routing:** Automatically uses a fast lexical path when exact terms/bigrams match with high confidence, and escalates to hybrid semantic + lexical fusion (`0.45 * semantic + 0.45 * lexical + 0.10 * graph`) for conceptual or paraphrased queries.
* **Scientific Lexicon:** Includes stopword filtering (`RESEARCH_STOPWORDS`), domain synonym expansion (`SCIENTIFIC_SYNONYMS` covering RAG/GraphRAG, LLMs, Systems, Security, and Genomics), and prefix stem matching (`stems_match`).

### 5. Prompt-Injection Defense & Multi-Layer Claim Verification (`src/agent/llm/`)
* **`ContextBuilder` ([context_builder.py](src/agent/llm/context_builder.py)):** Enforces strict `paper_id` namespace isolation, strips prompt-injection patterns, deduplicates passages by SHA-256 hash, caps context at 1800 tokens, and assigns stable citation IDs (`E1`, `E2`, ...).
* **Pluggable `AnswerEngine` Strategies ([engines.py](src/agent/llm/engines.py)):** Clean fallback chain across `OllamaAnswerEngine` (local structured JSON via `qwen3:4b`), `GeminiAnswerEngine`, and `DeterministicAnswerEngine`.
* **`ClaimVerifier` ([claim_verifier.py](src/agent/llm/claim_verifier.py)):** Validates every LLM claim across 3 layers:
  1. **Structural:** Rejects unknown citation IDs or cross-document leaks.
  2. **Semantic Entailment:** Checks negation polarity, polar antonyms (`increase`/`decrease`), directional causal verbs (`triggers`/`inhibits`), numerical accuracy, and term overlap (`>= 0.55`).
  3. **Safe Refusal:** Withholds unverified claims and returns `refused` or `honest_absence` if no verified claims remain.

---

## 📁 Project Structure

```text
paperMind/
├── app.py                        # Streamlit Studio UI & multi-view workspace
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── docs/                         # Technical documentation & architecture specs
├── eval_dataset/                 # Retrieval & reasoning benchmark scripts
├── scripts/                      # End-to-end latency & pipeline scripts
├── src/
│   ├── config.py                 # Pydantic AppConfig (.env loader)
│   ├── graph/                    # Neo4jClient, InMemoryGraphClient, GraphStore, Cypher queries
│   ├── ingestion/                # PyMuPDF parser, entity extractor, seed data
│   ├── agent/
│   │   ├── orchestrator.py       # Staged GraphRAG orchestrator
│   │   ├── lexicon.py            # Stopwords, synonyms, stemming, query intent
│   │   ├── retrieval_scorer.py   # Lexical, adaptive, semantic & fusion scoring
│   │   ├── models.py             # Typed pipeline DTOs (ScoredEvidence, RetrievalResult)
│   │   ├── tools.py              # Graph retrieval tools & explainable paths
│   │   ├── embeddings.py         # FastEmbed ONNX & HashProjector providers
│   │   ├── embedding_cache.py    # Thread-safe bounded LRU embedding cache
│   │   ├── session_manager.py    # Per-paper workspace & history isolation
│   │   └── llm/                  # OllamaProvider, ContextBuilder, ClaimVerifier, Engines
│   └── ui/                       # Dark/Light/System CSS tokens, components, Plotly graph viz
└── tests/                        # Pytest unit & integration test suite
```

---

## 🚀 Quickstart

### 1. Prerequisites
- Python 3.9+ (3.11+ recommended)
- Optional: [Ollama](https://ollama.com/) (`ollama pull qwen3:4b`) for local LLM reasoning
- Optional: Neo4j AuraDB Free account (if omitted, PaperMind runs in **In-Memory Session** mode automatically)
- Optional: Google Gemini API key

### 2. Installation
```bash
git clone https://github.com/Kridha24/paperMind.git
cd paperMind
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Setup
```bash
cp .env.example .env
```
Edit `.env` if you want to connect live Neo4j or Gemini (leave blank for offline mode):
```env
NEO4J_URI=neo4j+s://<your-instance>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=<your-password>
NEO4J_DATABASE=neo4j
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_MODEL=gemini-2.0-flash
USE_MOCK_FALLBACK=false
```

### 4. Seed Neo4j (Optional, for Live Neo4j)
```bash
python -m src.ingestion.seed
```

### 5. Run PaperMind
```bash
streamlit run app.py
```

---

## 🧪 Running Tests

Run the unit test suite (excluding live external Neo4j tests):
```bash
pytest -v tests/ --ignore=tests/test_live_connection.py
```

---

## 🧭 Workspace Views
- **Overview:** Paper library summary, entity metrics, and active workspace switcher.
- **Upload & Library:** Upload research PDFs, parse with PyMuPDF, and build isolated knowledge graphs.
- **Research Assistant:** Ask grounded questions with page citations and the *"How PaperMind Found This Answer"* path tracer.
- **Knowledge Graph:** Interactive 2D Plotly + NetworkX graph explorer with node-type filters.
- **Evidence Explorer:** Inspect extracted evidence chunks and page provenance.
- **Compare Papers:** Side-by-side matrix of methods, concepts, and limitations across uploaded papers.
- **History & Settings:** Query audit log, Dark/Light/System theme switcher, and runtime diagnostics.
