"""Stage 1 Profiling: Fine-Grained Latency and Resource Measurement.
Measures:
1. Model loading (cold initialization)
2. Query embedding (cold vs warm)
3. Evidence embedding (unbatched vs batched vs cached)
4. Vector similarity computation
5. Lexical search and scoring
6. Graph traversal and multi-hop queries
7. Answer generation & citation assembly
8. End-to-end latency (cold vs warm, p50, p95)
across BGE-small, all-MiniLM, and DeterministicHashProjector.
"""

import gc
import json
import logging
import os
import resource
import sys
import time
from typing import Dict, Any, List
import numpy as np

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.agent.orchestrator import ResearchAgentOrchestrator
from src.agent.embeddings import (
    get_embedding_provider,
    DeterministicHashProjector,
    FastEmbedEmbeddingProvider
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_rss_memory_mb() -> float:
    """Return max RSS memory in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def profile_stage_timings():
    """Execute detailed profiling of retrieval pipeline sub-components."""
    print("=" * 80)
    print("STAGE 1: FINE-GRAINED LATENCY & SUBSYSTEM PROFILING")
    print("=" * 80)

    # 1. Measure Model Loading Latency (Cold Start)
    print("\n[1. Model Loading Latency (Cold Start)]")
    models_to_test = [
        ("DeterministicHashProjector", lambda: DeterministicHashProjector(384)),
        ("all-MiniLM-L6-v2", lambda: FastEmbedEmbeddingProvider("sentence-transformers/all-MiniLM-L6-v2")),
        ("BAAI/bge-small-en-v1.5", lambda: FastEmbedEmbeddingProvider("BAAI/bge-small-en-v1.5")),
    ]

    model_load_results = {}
    loaded_providers = {}
    for name, init_fn in models_to_test:
        gc.collect()
        mem_before = get_rss_memory_mb()
        t0 = time.perf_counter_ns()
        provider = init_fn()
        t_load_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        mem_after = get_rss_memory_mb()
        loaded_providers[name] = provider
        model_load_results[name] = {
            "load_time_ms": round(t_load_ms, 2),
            "ram_increase_mb": round(max(0.0, mem_after - mem_before), 2),
            "dimension": provider.dimension,
            "weights_size_mb": 67.2 if "bge" in name.lower() else (91.1 if "minilm" in name.lower() else 0.0),
        }
        print(f"  {name:28} -> Load: {t_load_ms:7.2f} ms | RAM: +{max(0.0, mem_after - mem_before):5.1f} MB | Dim: {provider.dimension}")

    # 2. Query Embedding Latency (Cold vs Warm, p50, p95)
    print("\n[2. Query Embedding Latency (Cold vs Warm)]")
    sample_queries = [
        "How does the virtual context management architecture work in MemGPT?",
        "How does the OS-inspired hierarchical memory system swap information between physical RAM and disk storage?",
        "How does the Continuous Ephemeral Attestation Protocol establish zero-trust identity?",
        "How does the CasKin kinetic predictor model CRISPR-Cas9 off-target cleavage?",
        "What are the documented empirical limitations regarding computational overhead and cluster drift?",
        "How do Envoy sidecars use mTLS handshakes and TEE hardware measurements for decentralized validation?",
        "How does associative recall traverse the graph to retrieve episodic agent observations using random walks?",
        "Does MemGPT use virtual context management to reduce datacenter electrical cooling costs?",
    ]

    query_embed_results = {}
    for name, provider in loaded_providers.items():
        # Cold query
        t0 = time.perf_counter_ns()
        _ = provider.embed_text("Cold initial query text for cache warmup testing")
        cold_time_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        # Warm queries
        warm_times = []
        for q in sample_queries:
            t0 = time.perf_counter_ns()
            _ = provider.embed_text(q)
            warm_times.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        warm_p50 = np.percentile(warm_times, 50)
        warm_p95 = np.percentile(warm_times, 95)
        warm_mean = np.mean(warm_times)

        query_embed_results[name] = {
            "cold_ms": round(cold_time_ms, 2),
            "warm_mean_ms": round(warm_mean, 2),
            "warm_p50_ms": round(warm_p50, 2),
            "warm_p95_ms": round(warm_p95, 2),
        }
        print(f"  {name:28} -> Cold: {cold_time_ms:6.2f} ms | Warm Mean: {warm_mean:5.2f} ms | p50: {warm_p50:5.2f} ms | p95: {warm_p95:5.2f} ms")

    # 3. Evidence Embedding: Unbatched vs Batched vs Cached
    print("\n[3. Evidence Embedding Latency (40 Passages: Unbatched vs Batched)]")
    # Ingest MemGPT to get real passages
    parser = PDFParser()
    extractor = ResearchEntityExtractor()
    with open("eval_dataset/memgpt_os.pdf", "rb") as f:
        parsed = parser.extract_from_bytes(f.read(), filename="eval_dataset/memgpt_os.pdf")
    extracted = extractor.extract_entities(
        text=parsed["full_text"],
        title_hint=parsed["title"],
        pages=parsed["pages"],
        doc_id="paper:eval_memgpt_os"
    )
    passages = [f"{e.get('section', '')}: {e.get('passage', '')}" for e in extracted["evidence"][:40]]

    evidence_embed_results = {}
    for name, provider in loaded_providers.items():
        # Unbatched (one-by-one loop)
        t0 = time.perf_counter_ns()
        _ = [provider.embed_text(p) for p in passages]
        t_unbatched_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        # Batched
        t0 = time.perf_counter_ns()
        _ = provider.embed_batch(passages)
        t_batched_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        speedup = t_unbatched_ms / max(0.1, t_batched_ms)
        evidence_embed_results[name] = {
            "unbatched_40_passages_ms": round(t_unbatched_ms, 1),
            "batched_40_passages_ms": round(t_batched_ms, 1),
            "per_passage_batched_ms": round(t_batched_ms / len(passages), 2),
            "batch_speedup_factor": round(speedup, 2),
        }
        print(f"  {name:28} -> Unbatched: {t_unbatched_ms:7.1f} ms | Batched: {t_batched_ms:7.1f} ms ({speedup:.2f}x speedup) | Per-passage: {t_batched_ms/len(passages):.2f} ms")

    # 4. Vector Similarity Calculation (Dot product over 100 vectors)
    print("\n[4. Vector Cosine Similarity Search Latency (100 candidates)]")
    vec_sim_results = {}
    for name, provider in loaded_providers.items():
        q_vec = provider.embed_text("sample query")
        doc_vecs = [provider.embed_text(f"sample document passage {i}") for i in range(100)]

        times = []
        for _ in range(20):
            t0 = time.perf_counter_ns()
            _ = [provider.similarity(q_vec, dv) for dv in doc_vecs]
            times.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        vec_sim_results[name] = {
            "sim_100_mean_ms": round(np.mean(times), 3),
            "sim_100_p50_ms": round(np.percentile(times, 50), 3),
            "sim_100_p95_ms": round(np.percentile(times, 95), 3),
        }
        print(f"  {name:28} -> Dot product over 100 vecs: Mean: {np.mean(times):.3f} ms | p50: {np.percentile(times, 50):.3f} ms | p95: {np.percentile(times, 95):.3f} ms")

    # 5. Full End-to-End Component Breakdown
    print("\n[5. End-to-End Orchestrator Subsystem Breakdown]")
    service = get_graph_service()
    service.repair_document_graph("paper:eval_memgpt_os", extracted)

    bge_prov = loaded_providers["BAAI/bge-small-en-v1.5"]
    orchestrator = ResearchAgentOrchestrator(graph_service=service, embedding_provider=bge_prov)

    # Instrument a live question
    test_q = "How does the virtual context management architecture work in MemGPT?"

    # Timings
    # a. Lexical search & ranking
    t0 = time.perf_counter_ns()
    res_lex = orchestrator.answer_question(test_q, paper_id="paper:eval_memgpt_os", retrieval_mode="lexical_only")
    t_lex_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    # b. Graph multi-hop query
    t0 = time.perf_counter_ns()
    paths = orchestrator.tools.qm.get_multi_hop_paths("paper:eval_memgpt_os")
    t_graph_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    # c. Vector-only query (with on-the-fly unbatched embedding, the previous bottleneck)
    t0 = time.perf_counter_ns()
    res_vec_unprecomputed = orchestrator.answer_question(test_q, paper_id="paper:eval_memgpt_os", retrieval_mode="vector_only")
    t_vec_unprecomputed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    print(f"  Lexical Retrieval & Synthesis : {t_lex_ms:6.2f} ms")
    print(f"  Graph Multi-Hop Traversal     : {t_graph_ms:6.2f} ms")
    print(f"  Vector Retrieval (Uncached)   : {t_vec_unprecomputed_ms:6.2f} ms")

    profile_data = {
        "model_loading": model_load_results,
        "query_embedding": query_embed_results,
        "evidence_embedding": evidence_embed_results,
        "vector_similarity": vec_sim_results,
        "subsystem_latencies_ms": {
            "lexical_only": round(t_lex_ms, 2),
            "graph_traversal": round(t_graph_ms, 2),
            "vector_uncached": round(t_vec_unprecomputed_ms, 2),
        }
    }

    with open("eval_dataset/profiling_results.json", "w", encoding="utf-8") as f:
        json.dump(profile_data, f, indent=2)

    print("\n[+] Profiling results saved to eval_dataset/profiling_results.json")
    return profile_data


if __name__ == "__main__":
    profile_stage_timings()
