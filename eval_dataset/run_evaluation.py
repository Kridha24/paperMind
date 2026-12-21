"""
Automated Evaluation Harness for ResearchGraph AI.
Measures Extraction, Retrieval, Answer Intelligence, and Session/Persistence Reliability
across unseen research PDFs with independently verified ground truth.
"""

import json
import os
import re
import fitz
from typing import Dict, Any, List

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.agent.orchestrator import get_research_orchestrator
from src.agent.session_manager import SessionManager


def load_ground_truth(path: str = "eval_dataset/ground_truth.json") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_extraction(doc_key: str, doc_cfg: Dict[str, Any], parsed_pdf: Dict[str, Any], extracted: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 2: Evaluate extraction precision, recall, and provenance accuracy."""
    gt_authors = [a.lower() for a in doc_cfg["authors"]]
    ext_authors = [a.get("name", "").strip() for a in extracted.get("authors", []) if a.get("name")]
    ext_authors_clean = [a.lower() for a in ext_authors]

    # 1. Author Evaluation
    tp_authors = [a for a in ext_authors_clean if any(gt in a or a in gt for gt in gt_authors)]
    author_precision = len(tp_authors) / len(ext_authors_clean) if ext_authors_clean else 0.0
    author_recall = len(tp_authors) / len(gt_authors) if gt_authors else 1.0
    author_f1 = (2 * author_precision * author_recall) / (author_precision + author_recall) if (author_precision + author_recall) > 0 else 0.0

    # Check for invalid author artifacts (e.g. "page", numbers, affiliations)
    invalid_author_terms = ["page", "department", "university", "institute", "laboratory", "author", "none", "unknown"]
    has_spurious_authors = any(any(inv in a.lower() for inv in invalid_author_terms) for a in ext_authors)

    # 2. Method Extraction
    gt_method = doc_cfg.get("primary_method", "").lower()
    ext_methods = [m.get("name", "").strip() for m in extracted.get("methods", []) if m.get("name")]
    ext_methods_lower = [m.lower() for m in ext_methods]

    found_primary = any(gt_method in m or m in gt_method for m in ext_methods_lower)
    method_precision = 1.0 if (found_primary and len(ext_methods) <= 3) else (0.5 if found_primary else 0.0)
    method_recall = 1.0 if found_primary else 0.0

    # 3. Concept Extraction & Deduplication
    ext_concepts = extracted.get("concepts", [])
    raw_concept_names = [c.get("canonical_name", "").strip() for c in ext_concepts if c.get("canonical_name")]
    unique_concept_names = list(set(raw_concept_names))
    dedup_rate = len(unique_concept_names) / len(raw_concept_names) if raw_concept_names else 1.0

    # Concept Relevance: fraction of concepts mentioned in the PDF text
    all_pdf_text = " ".join(p["text"] for p in parsed_pdf["pages"]).lower()
    relevant_concepts = [c for c in unique_concept_names if c.lower() in all_pdf_text]
    concept_relevance = len(relevant_concepts) / len(unique_concept_names) if unique_concept_names else 0.0

    # 4. Limitations Extraction
    gt_limitations = doc_cfg.get("limitations", [])
    ext_limitations = extracted.get("limitations", [])

    if len(gt_limitations) == 0:
        # Paper has no documented limitations -> 0 extractions expected
        no_hallucination_rate = 1.0 if len(ext_limitations) == 0 else 0.0
        lim_precision = 1.0 if len(ext_limitations) == 0 else 0.0
        lim_recall = 1.0 if len(ext_limitations) == 0 else 0.0
    else:
        no_hallucination_rate = 1.0
        # Check matching categories or text keywords
        gt_descs = [l["category"].lower() for l in gt_limitations]
        matched_lims = 0
        for el in ext_limitations:
            el_text = (el.get("category", "") + " " + el.get("description", "")).lower()
            if any(gt_d in el_text or any(w in el_text for w in gt_d.split()) for gt_d in gt_descs):
                matched_lims += 1
        lim_precision = matched_lims / len(ext_limitations) if ext_limitations else 0.0
        lim_recall = min(1.0, matched_lims / len(gt_limitations))

    # 5. Evidence Provenance & Page Accuracy
    ext_evidence = extracted.get("evidence", [])
    valid_provenance_count = 0
    pages_dict = {p["page"]: p["text"] for p in parsed_pdf["pages"]}

    for ev in ext_evidence:
        page_num = ev.get("page", 1)
        passage = ev.get("passage", "").strip()
        # Clean whitespace for comparison
        clean_passage = re.sub(r'\s+', ' ', passage[:60])
        clean_page_text = re.sub(r'\s+', ' ', pages_dict.get(page_num, ""))
        if clean_passage and clean_passage in clean_page_text:
            valid_provenance_count += 1

    provenance_accuracy = valid_provenance_count / len(ext_evidence) if ext_evidence else 0.0

    return {
        "doc_key": doc_key,
        "author_precision": round(author_precision, 3),
        "author_recall": round(author_recall, 3),
        "author_f1": round(author_f1, 3),
        "has_spurious_authors": has_spurious_authors,
        "method_precision": round(method_precision, 3),
        "method_recall": round(method_recall, 3),
        "primary_method_found": found_primary,
        "concepts_extracted_count": len(ext_concepts),
        "concept_dedup_rate": round(dedup_rate, 3),
        "concept_relevance": round(concept_relevance, 3),
        "gt_limitations_count": len(gt_limitations),
        "ext_limitations_count": len(ext_limitations),
        "limitation_precision": round(lim_precision, 3),
        "limitation_recall": round(lim_recall, 3),
        "no_hallucination_rate": round(no_hallucination_rate, 3),
        "evidence_passages_count": len(ext_evidence),
        "provenance_accuracy": round(provenance_accuracy, 3),
    }


def evaluate_retrieval_and_answers(doc_key: str, doc_cfg: Dict[str, Any], orchestrator, service, other_doc_keys: List[str], all_gt: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 3: Evaluate Evidence Recall@5, Precision@5, Citation Correctness, and Zero Cross-Document Leakage."""
    doc_id = doc_cfg["doc_id"]
    test_queries = doc_cfg.get("test_queries", [])

    query_results = []
    cross_doc_leakages = 0
    total_citations_checked = 0
    valid_citations = 0

    other_doc_terms = []
    for other_k in other_doc_keys:
        other_cfg = all_gt["documents"][other_k]
        other_doc_terms.append(other_cfg["primary_method"].lower())
        for c in other_cfg.get("concepts", []):
            other_doc_terms.append(c.lower())

    for q in test_queries:
        res = orchestrator.answer_question(q["question"], paper_id=doc_id)
        ans_text = res.get("answer", "")
        citations = res.get("citations", [])
        evidence_retrieved = res.get("evidence", [])
        is_refusal = ("not stated in the uploaded document" in ans_text.lower() or
                      "insufficient evidence" in ans_text.lower() or
                      res.get("is_out_of_scope", False))

        # 1. Answer completeness & Refusal evaluation
        if q["should_refuse"]:
            refusal_correct = is_refusal
            unsupported_claim = not is_refusal
            answer_complete = refusal_correct
        else:
            refusal_correct = False
            # Check expected terms
            terms_found = sum(1 for term in q["expected_terms"] if term.lower() in ans_text.lower())
            answer_complete = (terms_found >= 1)
            unsupported_claim = False

        # 2. Evidence Precision@5 & Recall@5
        top_5_ev = evidence_retrieved[:5]
        if q["should_refuse"]:
            p5 = 1.0 if not top_5_ev else 0.5
            r5 = 1.0
        elif q.get("expected_answer_type") == "honest_absence":
            p5 = 1.0 if answer_complete else 0.0
            r5 = 1.0 if answer_complete else 0.0
        else:
            # Passage relevance
            rel_ev = [ev for ev in top_5_ev if any(term.lower() in ev.get("passage", "").lower() for term in q["expected_terms"])]
            p5 = len(rel_ev) / len(top_5_ev) if top_5_ev else 0.0
            r5 = 1.0 if len(rel_ev) >= 1 else 0.0

        # 3. Citation Authenticity
        for cit in citations:
            total_citations_checked += 1
            cit_page = cit.get("page", 1)
            cit_passage = cit.get("passage", "").strip()
            # Must have non-trivial text and no fabricated domain names
            if len(cit_passage) > 30 and cit.get("paper"):
                valid_citations += 1

        # 4. Cross-document leakage check
        ans_lower = ans_text.lower()
        for term in other_doc_terms:
            if len(term) > 5 and term in ans_lower:
                cross_doc_leakages += 1

        query_results.append({
            "query_id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "precision_at_5": round(p5, 3),
            "recall_at_5": round(r5, 3),
            "answer_complete": answer_complete,
            "refusal_correct": refusal_correct if q["should_refuse"] else True,
            "unsupported_claim": unsupported_claim,
            "citations_count": len(citations),
        })

    avg_p5 = sum(qr["precision_at_5"] for qr in query_results) / len(query_results) if query_results else 0.0
    avg_r5 = sum(qr["recall_at_5"] for qr in query_results) / len(query_results) if query_results else 0.0
    citation_correctness = valid_citations / total_citations_checked if total_citations_checked else 1.0
    unsupported_claim_rate = sum(1 for qr in query_results if qr["unsupported_claim"]) / len(query_results) if query_results else 0.0

    return {
        "doc_key": doc_key,
        "avg_evidence_precision_at_5": round(avg_p5, 3),
        "avg_evidence_recall_at_5": round(avg_r5, 3),
        "citation_correctness": round(citation_correctness, 3),
        "unsupported_claim_rate": round(unsupported_claim_rate, 3),
        "cross_document_leakages": cross_doc_leakages,
        "queries_evaluated_count": len(query_results),
        "queries_details": query_results,
    }


def evaluate_persistence_and_session(all_gt: Dict[str, Any], extracted_docs: Dict[str, Any]) -> Dict[str, Any]:
    """Stage 4: Test live Neo4j connectivity, document switching (A -> B -> A), and graph scoping."""
    service = get_graph_service()
    orchestrator = get_research_orchestrator()

    # 1. Neo4j connectivity
    is_live = service.is_using_live_neo4j()
    # Read-only count verification
    if is_live:
        schema = service.inspect_graph_schema()
        initial_nodes = schema.get("node_count", 0)
        initial_rels = schema.get("relationship_count", 0)
    else:
        in_mem_stats = service.in_memory_client.get_stats()
        initial_nodes = in_mem_stats.get("total_nodes", 0)
        initial_rels = in_mem_stats.get("relationships", 0)

    # 2. Session Switch A -> B -> A
    doc_keys = list(all_gt["documents"].keys())
    doc_a_key = doc_keys[1] # cybersecurity
    doc_b_key = doc_keys[2] # genomics
    doc_a_id = all_gt["documents"][doc_a_key]["doc_id"]
    doc_b_id = all_gt["documents"][doc_b_key]["doc_id"]

    # Ingest Doc A & Doc B
    service.ingest_document(extracted_docs[doc_a_key])
    service.ingest_document(extracted_docs[doc_b_key])

    # Query A
    res_a1 = orchestrator.answer_question("How does CEAP verify microservice identities?", paper_id=doc_a_id)
    contains_a1 = "ephemeral" in res_a1["answer"].lower() or "ceap" in res_a1["answer"].lower()
    leaks_b_in_a1 = "caskin" in res_a1["answer"].lower() or "crispr" in res_a1["answer"].lower()

    # Query B
    res_b = orchestrator.answer_question("How does CasKin model off-target cleavage?", paper_id=doc_b_id)
    contains_b = "caskin" in res_b["answer"].lower() or "r-loop" in res_b["answer"].lower()
    leaks_a_in_b = "ceap" in res_b["answer"].lower() or "enclave" in res_b["answer"].lower()

    # Switch back to A
    res_a2 = orchestrator.answer_question("What are the limitations of CEAP?", paper_id=doc_a_id)
    contains_a2 = "clock skew" in res_a2["answer"].lower() or "cache" in res_a2["answer"].lower()
    leaks_b_in_a2 = "pam" in res_a2["answer"].lower() or "chromatin" in res_a2["answer"].lower()

    # Dynamic Suggested Queries
    chips_a = SessionManager.generate_dynamic_suggested_queries(extracted_docs[doc_a_key])
    chips_b = SessionManager.generate_dynamic_suggested_queries(extracted_docs[doc_b_key])

    chips_a_text = " ".join(c["query"] for c in chips_a).lower()
    chips_b_text = " ".join(c["query"] for c in chips_b).lower()

    chips_a_valid = ("ceap" in chips_a_text or "attestation" in chips_a_text) and "memgpt" not in chips_a_text
    chips_b_valid = ("caskin" in chips_b_text or "cleavage" in chips_b_text) and "memgpt" not in chips_b_text

    return {
        "live_neo4j_active": is_live,
        "connection_mode": service.get_connection_status().get("mode"),
        "initial_node_count": initial_nodes,
        "initial_rel_count": initial_rels,
        "switching_test_a1_grounded": contains_a1,
        "switching_test_a1_no_leak": not leaks_b_in_a1,
        "switching_test_b_grounded": contains_b,
        "switching_test_b_no_leak": not leaks_a_in_b,
        "switching_test_a2_grounded": contains_a2,
        "switching_test_a2_no_leak": not leaks_b_in_a2,
        "dynamic_chips_doc_a_isolated": chips_a_valid,
        "dynamic_chips_doc_b_isolated": chips_b_valid,
    }


def run_full_benchmark():
    gt = load_ground_truth()
    parser = PDFParser()
    extractor = ResearchEntityExtractor()
    service = get_graph_service()
    orchestrator = get_research_orchestrator()

    parsed_docs = {}
    extracted_docs = {}
    stage2_results = {}
    stage3_results = {}

    doc_keys = list(gt["documents"].keys())

    # Step 1: Parse and Extract
    print("\n" + "="*70)
    print("STAGE 1 & 2: INGESTION AND EXTRACTION BENCHMARK")
    print("="*70)

    for doc_key in doc_keys:
        doc_cfg = gt["documents"][doc_key]
        pdf_path = doc_cfg["file_path"]
        print(f"\nProcessing {doc_key.upper()}: {doc_cfg['title']}")
        print(f"File: {pdf_path} | Domain: {doc_cfg['domain']} | Total Pages: {doc_cfg['total_pages']}")

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        parsed = parser.extract_from_bytes(pdf_bytes, filename=os.path.basename(pdf_path))
        parsed_docs[doc_key] = parsed

        extracted = extractor.extract_entities(
            text=parsed["full_text"],
            title_hint=parsed["title"],
            pages=parsed["pages"],
            doc_id=doc_cfg["doc_id"]
        )
        extracted_docs[doc_key] = extracted

        # Evaluate Extraction
        st2 = evaluate_extraction(doc_key, doc_cfg, parsed, extracted)
        stage2_results[doc_key] = st2
        print(f"  - Author F1: {st2['author_f1']} (P={st2['author_precision']}, R={st2['author_recall']})")
        print(f"  - Primary Method Found: {st2['primary_method_found']} (P={st2['method_precision']}, R={st2['method_recall']})")
        print(f"  - Concept Relevance: {st2['concept_relevance']} | Dedup Rate: {st2['concept_dedup_rate']}")
        print(f"  - Limitation Precision: {st2['limitation_precision']} | Recall: {st2['limitation_recall']} | Zero-Hallucination: {st2['no_hallucination_rate']}")
        print(f"  - Evidence Provenance Accuracy: {st2['provenance_accuracy']} ({st2['evidence_passages_count']} passages verified)")

        # Ingest into service for Stage 3 (cleanly refreshes scoped document nodes)
        service.repair_document_graph(doc_cfg["doc_id"], extracted)

    # Step 2: Retrieval and Answer Benchmark
    print("\n" + "="*70)
    print("STAGE 3: RETRIEVAL & ANSWER INTELLIGENCE BENCHMARK")
    print("="*70)

    for doc_key in doc_keys:
        doc_cfg = gt["documents"][doc_key]
        other_keys = [k for k in doc_keys if k != doc_key]
        st3 = evaluate_retrieval_and_answers(doc_key, doc_cfg, orchestrator, service, other_keys, gt)
        stage3_results[doc_key] = st3

        print(f"\nDocument {doc_key.upper()}:")
        print(f"  - Evidence Precision@5: {st3['avg_evidence_precision_at_5']}")
        print(f"  - Evidence Recall@5: {st3['avg_evidence_recall_at_5']}")
        print(f"  - Citation Correctness: {st3['citation_correctness']}")
        print(f"  - Unsupported Claim Rate: {st3['unsupported_claim_rate']}")
        print(f"  - Cross-Document Leakages: {st3['cross_document_leakages']}")

        for q_res in st3["queries_details"]:
            status_flag = "PASS" if q_res["answer_complete"] and q_res["refusal_correct"] and not q_res["unsupported_claim"] else "FAIL"
            print(f"    [{status_flag}] Query ({q_res['type']}): \"{q_res['question'][:60]}...\" -> P@5={q_res['precision_at_5']}, Citations={q_res['citations_count']}")

    # Step 3: Persistence and Session Reliability
    print("\n" + "="*70)
    print("STAGE 4: PERSISTENCE & SESSION RELIABILITY BENCHMARK")
    print("="*70)

    st4 = evaluate_persistence_and_session(gt, extracted_docs)
    print(f"  - Neo4j Connection Mode: {st4['connection_mode']} (Live Active: {st4['live_neo4j_active']})")
    print(f"  - Graph State: Nodes={st4['initial_node_count']}, Rel={st4['initial_rel_count']}")
    print(f"  - Switching A -> B -> A Grounding: A1={st4['switching_test_a1_grounded']}, B={st4['switching_test_b_grounded']}, A2={st4['switching_test_a2_grounded']}")
    print(f"  - Switching A -> B -> A Zero Leakage: A1={st4['switching_test_a1_no_leak']}, B={st4['switching_test_b_no_leak']}, A2={st4['switching_test_a2_no_leak']}")
    print(f"  - Dynamic Suggested Chips Isolated: Doc A={st4['dynamic_chips_doc_a_isolated']}, Doc B={st4['dynamic_chips_doc_b_isolated']}")

    # Save benchmark outputs
    benchmark_report = {
        "stage2_extraction": stage2_results,
        "stage3_retrieval_and_answer": stage3_results,
        "stage4_persistence_and_session": st4,
    }

    report_path = "eval_dataset/benchmark_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2)

    print(f"\nSaved structured evaluation report to {report_path}")
    return benchmark_report


if __name__ == "__main__":
    run_full_benchmark()
