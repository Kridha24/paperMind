"""Shared Pytest Fixtures for ResearchGraph AI Test Suite."""

import os
os.environ["USE_MOCK_FALLBACK"] = "true"

import json
import pytest
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor


@pytest.fixture(scope="session")
def parsed_benchmark_docs():
    """Parse benchmark documents once per test session for test reuse."""
    parser = PDFParser()
    extractor = ResearchEntityExtractor()
    docs = {}

    with open("eval_dataset/ground_truth.json", "r", encoding="utf-8") as f:
        gt = json.load(f)

    for doc_key in ["memgpt", "cybersecurity", "genomics"]:
        cfg = gt["documents"][doc_key]
        with open(cfg["file_path"], "rb") as f:
            pdf_bytes = f.read()
        parsed = parser.extract_from_bytes(pdf_bytes, filename=cfg["file_path"])
        extracted = extractor.extract_entities(
            text=parsed["full_text"],
            title_hint=parsed["title"],
            pages=parsed["pages"],
            doc_id=cfg["doc_id"]
        )
        docs[doc_key] = {
            "parsed": parsed,
            "extracted": extracted,
            "cfg": cfg,
            "doc_id": cfg["doc_id"]
        }

    return docs
