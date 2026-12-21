"""PDF Parser module using PyMuPDF (fitz) for ResearchGraph AI.
Extracts clean text, metadata, and structural sections from research PDFs.
"""

import logging
from typing import Dict, Any, List
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


class PDFParser:
    """Extracts text, metadata, and document structure from PDF bytes or files."""

    @staticmethod
    def extract_from_bytes(pdf_bytes: bytes, filename: str = "uploaded_paper.pdf") -> Dict[str, Any]:
        """Parse PDF document from raw byte stream with validation and multi-column sorting."""
        if not pdf_bytes or len(pdf_bytes) == 0:
            raise ValueError("Uploaded file is empty (0 bytes).")

        # Maximum file size constraint: 50MB
        if len(pdf_bytes) > 50 * 1024 * 1024:
            raise ValueError("Uploaded PDF exceeds the maximum supported file size of 50MB.")

        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            num_pages = len(doc)
            if num_pages == 0:
                doc.close()
                raise ValueError("The uploaded PDF has 0 pages.")

            pages_text = []

            for page_num in range(num_pages):
                page = doc.load_page(page_num)
                page_rect = page.rect
                mid_x = page_rect.width / 2.0

                raw_blocks = page.get_text("blocks")
                text_blocks = [b for b in raw_blocks if len(b) > 4 and isinstance(b[4], str) and b[4].strip()]

                # Multi-column geometric reading order sort:
                # Sort blocks by column layout (header/spans -> left column -> right column)
                def block_sort_key(b):
                    x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
                    # Page 1 top header area is always part of header banner
                    if page_num == 0 and y0 < page_rect.height * 0.28:
                        return (0, y0, x0)
                    is_spanning = (x1 - x0) > page_rect.width * 0.48 or (x0 < mid_x - 30 and x1 > mid_x + 30)
                    if is_spanning:
                        if y0 < page_rect.height * 0.35:
                            return (0, y0, x0)
                        return (3, y0, x0)
                    if x1 <= mid_x + 30:
                        return (1, y0, x0)
                    return (2, y0, x0)

                sorted_blocks = sorted(text_blocks, key=block_sort_key)
                block_texts = [b[4].strip() for b in sorted_blocks if b[4].strip()]
                ordered_page_text = "\n\n".join(block_texts) if block_texts else page.get_text("text")

                pages_text.append({
                    "page": page_num + 1,
                    "text": ordered_page_text,
                    "blocks": block_texts,
                })

            full_text = "\n\n".join([p["text"] for p in pages_text]).strip()

            # Detect scanned or image-only documents
            if len(full_text) < 50:
                has_images = any(len(page.get_images()) > 0 for page in doc)
                doc.close()
                if has_images:
                    raise ValueError(
                        "Scanned or image-only PDF detected. This document contains image pages but lacks "
                        "an embedded text layer. Optical Character Recognition (OCR) is required."
                    )
                raise ValueError(
                    "The uploaded PDF contains no extractable text. Scanned images or empty documents are not supported."
                )

            metadata = doc.metadata or {}

            # Attempt title heuristic if doc metadata is blank
            title = metadata.get("title") or ""
            if not title and pages_text:
                first_lines = [l.strip() for l in pages_text[0]["text"].split("\n") if l.strip()]
                if first_lines:
                    title = first_lines[0]

            if not title:
                title = filename.replace(".pdf", "").replace("_", " ").title()

            doc.close()

            return {
                "filename": filename,
                "title": title,
                "author": metadata.get("author", "Unknown"),
                "num_pages": num_pages,
                "full_text": full_text,
                "pages": pages_text,
            }
        except ValueError:
            raise
        except Exception as e:
            logger.error("Failed to parse PDF document: %s", str(e))
            raise ValueError(f"Corrupted or invalid PDF file: {str(e)}")
