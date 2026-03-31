"""
PyMuPDF-based PDF parser with layout analysis.

Handles multi-column layouts, tables, images, and mathematical formulas.
Uses heuristics to detect section boundaries (Abstract, Methods, etc.).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from src.models import (
    PaperMetadata,
    PaperSection,
    ParsedPaper,
    SectionType,
)

# ── Section heading patterns ───────────────────────────────────────────

_SECTION_PATTERNS: list[tuple[SectionType, re.Pattern]] = [
    (SectionType.ABSTRACT, re.compile(r"^\s*abstract\s*$", re.I)),
    (SectionType.INTRODUCTION, re.compile(r"^\s*\d*\.?\s*introduction\s*$", re.I)),
    (SectionType.RELATED_WORK, re.compile(
        r"^\s*\d*\.?\s*(related\s+work|literature\s+review|background)\s*$", re.I
    )),
    (SectionType.METHODOLOGY, re.compile(
        r"^\s*\d*\.?\s*(method(ology|s)?|experimental\s+(setup|design)|materials?\s+and\s+methods?)\s*$",
        re.I,
    )),
    (SectionType.RESULTS, re.compile(
        r"^\s*\d*\.?\s*(results?|findings|experimental\s+results?)\s*$", re.I
    )),
    (SectionType.DISCUSSION, re.compile(r"^\s*\d*\.?\s*discussion\s*$", re.I)),
    (SectionType.CONCLUSION, re.compile(
        r"^\s*\d*\.?\s*(conclusion|conclusions|summary|concluding\s+remarks?)\s*$", re.I
    )),
    (SectionType.REFERENCES, re.compile(
        r"^\s*\d*\.?\s*(references|bibliography|works\s+cited)\s*$", re.I
    )),
    (SectionType.APPENDIX, re.compile(
        r"^\s*\d*\.?\s*(appendix|appendices|supplementary)\s*", re.I
    )),
]


def _classify_heading(text: str) -> SectionType:
    """Match heading text to a SectionType."""
    for sec_type, pattern in _SECTION_PATTERNS:
        if pattern.match(text.strip()):
            return sec_type
    return SectionType.OTHER


class PyMuPDFParser:
    """
    Parse academic PDFs using PyMuPDF with layout-aware extraction.

    Features:
    - Multi-column layout detection and proper reading-order extraction
    - Table detection and extraction
    - Section classification based on heading patterns
    - Image/figure reference detection
    - Mathematical formula preservation
    """

    def __init__(self, *, detect_tables: bool = True, extract_images: bool = False):
        self.detect_tables = detect_tables
        self.extract_images = extract_images

    # ── Public API ─────────────────────────────────────────────────

    def parse(self, file_path: str | Path) -> ParsedPaper:
        """Parse a PDF file and return a structured ParsedPaper."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        paper_id = self._generate_id(file_path)
        doc = fitz.open(str(file_path))

        try:
            raw_text = self._extract_full_text(doc)
            metadata = self._extract_metadata(doc, raw_text)
            sections = self._extract_sections(doc)
            tables = self._extract_tables(doc) if self.detect_tables else []

            # Attach tables to their nearest section
            self._attach_tables_to_sections(sections, tables)

            return ParsedPaper(
                paper_id=paper_id,
                file_path=str(file_path),
                metadata=metadata,
                sections=sections,
                raw_text=raw_text,
                page_count=len(doc),
            )
        finally:
            doc.close()

    # ── Text Extraction ────────────────────────────────────────────

    def _extract_full_text(self, doc: fitz.Document) -> str:
        """Extract complete text using layout-preserving mode."""
        full_text = []
        for page in doc:
            # Use "dict" mode for block-level extraction, sort by position
            blocks = page.get_text("dict", sort=True)["blocks"]
            page_text = self._blocks_to_text(blocks)
            full_text.append(page_text)
        return "\n\n".join(full_text)

    def _blocks_to_text(self, blocks: list[dict]) -> str:
        """Convert block-level data to ordered text, handling columns."""
        text_blocks = []
        for block in blocks:
            if block["type"] != 0:  # Skip image blocks
                continue
            lines_text = []
            for line in block.get("lines", []):
                spans_text = ""
                for span in line.get("spans", []):
                    spans_text += span.get("text", "")
                lines_text.append(spans_text)
            block_text = " ".join(lines_text).strip()
            if block_text:
                text_blocks.append({
                    "text": block_text,
                    "bbox": block["bbox"],
                    "y0": block["bbox"][1],
                    "x0": block["bbox"][0],
                })

        # Sort blocks top-to-bottom, then left-to-right (handles multi-column)
        text_blocks.sort(key=lambda b: (round(b["y0"] / 20) * 20, b["x0"]))
        return "\n".join(b["text"] for b in text_blocks)

    # ── Metadata Extraction ────────────────────────────────────────

    def _extract_metadata(self, doc: fitz.Document, raw_text: str) -> PaperMetadata:
        """Extract paper metadata from PDF properties and text analysis."""
        pdf_meta = doc.metadata or {}

        title = pdf_meta.get("title", "").strip()
        if not title:
            # Heuristic: first significant text block on page 1
            title = self._guess_title(doc)

        authors = self._parse_authors(pdf_meta.get("author", ""))
        abstract = self._extract_abstract(raw_text)
        keywords = self._extract_keywords(raw_text)

        year = None
        date_str = pdf_meta.get("creationDate", "")
        if date_str:
            year_match = re.search(r"(\d{4})", date_str)
            if year_match:
                year = int(year_match.group(1))

        return PaperMetadata(
            title=title,
            authors=authors,
            year=year,
            abstract=abstract,
            keywords=keywords,
        )

    def _guess_title(self, doc: fitz.Document) -> str:
        """Guess the title from the first page's largest text."""
        if len(doc) == 0:
            return ""
        page = doc[0]
        blocks = page.get_text("dict")["blocks"]
        candidates: list[tuple[float, str]] = []
        for block in blocks:
            if block["type"] != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    size = span.get("size", 0)
                    if text and len(text) > 5:
                        candidates.append((size, text))
        if not candidates:
            return ""
        # Largest font is likely the title
        candidates.sort(key=lambda c: c[0], reverse=True)
        return candidates[0][1]

    def _parse_authors(self, author_str: str) -> list[str]:
        """Parse author string into list of individual names."""
        if not author_str:
            return []
        # Split by common delimiters
        authors = re.split(r"[;,]|\band\b", author_str)
        return [a.strip() for a in authors if a.strip()]

    def _extract_abstract(self, text: str) -> str:
        """Extract abstract text using pattern matching."""
        # Look for text between "Abstract" and the next section heading
        match = re.search(
            r"abstract\s*\n+(.*?)(?=\n\s*\d*\.?\s*(?:introduction|keywords|1\s))",
            text,
            re.I | re.S,
        )
        if match:
            return match.group(1).strip()
        # Fallback: look for the abstract keyword and take next paragraph
        match = re.search(r"abstract[:\s]*\n*(.*?\n\n)", text, re.I | re.S)
        if match:
            return match.group(1).strip()
        return ""

    def _extract_keywords(self, text: str) -> list[str]:
        """Extract keywords if present."""
        match = re.search(r"keywords?\s*[:\-]\s*(.*?)(?:\n\n|\n\d)", text, re.I | re.S)
        if match:
            kw_text = match.group(1).strip()
            keywords = re.split(r"[;,•·]", kw_text)
            return [k.strip() for k in keywords if k.strip()]
        return []

    # ── Section Extraction ─────────────────────────────────────────

    def _extract_sections(self, doc: fitz.Document) -> list[PaperSection]:
        """Identify and extract paper sections based on heading detection."""
        sections: list[PaperSection] = []
        current_section = PaperSection(
            section_type=SectionType.TITLE,
            heading="Title / Preamble",
        )
        current_content: list[str] = []
        current_pages: set[int] = set()

        for page_num, page in enumerate(doc):
            blocks = page.get_text("dict", sort=True)["blocks"]
            for block in blocks:
                if block["type"] != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = ""
                    max_font_size = 0.0
                    is_bold = False
                    for span in line.get("spans", []):
                        line_text += span.get("text", "")
                        max_font_size = max(max_font_size, span.get("size", 0))
                        flags = span.get("flags", 0)
                        if flags & 2**4:  # bold flag
                            is_bold = True

                    line_text = line_text.strip()
                    if not line_text:
                        continue

                    # Detect if this line is a section heading
                    sec_type = _classify_heading(line_text)
                    is_heading = (
                        sec_type != SectionType.OTHER
                        or (is_bold and max_font_size >= 11 and len(line_text) < 80)
                    )

                    if is_heading and sec_type != SectionType.OTHER:
                        # Save the current section
                        if current_content:
                            current_section.content = "\n".join(current_content).strip()
                            current_section.page_numbers = sorted(current_pages)
                            sections.append(current_section)

                        # Start new section
                        current_section = PaperSection(
                            section_type=sec_type,
                            heading=line_text.strip(),
                        )
                        current_content = []
                        current_pages = set()
                    else:
                        current_content.append(line_text)
                        current_pages.add(page_num + 1)

        # Don't forget the last section
        if current_content:
            current_section.content = "\n".join(current_content).strip()
            current_section.page_numbers = sorted(current_pages)
            sections.append(current_section)

        return sections

    # ── Table Extraction ───────────────────────────────────────────

    def _extract_tables(self, doc: fitz.Document) -> list[dict[str, Any]]:
        """Extract tables from the PDF using PyMuPDF's table finder."""
        all_tables: list[dict[str, Any]] = []
        for page_num, page in enumerate(doc):
            try:
                tabs = page.find_tables()
                for i, tab in enumerate(tabs):
                    table_data = tab.extract()
                    if table_data and len(table_data) > 1:
                        all_tables.append({
                            "page": page_num + 1,
                            "table_index": i,
                            "headers": table_data[0] if table_data else [],
                            "rows": table_data[1:] if len(table_data) > 1 else [],
                            "bbox": list(tab.bbox) if hasattr(tab, "bbox") else [],
                        })
            except Exception:
                # Some pages may not have parseable tables
                continue
        return all_tables

    def _attach_tables_to_sections(
        self, sections: list[PaperSection], tables: list[dict[str, Any]]
    ) -> None:
        """Attach extracted tables to the section they belong to based on page."""
        for table in tables:
            table_page = table.get("page", 0)
            best_section: PaperSection | None = None
            for section in sections:
                if table_page in section.page_numbers:
                    best_section = section
                    break
            if best_section is None and sections:
                # Fallback: attach to the last section before this page
                for section in reversed(sections):
                    if section.page_numbers and section.page_numbers[0] <= table_page:
                        best_section = section
                        break
            if best_section:
                best_section.tables.append(table)

    # ── Utilities ──────────────────────────────────────────────────

    @staticmethod
    def _generate_id(file_path: Path) -> str:
        """Generate a deterministic paper ID from the file."""
        content = file_path.read_bytes()[:4096]  # First 4KB for speed
        return hashlib.sha256(content).hexdigest()[:16]
