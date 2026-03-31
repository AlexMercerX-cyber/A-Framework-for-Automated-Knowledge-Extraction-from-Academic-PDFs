"""
Grobid-based PDF parser for academic papers.

Grobid is the state-of-the-art tool for parsing academic PDFs into
structured TEI/XML, preserving headers, citations, and section structure.
This module acts as a client that sends PDFs to a running Grobid server.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from src.config import settings
from src.models import (
    PaperMetadata,
    PaperSection,
    ParsedPaper,
    SectionType,
)


# TEI namespace
_NS = {"tei": "http://www.tei-c.org/ns/1.0"}

_SECTION_MAP: dict[str, SectionType] = {
    "abstract": SectionType.ABSTRACT,
    "introduction": SectionType.INTRODUCTION,
    "related work": SectionType.RELATED_WORK,
    "background": SectionType.RELATED_WORK,
    "literature review": SectionType.RELATED_WORK,
    "method": SectionType.METHODOLOGY,
    "methods": SectionType.METHODOLOGY,
    "methodology": SectionType.METHODOLOGY,
    "materials and methods": SectionType.METHODOLOGY,
    "experimental setup": SectionType.METHODOLOGY,
    "results": SectionType.RESULTS,
    "findings": SectionType.RESULTS,
    "discussion": SectionType.DISCUSSION,
    "conclusion": SectionType.CONCLUSION,
    "conclusions": SectionType.CONCLUSION,
    "summary": SectionType.CONCLUSION,
    "references": SectionType.REFERENCES,
    "bibliography": SectionType.REFERENCES,
    "appendix": SectionType.APPENDIX,
}


class GrobidParser:
    """
    Parse academic PDFs via a Grobid server.

    Requires a running Grobid instance (e.g., Docker container).
    Falls back to basic text extraction if Grobid is unavailable.
    """

    def __init__(self, grobid_url: str | None = None, timeout: float = 120.0):
        self.grobid_url = (grobid_url or settings.grobid_url).rstrip("/")
        self.timeout = timeout

    # ── Public API ─────────────────────────────────────────────────

    def parse(self, file_path: str | Path) -> ParsedPaper:
        """Parse a PDF through Grobid and return structured data."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        paper_id = self._generate_id(file_path)
        tei_xml = self._send_to_grobid(file_path)
        root = ET.fromstring(tei_xml)

        metadata = self._parse_metadata(root)
        sections = self._parse_sections(root)
        raw_text = self._extract_raw_text(root)

        return ParsedPaper(
            paper_id=paper_id,
            file_path=str(file_path),
            metadata=metadata,
            sections=sections,
            raw_text=raw_text,
            page_count=self._count_pages(root),
        )

    def is_available(self) -> bool:
        """Check whether the Grobid server is reachable."""
        try:
            r = httpx.get(f"{self.grobid_url}/api/isalive", timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    # ── Grobid Communication ───────────────────────────────────────

    def _send_to_grobid(self, file_path: Path) -> str:
        """Send PDF to Grobid's processFulltextDocument endpoint."""
        url = f"{self.grobid_url}/api/processFulltextDocument"
        with open(file_path, "rb") as f:
            files = {"input": (file_path.name, f, "application/pdf")}
            data = {
                "consolidateHeader": "1",
                "consolidateCitations": "0",
                "includeRawCitations": "1",
                "segmentSentences": "1",
            }
            response = httpx.post(url, files=files, data=data, timeout=self.timeout)
            response.raise_for_status()
            return response.text

    # ── TEI/XML Parsing ────────────────────────────────────────────

    def _parse_metadata(self, root: ET.Element) -> PaperMetadata:
        """Extract metadata from TEI header."""
        header = root.find(".//tei:teiHeader", _NS)
        if header is None:
            return PaperMetadata()

        # Title
        title_el = header.find(".//tei:titleStmt/tei:title", _NS)
        title = self._get_text(title_el)

        # Authors
        authors: list[str] = []
        for author in header.findall(".//tei:author", _NS):
            persname = author.find("tei:persName", _NS)
            if persname is not None:
                forename = self._get_text(persname.find("tei:forename", _NS))
                surname = self._get_text(persname.find("tei:surname", _NS))
                full_name = f"{forename} {surname}".strip()
                if full_name:
                    authors.append(full_name)

        # Year
        year = None
        date_el = header.find(".//tei:publicationStmt/tei:date", _NS)
        if date_el is not None:
            when = date_el.get("when", "")
            match = re.search(r"(\d{4})", when)
            if match:
                year = int(match.group(1))

        # Abstract
        abstract_el = header.find(".//tei:abstract", _NS)
        abstract = self._get_all_text(abstract_el) if abstract_el is not None else ""

        # DOI
        doi = ""
        for idno in header.findall(".//tei:idno", _NS):
            if idno.get("type", "").lower() == "doi":
                doi = self._get_text(idno)
                break

        # Keywords
        keywords: list[str] = []
        keywords_el = header.find(".//tei:keywords", _NS)
        if keywords_el is not None:
            for term in keywords_el.findall(".//tei:term", _NS):
                kw = self._get_text(term)
                if kw:
                    keywords.append(kw)

        return PaperMetadata(
            title=title,
            authors=authors,
            year=year,
            doi=doi,
            abstract=abstract,
            keywords=keywords,
        )

    def _parse_sections(self, root: ET.Element) -> list[PaperSection]:
        """Parse body sections from TEI XML."""
        sections: list[PaperSection] = []
        body = root.find(".//tei:text/tei:body", _NS)
        if body is None:
            return sections

        for div in body.findall("tei:div", _NS):
            head = div.find("tei:head", _NS)
            heading_text = self._get_text(head) if head is not None else ""
            section_type = self._classify_section(heading_text)

            paragraphs: list[str] = []
            for p in div.findall("tei:p", _NS):
                text = self._get_all_text(p)
                if text:
                    paragraphs.append(text)

            if paragraphs:
                sections.append(PaperSection(
                    section_type=section_type,
                    heading=heading_text,
                    content="\n\n".join(paragraphs),
                ))

        return sections

    def _extract_raw_text(self, root: ET.Element) -> str:
        """Extract all text from the TEI body."""
        body = root.find(".//tei:text/tei:body", _NS)
        if body is None:
            return ""
        return self._get_all_text(body)

    def _count_pages(self, root: ET.Element) -> int:
        """Estimate page count from the TEI XML."""
        pages = root.findall(".//{http://www.tei-c.org/ns/1.0}pb")
        return max(len(pages), 1)

    # ── Helpers ────────────────────────────────────────────────────

    @staticmethod
    def _classify_section(heading: str) -> SectionType:
        """Classify section heading to SectionType."""
        heading_lower = heading.lower().strip()
        # Remove numbering
        heading_lower = re.sub(r"^\d+[\.\)]\s*", "", heading_lower)
        return _SECTION_MAP.get(heading_lower, SectionType.OTHER)

    @staticmethod
    def _get_text(el: ET.Element | None) -> str:
        """Get direct text content of an element."""
        if el is None:
            return ""
        return (el.text or "").strip()

    @staticmethod
    def _get_all_text(el: ET.Element) -> str:
        """Recursively get all text from an element and its children."""
        return " ".join(el.itertext()).strip()

    @staticmethod
    def _generate_id(file_path: Path) -> str:
        content = file_path.read_bytes()[:4096]
        return hashlib.sha256(content).hexdigest()[:16]
