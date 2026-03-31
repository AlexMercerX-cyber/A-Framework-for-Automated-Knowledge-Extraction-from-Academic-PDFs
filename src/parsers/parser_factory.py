"""
Parser Factory - selects the best parser based on configuration and availability.
"""

from __future__ import annotations

import structlog

from src.config import settings
from src.parsers.grobid_parser import GrobidParser
from src.parsers.pymupdf_parser import PyMuPDFParser

logger = structlog.get_logger(__name__)


class ParserFactory:
    """Factory that returns the most appropriate PDF parser."""

    @staticmethod
    def get_parser() -> PyMuPDFParser | GrobidParser:
        """
        Return the best available parser.

        Priority:
        1. Grobid (if enabled and server is reachable)
        2. PyMuPDF (always available as fallback)
        """
        if settings.grobid_enabled:
            grobid = GrobidParser()
            if grobid.is_available():
                logger.info("parser.selected", parser="grobid")
                return grobid
            logger.warning("parser.grobid_unavailable", fallback="pymupdf")

        logger.info("parser.selected", parser="pymupdf")
        return PyMuPDFParser()
