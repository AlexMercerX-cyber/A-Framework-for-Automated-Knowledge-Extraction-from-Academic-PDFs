"""
Text Normalizer

Handles normalizing citation styles, cleaning OCR artifacts,
standardizing whitespace, and preparing text for downstream processing.
"""

from __future__ import annotations

import re
import unicodedata


class TextNormalizer:
    """
    Normalize academic text for consistent downstream processing.

    Operations:
    - Unicode normalization (NFC)
    - Whitespace standardization
    - Citation style normalization (APA, IEEE, etc. → uniform format)
    - Hyphenation repair (line-break hyphens)
    - Special character cleanup
    - Mathematical notation preservation
    """

    # ── Citation Patterns ──────────────────────────────────────────

    # IEEE style: [1], [1, 2], [1-3]
    _IEEE_CITE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
    # APA style: (Author, Year), (Author & Author, Year)
    _APA_CITE = re.compile(
        r"\(([A-Z][a-zA-Zà-ÿ]+(?:\s+(?:&|and)\s+[A-Z][a-zA-Zà-ÿ]+)?"
        r"(?:\s+et\s+al\.?)?),?\s*(\d{4}[a-z]?)\)"
    )
    # Numbered superscript: ¹ ² ³ or ^1 ^2
    _SUPERSCRIPT_CITE = re.compile(r"(?:\^|\u00B9|\u00B2|\u00B3|\u2070-\u2079)+(\d+(?:,\s*\d+)*)")

    def normalize(self, text: str) -> str:
        """Apply all normalization steps."""
        text = self._normalize_unicode(text)
        text = self._repair_hyphens(text)
        text = self._normalize_whitespace(text)
        text = self._normalize_citations(text)
        text = self._clean_artifacts(text)
        return text.strip()

    def normalize_light(self, text: str) -> str:
        """Light normalization (whitespace + unicode only)."""
        text = self._normalize_unicode(text)
        text = self._normalize_whitespace(text)
        return text.strip()

    # ── Normalization Steps ────────────────────────────────────────

    @staticmethod
    def _normalize_unicode(text: str) -> str:
        """Apply NFC normalization and fix common encoding issues."""
        text = unicodedata.normalize("NFC", text)
        # Fix common UTF-8 misinterpretations
        replacements = {
            "\u2018": "'", "\u2019": "'",  # Smart quotes
            "\u201C": '"', "\u201D": '"',
            "\u2013": "-", "\u2014": "--",  # Dashes
            "\u00A0": " ",  # Non-breaking space
            "\ufeff": "",   # BOM
            "\u200b": "",   # Zero-width space
            "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",  # Ligatures
            "ﬃ": "ffi", "ﬄ": "ffl",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    @staticmethod
    def _repair_hyphens(text: str) -> str:
        """Rejoin words split across line breaks by hyphens."""
        # Pattern: word- \n word → joined word
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
        return text

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Standardize whitespace while preserving paragraph breaks."""
        # Replace multiple spaces with single space (preserve newlines)
        text = re.sub(r"[^\S\n]+", " ", text)
        # Normalize multiple newlines to double
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove trailing spaces on lines
        text = re.sub(r" +\n", "\n", text)
        return text

    def _normalize_citations(self, text: str) -> str:
        """Convert various citation styles to a uniform format: [Author, Year] or [N]."""
        # Normalize APA citations → [Author, Year]
        text = self._APA_CITE.sub(r"[\1, \2]", text)
        # IEEE citations are already in [N] format, just clean spacing
        text = self._IEEE_CITE.sub(lambda m: "[" + re.sub(r"\s+", "", m.group(1)) + "]", text)
        return text

    @staticmethod
    def _clean_artifacts(text: str) -> str:
        """Remove common OCR / PDF extraction artifacts."""
        # Remove page numbers on their own line
        text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
        # Remove headers/footers that repeat (e.g., journal name)
        # This is a heuristic — repeated short lines
        lines = text.split("\n")
        if len(lines) > 10:
            from collections import Counter
            short_lines = [l.strip() for l in lines if 5 < len(l.strip()) < 60]
            counts = Counter(short_lines)
            repeated = {line for line, count in counts.items() if count >= 3}
            if repeated:
                lines = [l for l in lines if l.strip() not in repeated]
                text = "\n".join(lines)
        return text
