"""
Tests for PDF parsers.
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.parsers.pymupdf_parser import PyMuPDFParser, _classify_heading
from src.models import SectionType


class TestClassifyHeading:
    """Test section heading classification."""

    def test_abstract(self):
        assert _classify_heading("Abstract") == SectionType.ABSTRACT
        assert _classify_heading("ABSTRACT") == SectionType.ABSTRACT
        assert _classify_heading("  abstract  ") == SectionType.ABSTRACT

    def test_introduction(self):
        assert _classify_heading("Introduction") == SectionType.INTRODUCTION
        assert _classify_heading("1. Introduction") == SectionType.INTRODUCTION
        assert _classify_heading("1 Introduction") == SectionType.INTRODUCTION

    def test_methodology(self):
        assert _classify_heading("Methodology") == SectionType.METHODOLOGY
        assert _classify_heading("Methods") == SectionType.METHODOLOGY
        assert _classify_heading("2. Materials and Methods") == SectionType.METHODOLOGY
        assert _classify_heading("Experimental Setup") == SectionType.METHODOLOGY

    def test_results(self):
        assert _classify_heading("Results") == SectionType.RESULTS
        assert _classify_heading("3. Results") == SectionType.RESULTS
        assert _classify_heading("Experimental Results") == SectionType.RESULTS

    def test_discussion(self):
        assert _classify_heading("Discussion") == SectionType.DISCUSSION

    def test_conclusion(self):
        assert _classify_heading("Conclusion") == SectionType.CONCLUSION
        assert _classify_heading("Conclusions") == SectionType.CONCLUSION
        assert _classify_heading("5. Concluding Remarks") == SectionType.CONCLUSION

    def test_references(self):
        assert _classify_heading("References") == SectionType.REFERENCES
        assert _classify_heading("Bibliography") == SectionType.REFERENCES

    def test_other(self):
        assert _classify_heading("Some Random Heading") == SectionType.OTHER
        assert _classify_heading("") == SectionType.OTHER


class TestPyMuPDFParser:
    """Test PyMuPDF parser."""

    def test_generate_id(self):
        """Test deterministic ID generation."""
        parser = PyMuPDFParser()
        # Create a temporary file to test
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4 test content for ID generation")
            f.flush()
            id1 = parser._generate_id(Path(f.name))
            id2 = parser._generate_id(Path(f.name))
            assert id1 == id2
            assert len(id1) == 16
            Path(f.name).unlink()

    def test_parse_authors(self):
        parser = PyMuPDFParser()
        authors = parser._parse_authors("John Smith; Jane Doe")
        assert len(authors) == 2
        assert "John Smith" in authors
        assert "Jane Doe" in authors

    def test_parse_authors_comma(self):
        parser = PyMuPDFParser()
        authors = parser._parse_authors("John Smith, Jane Doe")
        assert len(authors) == 2

    def test_parse_authors_empty(self):
        parser = PyMuPDFParser()
        assert parser._parse_authors("") == []

    def test_file_not_found(self):
        parser = PyMuPDFParser()
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/path.pdf")
