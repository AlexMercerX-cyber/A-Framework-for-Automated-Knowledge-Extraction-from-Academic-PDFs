"""
Tests for semantic chunker and normalizer.
"""

import pytest

from src.chunking.semantic_chunker import SemanticChunker
from src.chunking.normalizer import TextNormalizer
from src.models import ParsedPaper, PaperMetadata, PaperSection, SectionType


class TestTextNormalizer:
    """Test text normalization."""

    def setup_method(self):
        self.normalizer = TextNormalizer()

    def test_normalize_unicode(self):
        text = "\u201cHello\u201d \u2013 World"
        result = self.normalizer.normalize(text)
        assert '"Hello"' in result
        assert "-" in result

    def test_repair_hyphens(self):
        text = "This is a multi-\nline word."
        result = self.normalizer.normalize(text)
        assert "multiline" in result

    def test_normalize_whitespace(self):
        text = "Hello   World\n\n\n\nTest"
        result = self.normalizer.normalize(text)
        assert "Hello World" in result

    def test_normalize_apa_citations(self):
        text = "As shown by (Smith, 2020) and (Jones & Brown, 2021)"
        result = self.normalizer.normalize(text)
        assert "[Smith, 2020]" in result
        assert "[Jones & Brown, 2021]" in result

    def test_ligature_replacement(self):
        text = "The eﬃcient ﬁlter for ﬂuid"
        result = self.normalizer.normalize(text)
        assert "efficient" in result
        assert "filter" in result
        assert "fluid" in result


class TestSemanticChunker:
    """Test semantic chunking."""

    def setup_method(self):
        self.chunker = SemanticChunker(chunk_size=200, chunk_overlap=50, min_chunk_size=20)

    def test_chunk_simple_paper(self):
        paper = ParsedPaper(
            paper_id="test123",
            file_path="/test.pdf",
            metadata=PaperMetadata(title="Test Paper"),
            sections=[
                PaperSection(
                    section_type=SectionType.ABSTRACT,
                    heading="Abstract",
                    content="This is a short abstract about our research findings.",
                    page_numbers=[1],
                ),
                PaperSection(
                    section_type=SectionType.INTRODUCTION,
                    heading="Introduction",
                    content="This is the introduction. " * 20,
                    page_numbers=[1, 2],
                ),
            ],
        )

        chunks = self.chunker.chunk_paper(paper)
        assert len(chunks) > 0

        # Check chunk properties
        for chunk in chunks:
            assert chunk.paper_id == "test123"
            assert chunk.content
            assert chunk.chunk_id

    def test_skip_references(self):
        paper = ParsedPaper(
            paper_id="test456",
            file_path="/test.pdf",
            sections=[
                PaperSection(
                    section_type=SectionType.REFERENCES,
                    heading="References",
                    content="[1] Smith et al. (2020). Some paper title.",
                    page_numbers=[10],
                ),
            ],
        )

        chunks = self.chunker.chunk_paper(paper)
        assert len(chunks) == 0  # References should be skipped

    def test_parent_content(self):
        paper = ParsedPaper(
            paper_id="test789",
            file_path="/test.pdf",
            sections=[
                PaperSection(
                    section_type=SectionType.METHODOLOGY,
                    heading="Methods",
                    content="We used a novel approach to solve the problem. " * 5,
                    page_numbers=[3],
                ),
            ],
        )

        chunks = self.chunker.chunk_paper(paper)
        for chunk in chunks:
            assert chunk.parent_content  # Should have parent

    def test_split_sentences(self):
        sentences = SemanticChunker._split_sentences(
            "Hello world. This is a test. Dr. Smith said so. Final sentence."
        )
        assert len(sentences) >= 2
        # "Dr." should not cause a split
        assert any("Dr." in s for s in sentences)

    def test_table_to_text(self):
        table = {
            "headers": ["Name", "Value"],
            "rows": [["A", "1"], ["B", "2"]],
        }
        text = SemanticChunker._table_to_text(table)
        assert "Name" in text
        assert "Value" in text
        assert "A" in text
