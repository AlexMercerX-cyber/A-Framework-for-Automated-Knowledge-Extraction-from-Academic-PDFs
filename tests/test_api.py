"""
Tests for the FastAPI server.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from src.api.server import app


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoints:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "ScholarPipe" in response.text


class TestUploadEndpoints:
    def test_upload_non_pdf(self, client):
        """Test that non-PDF files are rejected."""
        response = client.post(
            "/api/upload",
            files={"file": ("test.txt", b"Hello world", "text/plain")},
        )
        assert response.status_code == 400
        assert "PDF" in response.json()["detail"]


class TestQueryEndpoints:
    @patch("src.api.server.get_pipeline")
    def test_query(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.ask.return_value = {
            "answer": "Test answer",
            "citations": [],
            "confidence": 0.8,
            "follow_up_questions": [],
        }
        mock_pipeline.return_value = mock_instance

        response = client.post(
            "/api/query",
            json={"question": "What is the methodology?"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data


class TestPaperEndpoints:
    @patch("src.api.server.get_pipeline")
    def test_list_papers(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.list_papers.return_value = []
        mock_pipeline.return_value = mock_instance

        response = client.get("/api/papers")
        assert response.status_code == 200

    @patch("src.api.server.get_pipeline")
    def test_get_paper_not_found(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.get_paper.return_value = None
        mock_pipeline.return_value = mock_instance

        response = client.get("/api/papers/nonexistent")
        assert response.status_code == 404


class TestChatEndpoints:
    @patch("src.api.server.get_pipeline")
    def test_create_session(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.create_session.return_value = "abc123"
        mock_pipeline.return_value = mock_instance

        response = client.post(
            "/api/chat/session",
            json={"paper_ids": []},
        )
        assert response.status_code == 200
        assert "session_id" in response.json()


class TestKGEndpoints:
    @patch("src.api.server.get_pipeline")
    def test_kg_stats(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.get_kg_stats.return_value = {
            "total_entities": 0,
            "total_relations": 0,
        }
        mock_pipeline.return_value = mock_instance

        response = client.get("/api/kg/stats")
        assert response.status_code == 200

    @patch("src.api.server.get_pipeline")
    def test_kg_search(self, mock_pipeline, client):
        mock_instance = MagicMock()
        mock_instance.search_entities.return_value = []
        mock_pipeline.return_value = mock_instance

        response = client.post(
            "/api/kg/search",
            json={"query": "graphene"},
        )
        assert response.status_code == 200
