"""
Unit tests for the /health endpoint.

These tests use FastAPI's TestClient which runs the app in-process —
no real HTTP server needed, no external dependencies.

Interview talking point:
    "I use TestClient for endpoint tests because it's synchronous, fast,
    and doesn't require a running server. It's the FastAPI-recommended
    approach for unit/integration testing of routes."
"""

from fastapi.testclient import TestClient

from eka.api.main import app
from eka.config import settings

client = TestClient(app)


def test_health_returns_200() -> None:
    """GET /health must return HTTP 200."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_body_has_status_ok() -> None:
    """GET /health body must contain status='ok'."""
    response = client.get("/health")
    assert response.json()["status"] == "ok"


def test_health_body_has_version() -> None:
    """GET /health body must include the app version string."""
    response = client.get("/health")
    data = response.json()
    assert "version" in data
    assert data["version"] == settings.app_version


def test_health_body_has_environment() -> None:
    """GET /health body must include the active environment."""
    response = client.get("/health")
    data = response.json()
    assert "environment" in data
    assert data["environment"] in ("development", "testing", "production")
