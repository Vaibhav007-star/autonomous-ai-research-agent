"""Tests for Autonomous AI Research Agent."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health() -> None:
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_research_mission_when_indexed() -> None:
    proc_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    if not (proc_dir / "tfidf_matrix.npz").exists():
        return

    client = TestClient(app)
    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["total_papers"] == 7241

    res = client.post(
        "/api/research/run",
        json={"goal": "evolution of neural network optimization and regularization"},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["plan"]) == 4
    assert data["evaluation"]["subquery_coverage"] == 1.0
    assert data["evaluation"]["faithfulness"] > 0.8
    assert len(data["evidence"]) >= 4
