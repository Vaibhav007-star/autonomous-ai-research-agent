"""FastAPI backend for Autonomous AI Research Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.research_agent import AutonomousResearchAgent

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(title="Autonomous AI Research Agent", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_AGENT: AutonomousResearchAgent | None = None


def get_agent() -> AutonomousResearchAgent:
    global _AGENT
    if _AGENT is None:
        if not (PROC_DIR / "tfidf_matrix.npz").exists():
            raise HTTPException(status_code=503, detail="Corpus index not built yet.")
        _AGENT = AutonomousResearchAgent(PROC_DIR)
    return _AGENT


class MissionRequest(BaseModel):
    goal: str = Field(..., min_length=4, max_length=600)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/metrics")
def get_metrics() -> Any:
    return json.loads((PROC_DIR / "metrics.json").read_text(encoding="utf-8"))


@app.get("/api/manifold")
def get_manifold() -> Any:
    return json.loads((PROC_DIR / "manifold_sample.json").read_text(encoding="utf-8"))


@app.post("/api/research/run")
def run_research(req: MissionRequest) -> dict[str, Any]:
    return get_agent().run_mission(req.goal)
