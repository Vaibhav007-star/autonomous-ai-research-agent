# Autonomous AI Research Agent

> Roadmap #43 (Portfolio-Level 20–40 LPA, Priority 5/5) — Multi-step autonomous research agent over **7,241 real NeurIPS papers (1987–2017)** from Kaggle (`benhamner/nips-papers`), with temporal sub-query planning, automated citation faithfulness evaluation, and a **Three.js 3D Temporal Knowledge Graph**.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.corpus_builder
uvicorn app:app --host 127.0.0.1 --port 8004
```

## Run Tests
```bash
python -m pytest -v
```
