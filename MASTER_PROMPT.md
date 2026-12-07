# MASTER PROMPT — Autonomous AI Research Agent

## 0. Identity
| Field | Value |
|---|---|
| Roadmap # | 43 |
| Level | Portfolio-Level (20–40 LPA) |
| Priority | 5/5 (⭐⭐⭐⭐⭐) |
| Repo name | `autonomous-ai-research-agent` |
| One-line pitch | Multi-step autonomous research agent that decomposes complex ML questions into sub-queries, executes iterative RAG + temporal trend tools over 30 years of real NeurIPS papers, evaluates citation faithfulness & coverage, and renders a 3D Temporal Knowledge Graph. |

## 1. Dataset (REAL DATA ONLY)
- **Source**: Kaggle `benhamner/nips-papers` (NeurIPS Papers 1987–2017)
- **URL**: https://www.kaggle.com/datasets/benhamner/nips-papers
- **Fetch**: `python scripts/fetch_data.py`

## 2. Architecture
- `src/corpus_builder.py`: Cleans `papers.csv`, builds TF-IDF + 48D TruncatedSVD index + 3D temporal-semantic coordinates (`SVD1 × SVD2 × Year`).
- `src/research_agent.py`: Autonomous multi-step planner & executor:
  1. `plan_subquestions(goal)` — decomposes a broad research goal into 3–4 orthogonal sub-questions (Foundations, Core Methods, Evolution/Scaling, Limitations).
  2. `search_papers(subq, year_range)` — hybrid lexical+semantic retrieval across NeurIPS corpus.
  3. `extract_evidence_and_evaluate(claims, papers)` — computes quantitative **Citation Coverage**, **Faithfulness Score** (sentence-level overlap), and **Temporal Span** (years covered).
  4. `compile_report(goal, plan, trace, eval_scores)` — produces a structured markdown research brief with inline `[Paper ID / Year]` citations.
- `app.py`: FastAPI backend serving `/api/research/run`, `/api/metrics`, `/api/manifold`.
- **UI/UX**: Research Mission Control (`#06090f`) with amber/cyan telemetry, live Multi-Step Agent Plan & Tool-Trace Inspector, Quantitative Faithfulness/Coverage Gauges, and **Three.js 3D Temporal Knowledge Graph** (`Semantic X × Semantic Y × Publication Year Z`).
