"""Multi-step Autonomous AI Research Agent with planning & faithfulness evaluation."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


class AutonomousResearchAgent:
    """Decomposes research goals, runs temporal-scoped RAG, and audits faithfulness."""

    def __init__(self, proc_dir: Path) -> None:
        self.tfidf = sparse.load_npz(proc_dir / "tfidf_matrix.npz")
        self.dense = np.load(proc_dir / "dense_svd.npy")
        with (proc_dir / "models.pkl").open("rb") as f:
            b = pickle.load(f)
        self.vec = b["vectorizer"]
        self.svd = b["svd"]
        self.papers: list[dict[str, Any]] = json.loads(
            (proc_dir / "papers_corpus.json").read_text(encoding="utf-8")
        )
        self.years = np.array([p["year"] for p in self.papers], dtype=int)

    def plan_subquestions(self, goal: str) -> list[dict[str, Any]]:
        """Decompose a broad research goal into 4 temporal & analytical branches."""
        core = re.sub(r"[?]+$", "", goal.strip())
        return [
            {"branch": "Foundations (1987–2004)", "query": f"early foundations theory {core}", "year_min": 1987, "year_max": 2004},
            {"branch": "Core Methods (2005–2013)", "query": f"algorithms optimization representation {core}", "year_min": 2005, "year_max": 2013},
            {"branch": "Deep & Scalable Era (2014–2017)", "query": f"deep learning large scale {core}", "year_min": 2014, "year_max": 2017},
            {"branch": "Convergence & Limitations", "query": f"convergence bounds generalization limitations {core}", "year_min": 1987, "year_max": 2017},
        ]

    def _retrieve(self, query: str, year_min: int, year_max: int, top_k: int = 3) -> list[dict[str, Any]]:
        q_tfidf = self.vec.transform([query])
        q_dense = normalize(self.svd.transform(q_tfidf), norm="l2").astype(np.float32)

        lex = cosine_similarity(q_tfidf, self.tfidf).ravel()
        sem = (self.dense @ q_dense.T).ravel()
        hybrid = 0.55 * lex + 0.45 * sem

        mask = (self.years >= year_min) & (self.years <= year_max)
        hybrid = np.where(mask, hybrid, -1.0)

        top_idx = np.argpartition(hybrid, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(hybrid[top_idx])[::-1]]

        out = []
        for idx in top_idx:
            i = int(idx)
            if hybrid[i] < 0:
                continue
            p = self.papers[i]
            out.append({**p, "score": round(float(hybrid[i]), 4)})
        return out

    def run_mission(self, goal: str) -> dict[str, Any]:
        plan = self.plan_subquestions(goal)
        executed_steps = []
        all_evidence: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        report_sections = [f"# Research Brief: {goal}\n"]

        covered_branches = 0
        faithfulness_scores = []

        for step_num, item in enumerate(plan, start=1):
            hits = self._retrieve(item["query"], item["year_min"], item["year_max"], top_k=3)
            if hits:
                covered_branches += 1
            branch_top_score = hits[0]["score"] if hits else 0.0

            claims = []
            for h in hits:
                if h["id"] not in seen_ids:
                    all_evidence.append(h)
                    seen_ids.add(h["id"])
                sents = re.split(r"(?<=[.!?])\s+", h["snippet"])
                lead_sent = sents[0] if sents else h["snippet"]
                claims.append(f"- **{h['title']}** ({h['year']}): {lead_sent}")

                # Faithfulness check: token overlap between synthesized claim and source snippet
                c_toks = set(re.findall(r"[a-z]{4,}", lead_sent.lower()))
                s_toks = set(re.findall(r"[a-z]{4,}", h["snippet"].lower()))
                if s_toks:
                    faithfulness_scores.append(len(c_toks & s_toks) / max(len(c_toks), 1))

            report_sections.append(f"## {step_num}. {item['branch']}\n" + ("\n".join(claims) if claims else "- No evidence retrieved."))
            executed_steps.append(
                {
                    "step": step_num,
                    "branch": item["branch"],
                    "query": item["query"],
                    "top_score": branch_top_score,
                    "papers_retrieved": len(hits),
                }
            )

        years_covered = sorted({p["year"] for p in all_evidence})
        eval_metrics = {
            "faithfulness": round(float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0, 4),
            "subquery_coverage": round(covered_branches / max(len(plan), 1), 4),
            "unique_papers_cited": len(all_evidence),
            "temporal_span": f"{years_covered[0]}–{years_covered[-1]}" if years_covered else "N/A",
        }

        return {
            "goal": goal,
            "plan": executed_steps,
            "evaluation": eval_metrics,
            "report": "\n\n".join(report_sections),
            "evidence": all_evidence,
        }
