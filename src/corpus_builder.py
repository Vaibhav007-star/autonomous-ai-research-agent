"""Build NeurIPS 1987-2017 hybrid RAG index and 3D temporal-semantic coordinates."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def build_corpus(project_root: Path) -> dict[str, Any]:
    raw_csv = project_root / "data" / "raw" / "nips" / "papers.csv"
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv)
    df["title"] = df["title"].fillna("Untitled").astype(str).str.strip()
    df["abstract"] = df["abstract"].fillna("").astype(str).str.strip()
    df["paper_text"] = df["paper_text"].fillna("").astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(2000).astype(int)
    df["event_type"] = df["event_type"].fillna("Poster").astype(str)

    # Combine title + abstract (if not 'Abstract Missing') + opening 2500 chars of paper_text
    snippets = []
    texts_for_index = []
    for row in df.itertuples(index=False):
        abs_clean = "" if "abstract missing" in row.abstract.lower() else row.abstract
        body_head = " ".join(row.paper_text[:2500].split())
        snippet = abs_clean if len(abs_clean) > 40 else body_head[:500]
        snippets.append(snippet)
        texts_for_index.append(f"{row.title}. {abs_clean} {body_head}")

    df["snippet"] = snippets

    vec = TfidfVectorizer(
        max_features=18000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=3,
    )
    tfidf = vec.fit_transform(texts_for_index)

    svd = TruncatedSVD(n_components=48, random_state=42)
    dense_48 = normalize(svd.fit_transform(tfidf), norm="l2").astype(np.float32)

    xy_raw = dense_48[:, :2]
    scale = np.percentile(np.abs(xy_raw), 98, axis=0)
    scale[scale == 0] = 1.0
    xy = np.clip(xy_raw / scale, -1.2, 1.2) * 2.6

    yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
    z = ((df["year"].to_numpy() - yr_min) / max(yr_max - yr_min, 1) - 0.5) * 4.4
    xyz = np.column_stack([xy[:, 0], xy[:, 1], z]).astype(np.float32)

    sparse.save_npz(proc_dir / "tfidf_matrix.npz", tfidf)
    np.save(proc_dir / "dense_svd.npy", dense_48)
    with (proc_dir / "models.pkl").open("wb") as f:
        pickle.dump({"vectorizer": vec, "svd": svd, "xy_scale": scale, "yr_min": yr_min, "yr_max": yr_max}, f)

    papers_out = [
        {
            "id": int(idx),
            "nips_id": int(row.id),
            "year": int(row.year),
            "title": row.title,
            "event_type": row.event_type,
            "snippet": row.snippet,
            "xyz": [round(float(xyz[idx, 0]), 4), round(float(xyz[idx, 1]), 4), round(float(xyz[idx, 2]), 4)],
        }
        for idx, row in enumerate(df.itertuples(index=False))
    ]
    (proc_dir / "papers_corpus.json").write_text(
        json.dumps(papers_out, ensure_ascii=False), encoding="utf-8"
    )

    step = max(1, len(papers_out) // 2200)
    manifold_sample = [
        {"id": p["id"], "year": p["year"], "title": p["title"], "xyz": p["xyz"]}
        for p in papers_out[::step][:2200]
    ]
    (proc_dir / "manifold_sample.json").write_text(
        json.dumps(manifold_sample, ensure_ascii=False), encoding="utf-8"
    )

    by_year = df["year"].value_counts().sort_index()
    metrics = {
        "total_papers": len(papers_out),
        "year_min": yr_min,
        "year_max": yr_max,
        "vocab_size": len(vec.vocabulary_),
        "svd_dims": 48,
        "by_year": [{"year": int(y), "count": int(c)} for y, c in by_year.items()],
    }
    (proc_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(build_corpus(root), indent=2))
