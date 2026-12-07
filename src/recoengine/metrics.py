"""Offline evaluation: rating accuracy + ranking quality + beyond-accuracy.

Ranking metrics treat a held-out rating >= 4.0 as "relevant". Beyond-
accuracy metrics (coverage, diversity, novelty) stop a model from
winning by only ever recommending the same five popular movies.
"""

from __future__ import annotations

import numpy as np

RELEVANCE_THRESHOLD = 4.0


def rmse(predictions: list[float], actuals: list[float]) -> float:
    p = np.asarray(predictions, dtype=float)
    a = np.asarray(actuals, dtype=float)
    return float(np.sqrt(np.mean((p - a) ** 2)))


def mae(predictions: list[float], actuals: list[float]) -> float:
    p = np.asarray(predictions, dtype=float)
    a = np.asarray(actuals, dtype=float)
    return float(np.mean(np.abs(p - a)))


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    top = recommended[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = recommended[:k]
    return sum(1 for item in top if item in relevant) / len(relevant)


def ndcg_at_k(recommended: list[int], relevance: dict[int, float],
              k: int) -> float:
    top = recommended[:k]
    dcg = sum(relevance.get(item, 0.0) / np.log2(rank + 2)
              for rank, item in enumerate(top))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def catalog_coverage(all_recommendations: list[list[int]],
                     n_items: int) -> float:
    seen: set[int] = set()
    for recs in all_recommendations:
        seen.update(recs)
    return len(seen) / n_items if n_items else 0.0


def intra_list_diversity(recommended: list[int],
                         item_genre_vec: np.ndarray) -> float:
    """Mean pairwise genre distance (1 - cosine) inside one list."""
    if len(recommended) < 2:
        return 0.0
    vecs = item_genre_vec[recommended]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-9)
    sims = unit @ unit.T
    iu = np.triu_indices(len(recommended), k=1)
    return float(np.mean(1.0 - sims[iu]))


def novelty(recommended: list[int], item_popularity: np.ndarray) -> float:
    """Mean self-information: recommending rare items scores higher."""
    if not recommended:
        return 0.0
    probs = np.maximum(item_popularity[recommended], 1e-9)
    return float(np.mean(-np.log2(probs)))


def evaluate_model(model, train_ratings: np.ndarray,
                   test_pairs: list[tuple[int, int, float]],
                   movies, k: int = 10) -> dict:
    """Full offline evaluation of one fitted model."""
    preds = [model.predict(u, j) for (u, j, _) in test_pairs]
    actuals = [r for (_, _, r) in test_pairs]

    item_genre_vec = np.zeros((len(movies), 8))
    from .data import GENRES
    for mv in movies:
        for g in mv.genres:
            item_genre_vec[mv.movie_id, GENRES.index(g)] = 1.0
    item_counts = np.sum(~np.isnan(train_ratings), axis=0)
    item_popularity = item_counts / max(float(item_counts.sum()), 1.0)

    test_by_user: dict[int, dict[int, float]] = {}
    for (u, j, r) in test_pairs:
        test_by_user.setdefault(u, {})[j] = r

    precisions, recalls, ndcgs, diversities, novelties = [], [], [], [], []
    all_recs: list[list[int]] = []
    for u, rel_map in sorted(test_by_user.items()):
        relevant = {j for j, r in rel_map.items()
                    if r >= RELEVANCE_THRESHOLD}
        seen = set(np.where(~np.isnan(train_ratings[u]))[0].tolist())
        candidates = [j for j in range(len(movies)) if j not in seen]
        scored = sorted(candidates,
                        key=lambda j: model.predict(u, j), reverse=True)
        top = scored[:k]
        all_recs.append(top)
        precisions.append(precision_at_k(top, relevant, k))
        recalls.append(recall_at_k(top, relevant, k))
        ndcgs.append(ndcg_at_k(top, rel_map, k))
        diversities.append(intra_list_diversity(top, item_genre_vec))
        novelties.append(novelty(top, item_popularity))

    return {
        "model": model.name,
        "rmse": rmse(preds, actuals),
        "mae": mae(preds, actuals),
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "coverage": catalog_coverage(all_recs, len(movies)),
        "diversity": float(np.mean(diversities)) if diversities else 0.0,
        "novelty": float(np.mean(novelties)) if novelties else 0.0,
    }
