"""Top-N recommendation with MMR diversity re-ranking and explanations.

Every recommendation carries a reason built from the model's own
signals -- the user's strongest genre, the closest movie they already
rated highly, or plain popularity -- so the explanation can be checked
against the data instead of being invented prose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import GENRES


@dataclass
class Recommendation:
    movie_id: int
    title: str
    predicted_rating: float
    reason: str


def _genre_vec(movies) -> np.ndarray:
    vec = np.zeros((len(movies), len(GENRES)))
    for mv in movies:
        for g in mv.genres:
            vec[mv.movie_id, GENRES.index(g)] = 1.0
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norms, 1e-9)


def mmr_rerank(ranked_ids: list[int], scores: dict[int, float],
               item_vec: np.ndarray, n: int,
               diversity: float = 0.3) -> list[int]:
    """Maximal Marginal Relevance: trade predicted score for variety.

    ``diversity=0`` returns the plain top-n; higher values penalise
    picks that are genre-similar to ones already chosen.
    """
    if diversity <= 0 or n <= 1:
        return ranked_ids[:n]
    lo, hi = min(scores.values()), max(scores.values())
    span = max(hi - lo, 1e-9)
    chosen: list[int] = []
    remaining = list(ranked_ids)
    while remaining and len(chosen) < n:
        best, best_val = None, -1e18
        for cand in remaining:
            rel = (scores[cand] - lo) / span
            if chosen:
                sim = max(float(item_vec[cand] @ item_vec[c])
                          for c in chosen)
            else:
                sim = 0.0
            val = (1.0 - diversity) * rel - diversity * sim
            if val > best_val:
                best, best_val = cand, val
        chosen.append(best)
        remaining.remove(best)
    return chosen


def explain(user_id: int, movie_id: int, ratings: np.ndarray,
            movies, item_vec: np.ndarray) -> str:
    """Build a checkable reason from the user's own rating history."""
    rated = [(int(j), float(ratings[user_id, j]))
             for j in np.where(~np.isnan(ratings[user_id]))[0]]
    if not rated:
        return "Popular with other viewers (no rating history yet)"
    liked = [(j, r) for (j, r) in rated if r >= 4.0]
    pool = liked if liked else rated
    # Closest already-rated movie by genre similarity.
    sims = [(float(item_vec[movie_id] @ item_vec[j]), j, r)
            for (j, r) in pool]
    sim, best_j, best_r = max(sims)
    if sim >= 0.5:
        return (f"Similar to '{movies[best_j].title}', which you rated "
                f"{best_r:.1f}")
    # Fall back to the user's strongest genre in this movie.
    genre_scores: dict[str, float] = {}
    user_mean = float(np.mean([r for (_, r) in rated]))
    for (j, r) in rated:
        for g in movies[j].genres:
            genre_scores[g] = genre_scores.get(g, 0.0) + (r - user_mean)
    shared = [g for g in movies[movie_id].genres if g in genre_scores]
    if shared:
        top_genre = max(shared, key=lambda g: genre_scores[g])
        if genre_scores[top_genre] > 0:
            return f"Matches your {top_genre} preference"
    return "Predicted from viewers with similar taste"


def recommend(model, user_id: int, ratings: np.ndarray, movies,
              n: int = 5, diversity: float = 0.3) -> list[Recommendation]:
    item_vec = _genre_vec(movies)
    seen = set(np.where(~np.isnan(ratings[user_id]))[0].tolist())
    candidates = [j for j in range(len(movies)) if j not in seen]
    scores = {j: model.predict(user_id, j) for j in candidates}
    ranked = sorted(candidates, key=lambda j: scores[j], reverse=True)
    picked = mmr_rerank(ranked, scores, item_vec, n, diversity)
    return [Recommendation(
        movie_id=j,
        title=movies[j].title,
        predicted_rating=round(scores[j], 2),
        reason=explain(user_id, j, ratings, movies, item_vec),
    ) for j in picked]
