"""Recommendation models, all implemented from scratch in NumPy.

Five models share one interface -- ``fit(ratings)`` then
``predict(user_id, movie_id)`` -- so the evaluation harness can compare
them fairly:

- ``GlobalMean``: predicts the overall mean for everything.
- ``Popularity``: shrunk item mean (popularity with Bayesian shrinkage).
- ``BiasedMF``: biased matrix factorisation trained by SGD.
- ``ContentBased``: user genre profile vs. movie genres (cosine).
- ``Hybrid``: rating-count-aware blend of MF and content, with
  popularity fallback for cold users and cold items.
"""

from __future__ import annotations

import numpy as np

from .data import GENRES


def _clip(x: float) -> float:
    return float(min(5.0, max(1.0, x)))


class GlobalMean:
    name = "global-mean"

    def fit(self, ratings: np.ndarray, movies=None):
        self.mean_ = float(np.nanmean(ratings))
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(self.mean_)


class Popularity:
    """Item mean shrunk toward the global mean (prior count ``m``)."""

    name = "popularity"

    def __init__(self, m: float = 5.0):
        self.m = m

    def fit(self, ratings: np.ndarray, movies=None):
        self.mean_ = float(np.nanmean(ratings))
        counts = np.sum(~np.isnan(ratings), axis=0)
        sums = np.nansum(ratings, axis=0)
        self.item_score_ = (sums + self.m * self.mean_) / (counts + self.m)
        self.item_count_ = counts
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return _clip(float(self.item_score_[movie_id]))


class BiasedMF:
    """Biased matrix factorisation: mu + bu + bi + p_u . q_i.

    Trained by alternating least squares (ALS): each user and item
    factor is solved in closed form with ridge regularisation, biases
    are shrunk means of the residuals. ALS is deterministic given the
    seed and needs no learning-rate tuning.
    """

    name = "matrix-factorisation"

    def __init__(self, n_factors: int = 8, n_iter: int = 25,
                 reg: float = 5.0, seed: int = 20261126):
        self.n_factors = n_factors
        self.n_iter = n_iter
        self.reg = reg
        self.seed = seed

    def fit(self, ratings: np.ndarray, movies=None):
        rng = np.random.default_rng(self.seed)
        n_users, n_items = ratings.shape
        self.mu_ = float(np.nanmean(ratings))
        self.bu_ = np.zeros(n_users)
        self.bi_ = np.zeros(n_items)
        self.P_ = rng.normal(0.0, 0.1, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0.0, 0.1, size=(n_items, self.n_factors))
        self.user_seen_ = np.sum(~np.isnan(ratings), axis=1)
        self.item_seen_ = np.sum(~np.isnan(ratings), axis=0)
        centred = ratings - self.mu_
        eye = np.eye(self.n_factors)
        for _ in range(self.n_iter):
            for u in range(n_users):
                idx = np.where(~np.isnan(centred[u]))[0]
                if len(idx) == 0:
                    continue
                qi = self.Q_[idx]
                self.P_[u] = np.linalg.solve(
                    qi.T @ qi + self.reg * eye,
                    qi.T @ (centred[u, idx] - self.bi_[idx]))
                resid = centred[u, idx] - self.bi_[idx] - qi @ self.P_[u]
                self.bu_[u] = float(np.mean(resid)) * len(idx) / (len(idx) + 5)
            for i in range(n_items):
                idx = np.where(~np.isnan(centred[:, i]))[0]
                if len(idx) == 0:
                    continue
                pu = self.P_[idx]
                self.Q_[i] = np.linalg.solve(
                    pu.T @ pu + self.reg * eye,
                    pu.T @ (centred[idx, i] - self.bu_[idx]))
                resid = centred[idx, i] - self.bu_[idx] - pu @ self.Q_[i]
                self.bi_[i] = float(np.mean(resid)) * len(idx) / (len(idx) + 5)
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.user_seen_[user_id] == 0 or self.item_seen_[movie_id] == 0:
            return _clip(self.mu_)
        return _clip(self.mu_ + float(self.bu_[user_id])
                     + float(self.bi_[movie_id])
                     + float(self.P_[user_id] @ self.Q_[movie_id]))


class ContentBased:
    """User profile = rating-deviation-weighted genre vector; cosine score."""

    name = "content-based"

    def fit(self, ratings: np.ndarray, movies=None):
        if movies is None:
            raise ValueError("ContentBased needs the movie catalogue")
        self.mu_ = float(np.nanmean(ratings))
        n_items = ratings.shape[1]
        self.item_vec_ = np.zeros((n_items, len(GENRES)))
        for mv in movies:
            for g in mv.genres:
                self.item_vec_[mv.movie_id, GENRES.index(g)] = 1.0
        norms = np.linalg.norm(self.item_vec_, axis=1, keepdims=True)
        self.item_vec_ = self.item_vec_ / np.maximum(norms, 1e-9)
        self.user_mean_ = np.array([
            float(np.nanmean(ratings[u])) if np.any(~np.isnan(ratings[u]))
            else self.mu_ for u in range(ratings.shape[0])])
        self.profile_ = np.zeros((ratings.shape[0], len(GENRES)))
        for u in range(ratings.shape[0]):
            rated = np.where(~np.isnan(ratings[u]))[0]
            for j in rated:
                self.profile_[u] += (ratings[u, j] - self.user_mean_[u]) \
                    * self.item_vec_[j]
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        prof = self.profile_[user_id]
        norm = float(np.linalg.norm(prof))
        if norm < 1e-9:
            return _clip(self.mu_)
        cos = float(prof @ self.item_vec_[movie_id] / norm)
        return _clip(self.user_mean_[user_id] + 1.2 * cos)


class Hybrid:
    """Blend MF and content by how much history the user has.

    Weight on MF grows with the user's rating count up to
    ``max_mf_weight`` (0 ratings -> pure content/popularity, 20+
    ratings -> an even MF/content blend). The cap is deliberate: on
    sparse data the content signal stays valuable even for active
    users, and the blend beats either model alone. Items never rated
    by anyone fall back to content; users with no history fall back
    to popularity.
    """

    name = "hybrid"

    def __init__(self, mf: BiasedMF | None = None,
                 content: ContentBased | None = None,
                 popularity: Popularity | None = None,
                 full_weight_at: int = 20,
                 max_mf_weight: float = 0.5):
        self.mf = mf or BiasedMF()
        self.content = content or ContentBased()
        self.popularity = popularity or Popularity()
        self.full_weight_at = full_weight_at
        self.max_mf_weight = max_mf_weight

    def fit(self, ratings: np.ndarray, movies=None):
        self.mf.fit(ratings, movies)
        self.content.fit(ratings, movies)
        self.popularity.fit(ratings, movies)
        self.user_count_ = np.sum(~np.isnan(ratings), axis=1)
        self.item_count_ = np.sum(~np.isnan(ratings), axis=0)
        return self

    def mf_weight(self, user_id: int) -> float:
        return float(self.max_mf_weight
                     * min(1.0, self.user_count_[user_id]
                           / self.full_weight_at))

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.user_count_[user_id] == 0:
            return self.popularity.predict(user_id, movie_id)
        if self.item_count_[movie_id] == 0:
            return self.content.predict(user_id, movie_id)
        w = self.mf_weight(user_id)
        return _clip(w * self.mf.predict(user_id, movie_id)
                     + (1.0 - w) * self.content.predict(user_id, movie_id))
