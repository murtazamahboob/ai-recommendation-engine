"""Deterministic synthetic movie-rating data with known latent structure.

Everything here is fictional and generated from a fixed seed: 60 users,
80 movies, ratings on a 1-5 scale in 0.5 steps. The generator uses both
genre affinities and latent factors, so content-based and collaborative
models each have real signal to learn -- and the evaluation harness can
tell whether they actually learned it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror", "Romance",
          "Thriller", "Animation"]

_ADJECTIVES = ["Silent", "Golden", "Broken", "Midnight", "Paper", "Velvet",
               "Iron", "Crystal", "Hidden", "Electric", "Scarlet", "Gentle",
               "Frozen", "Burning", "Lonely", "Radiant", "Shadow", "Amber",
               "Crimson", "Hollow"]
_NOUNS = ["Harbor", "Garden", "Signal", "Voyage", "Mirror", "Empire",
          "Lantern", "River", "Compass", "Theatre", "Mountain", "Letter",
          "Ocean", "Circus", "Library", "Desert", "Station", "Meadow",
          "Crown", "Window"]

N_USERS = 60
N_MOVIES = 80
LATENT_DIM = 6
RATINGS_PER_USER = 28
DEFAULT_SEED = 20261126


@dataclass
class Movie:
    movie_id: int
    title: str
    genres: tuple[str, ...]
    year: int


@dataclass
class Dataset:
    movies: list[Movie]
    n_users: int
    # Full observed rating matrix, NaN where unrated.
    ratings: np.ndarray
    # Ground-truth components, kept for tests and honest evaluation.
    user_genre_affinity: np.ndarray = field(repr=False, default=None)
    movie_genre_vec: np.ndarray = field(repr=False, default=None)

    def user_ratings(self, user_id: int) -> list[tuple[int, float]]:
        row = self.ratings[user_id]
        return [(int(j), float(row[j])) for j in np.where(~np.isnan(row))[0]]

    def movie_ratings(self, movie_id: int) -> list[tuple[int, float]]:
        col = self.ratings[:, movie_id]
        return [(int(i), float(col[i])) for i in np.where(~np.isnan(col))[0]]

    def observed_count(self) -> int:
        return int(np.sum(~np.isnan(self.ratings)))


def _make_titles(rng: np.random.Generator, n: int) -> list[str]:
    combos = [f"{a} {b}" for a in _ADJECTIVES for b in _NOUNS]
    idx = rng.choice(len(combos), size=n, replace=False)
    return [combos[int(i)] for i in idx]


def generate_dataset(seed: int = DEFAULT_SEED,
                     n_users: int = N_USERS,
                     n_movies: int = N_MOVIES,
                     ratings_per_user: int = RATINGS_PER_USER) -> Dataset:
    """Generate the full fictional dataset deterministically from ``seed``."""
    rng = np.random.default_rng(seed)
    titles = _make_titles(rng, n_movies)

    movies: list[Movie] = []
    movie_genre_vec = np.zeros((n_movies, len(GENRES)))
    for j in range(n_movies):
        k = int(rng.integers(1, 4))  # 1-3 genres
        chosen = rng.choice(len(GENRES), size=k, replace=False)
        genres = tuple(GENRES[int(c)] for c in sorted(chosen))
        for c in chosen:
            movie_genre_vec[j, int(c)] = 1.0
        movies.append(Movie(movie_id=j, title=titles[j], genres=genres,
                            year=int(rng.integers(1990, 2025))))

    user_genre = rng.normal(0.0, 1.0, size=(n_users, len(GENRES)))
    user_latent = rng.normal(0.0, 1.0, size=(n_users, LATENT_DIM))
    movie_latent = rng.normal(0.0, 1.0, size=(n_movies, LATENT_DIM))
    user_bias = rng.normal(0.0, 0.25, size=n_users)
    movie_quality = rng.normal(0.0, 0.35, size=n_movies)

    genre_norm = movie_genre_vec / np.sqrt(
        np.maximum(movie_genre_vec.sum(axis=1, keepdims=True), 1.0))
    true_scores = (
        3.2
        + 0.85 * (user_genre @ genre_norm.T)
        + 0.80 * (user_latent @ movie_latent.T) / np.sqrt(LATENT_DIM)
        + user_bias[:, None]
        + movie_quality[None, :]
    )

    ratings = np.full((n_users, n_movies), np.nan)
    for i in range(n_users):
        chosen = rng.choice(n_movies, size=ratings_per_user, replace=False)
        noise = rng.normal(0.0, 0.35, size=ratings_per_user)
        vals = np.clip(true_scores[i, chosen] + noise, 1.0, 5.0)
        ratings[i, chosen] = np.round(vals * 2) / 2.0

    return Dataset(movies=movies, n_users=n_users, ratings=ratings,
                   user_genre_affinity=user_genre,
                   movie_genre_vec=movie_genre_vec)


def train_test_split(dataset: Dataset, test_fraction: float = 0.2,
                     seed: int = DEFAULT_SEED):
    """Per-user deterministic holdout split.

    Returns (train_ratings, test_pairs) where train_ratings is a copy of
    the rating matrix with held-out entries set to NaN, and test_pairs is
    a list of (user_id, movie_id, rating).
    """
    rng = np.random.default_rng(seed + 7)
    train = dataset.ratings.copy()
    test_pairs: list[tuple[int, int, float]] = []
    for i in range(dataset.n_users):
        rated = np.where(~np.isnan(dataset.ratings[i]))[0]
        if len(rated) < 5:
            continue
        order = rng.permutation(rated)
        n_test = max(1, int(round(len(rated) * test_fraction)))
        for j in order[:n_test]:
            test_pairs.append((i, int(j), float(dataset.ratings[i, j])))
            train[i, j] = np.nan
    return train, test_pairs
