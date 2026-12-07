import numpy as np

from recoengine.data import GENRES, generate_dataset, train_test_split


def test_dataset_shape_and_counts(dataset):
    assert dataset.n_users == 60
    assert len(dataset.movies) == 80
    assert dataset.ratings.shape == (60, 80)
    assert dataset.observed_count() == 60 * 28


def test_ratings_within_scale(dataset):
    vals = dataset.ratings[~np.isnan(dataset.ratings)]
    assert vals.min() >= 1.0
    assert vals.max() <= 5.0
    # All ratings are in 0.5 steps.
    assert np.allclose(vals * 2, np.round(vals * 2))


def test_generation_is_deterministic():
    a = generate_dataset()
    b = generate_dataset()
    assert np.allclose(a.ratings, b.ratings, equal_nan=True)
    assert [m.title for m in a.movies] == [m.title for m in b.movies]


def test_titles_unique(dataset):
    titles = [m.title for m in dataset.movies]
    assert len(set(titles)) == len(titles)


def test_movie_genres_valid(dataset):
    for mv in dataset.movies:
        assert 1 <= len(mv.genres) <= 3
        assert set(mv.genres) <= set(GENRES)
        assert 1990 <= mv.year <= 2024


def test_split_holds_out_about_twenty_percent(dataset):
    train, test_pairs = train_test_split(dataset)
    total = dataset.observed_count()
    assert 0.15 * total <= len(test_pairs) <= 0.25 * total
    # Held-out entries are NaN in train and match the original values.
    for (u, j, r) in test_pairs[:50]:
        assert np.isnan(train[u, j])
        assert dataset.ratings[u, j] == r


def test_split_is_deterministic(dataset):
    _, a = train_test_split(dataset)
    _, b = train_test_split(dataset)
    assert a == b


def test_user_and_movie_rating_helpers(dataset):
    user_ratings = dataset.user_ratings(0)
    assert len(user_ratings) == 28
    assert all(1.0 <= r <= 5.0 for (_, r) in user_ratings)
    movie_ratings = dataset.movie_ratings(0)
    assert all(dataset.ratings[u, 0] == r for (u, r) in movie_ratings)
