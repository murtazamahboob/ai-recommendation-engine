import numpy as np

from recoengine.models import Hybrid
from recoengine.recommend import mmr_rerank, recommend


def _fitted(split, dataset):
    train, _ = split
    return Hybrid().fit(train, dataset.movies), train


def test_recommend_returns_n_unseen_items(split, dataset):
    model, train = _fitted(split, dataset)
    recs = recommend(model, 0, train, dataset.movies, n=5, diversity=0.0)
    assert len(recs) == 5
    seen = set(np.where(~np.isnan(train[0]))[0].tolist())
    assert all(r.movie_id not in seen for r in recs)
    assert len({r.movie_id for r in recs}) == 5


def test_recommend_sorted_by_score_without_diversity(split, dataset):
    model, train = _fitted(split, dataset)
    recs = recommend(model, 0, train, dataset.movies, n=5, diversity=0.0)
    scores = [r.predicted_rating for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_recommendations_carry_reasons(split, dataset):
    model, train = _fitted(split, dataset)
    recs = recommend(model, 1, train, dataset.movies, n=5)
    assert all(r.reason for r in recs)
    assert all(r.title == dataset.movies[r.movie_id].title for r in recs)


def test_cold_user_gets_popularity_reasons(split, dataset):
    _, train = _fitted(split, dataset)
    cold = train.copy()
    cold[0, :] = np.nan
    model = Hybrid().fit(cold, dataset.movies)
    recs = recommend(model, 0, cold, dataset.movies, n=3, diversity=0.0)
    assert len(recs) == 3
    assert all("Popular" in r.reason for r in recs)


def test_mmr_diversity_changes_order():
    item_vec = np.array([
        [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    scores = {0: 5.0, 1: 4.9, 2: 4.8, 3: 4.7, 4: 4.6}
    ranked = [0, 1, 2, 3, 4]
    plain = mmr_rerank(ranked, scores, item_vec, 3, diversity=0.0)
    diverse = mmr_rerank(ranked, scores, item_vec, 3, diversity=0.9)
    assert plain == [0, 1, 2]
    # With high diversity the second pick must switch genre group.
    assert diverse[0] == 0
    assert diverse[1] in (3, 4)


def test_mmr_respects_n():
    item_vec = np.eye(4)
    scores = {0: 4.0, 1: 3.0, 2: 2.0, 3: 1.0}
    assert len(mmr_rerank([0, 1, 2, 3], scores, item_vec, 2,
                          diversity=0.5)) == 2
