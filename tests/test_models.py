import numpy as np
import pytest

from recoengine.metrics import rmse
from recoengine.models import (BiasedMF, ContentBased, GlobalMean, Hybrid,
                               Popularity)


def _test_rmse(model, test_pairs):
    return rmse([model.predict(u, j) for (u, j, _) in test_pairs],
                [r for (_, _, r) in test_pairs])


def test_global_mean_predicts_mean(split, dataset):
    train, _ = split
    model = GlobalMean().fit(train, dataset.movies)
    expected = float(np.nanmean(train))
    assert model.predict(0, 0) == pytest.approx(min(5.0, max(1.0, expected)))


def test_predictions_always_in_scale(split, dataset):
    train, test_pairs = split
    for model in [GlobalMean(), Popularity(), BiasedMF(n_iter=5),
                  ContentBased(), Hybrid()]:
        model.fit(train, dataset.movies)
        for (u, j, _) in test_pairs:
            assert 1.0 <= model.predict(u, j) <= 5.0


def test_matrix_factorisation_beats_global_mean(split, dataset):
    train, test_pairs = split
    baseline = GlobalMean().fit(train, dataset.movies)
    mf = BiasedMF().fit(train, dataset.movies)
    assert _test_rmse(mf, test_pairs) < _test_rmse(baseline, test_pairs)


def test_content_based_beats_global_mean(split, dataset):
    train, test_pairs = split
    baseline = GlobalMean().fit(train, dataset.movies)
    content = ContentBased().fit(train, dataset.movies)
    assert _test_rmse(content, test_pairs) < _test_rmse(baseline, test_pairs)


def test_hybrid_beats_both_baselines(split, dataset):
    train, test_pairs = split
    baseline = GlobalMean().fit(train, dataset.movies)
    popularity = Popularity().fit(train, dataset.movies)
    hybrid = Hybrid().fit(train, dataset.movies)
    assert _test_rmse(hybrid, test_pairs) < _test_rmse(baseline, test_pairs)
    assert _test_rmse(hybrid, test_pairs) < _test_rmse(popularity, test_pairs)


def test_mf_training_is_deterministic(split, dataset):
    train, test_pairs = split
    a = BiasedMF(n_iter=5).fit(train, dataset.movies)
    b = BiasedMF(n_iter=5).fit(train, dataset.movies)
    pa = [a.predict(u, j) for (u, j, _) in test_pairs[:20]]
    pb = [b.predict(u, j) for (u, j, _) in test_pairs[:20]]
    assert pa == pb


def test_mf_cold_user_and_item_fall_back_to_mean(split, dataset):
    train, _ = split
    cold = train.copy()
    cold[0, :] = np.nan
    cold[:, 0] = np.nan
    mf = BiasedMF(n_iter=3).fit(cold, dataset.movies)
    assert mf.predict(0, 5) == pytest.approx(
        min(5.0, max(1.0, float(np.nanmean(cold)))))
    assert mf.predict(5, 0) == pytest.approx(
        min(5.0, max(1.0, float(np.nanmean(cold)))))


def test_hybrid_weight_grows_with_history(split, dataset):
    train, _ = split
    hybrid = Hybrid().fit(train, dataset.movies)
    # Every training user has >= 20 ratings after the split, so the MF
    # weight sits at its 0.5 cap (an even MF/content blend).
    assert hybrid.mf_weight(0) == 0.5
    cold = train.copy()
    cold[0, :] = np.nan
    cold[0, 1] = 4.0
    cold[0, 2] = 5.0
    hybrid2 = Hybrid().fit(cold, dataset.movies)
    assert hybrid2.mf_weight(0) == pytest.approx(0.5 * 2 / 20)


def test_hybrid_cold_user_uses_popularity(split, dataset):
    train, _ = split
    cold = train.copy()
    cold[0, :] = np.nan
    hybrid = Hybrid().fit(cold, dataset.movies)
    popularity = Popularity().fit(cold, dataset.movies)
    assert hybrid.predict(0, 3) == popularity.predict(0, 3)


def test_hybrid_cold_item_uses_content(split, dataset):
    train, _ = split
    cold = train.copy()
    cold[:, 0] = np.nan
    hybrid = Hybrid().fit(cold, dataset.movies)
    content = ContentBased().fit(cold, dataset.movies)
    assert hybrid.predict(1, 0) == content.predict(1, 0)


def test_content_based_requires_catalogue(split):
    train, _ = split
    with pytest.raises(ValueError):
        ContentBased().fit(train)
