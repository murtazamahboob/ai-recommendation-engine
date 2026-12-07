import numpy as np
import pytest

from recoengine.metrics import (catalog_coverage, evaluate_model,
                                intra_list_diversity, mae, ndcg_at_k,
                                novelty, precision_at_k, recall_at_k, rmse)
from recoengine.models import Hybrid


def test_rmse_and_mae_hand_computed():
    assert rmse([3.0, 4.0], [3.0, 5.0]) == pytest.approx(np.sqrt(0.5))
    assert mae([3.0, 4.0], [3.0, 5.0]) == pytest.approx(0.5)
    assert rmse([2.0], [2.0]) == 0.0


def test_precision_and_recall_hand_computed():
    recs = [1, 2, 3, 4, 5]
    relevant = {2, 4, 9}
    assert precision_at_k(recs, relevant, 5) == pytest.approx(2 / 5)
    assert recall_at_k(recs, relevant, 5) == pytest.approx(2 / 3)
    assert precision_at_k(recs, relevant, 2) == pytest.approx(1 / 2)
    assert recall_at_k(recs, set(), 5) == 0.0


def test_ndcg_perfect_and_worst():
    relevance = {1: 5.0, 2: 4.0, 3: 1.0}
    assert ndcg_at_k([1, 2, 3], relevance, 3) == pytest.approx(1.0)
    assert ndcg_at_k([3, 2, 1], relevance, 3) < 1.0
    assert ndcg_at_k([9, 8], relevance, 2) == 0.0


def test_coverage():
    assert catalog_coverage([[1, 2], [2, 3]], 4) == pytest.approx(3 / 4)
    assert catalog_coverage([], 4) == 0.0


def test_diversity_zero_for_identical_genres():
    vec = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert intra_list_diversity([0, 1], vec) == pytest.approx(0.0)
    assert intra_list_diversity([0, 2], vec) == pytest.approx(1.0)
    assert intra_list_diversity([0], vec) == 0.0


def test_novelty_rewards_rare_items():
    pop = np.array([0.5, 0.25, 0.25])
    assert novelty([0], pop) == pytest.approx(1.0)
    assert novelty([1], pop) == pytest.approx(2.0)
    assert novelty([], pop) == 0.0


def test_evaluate_model_returns_all_keys(split, dataset):
    train, test_pairs = split
    model = Hybrid().fit(train, dataset.movies)
    result = evaluate_model(model, train, test_pairs, dataset.movies, k=10)
    for key in ["model", "rmse", "mae", "precision@10", "recall@10",
                "ndcg@10", "coverage", "diversity", "novelty"]:
        assert key in result
    assert 0.0 <= result["precision@10"] <= 1.0
    assert 0.0 <= result["ndcg@10"] <= 1.0
    assert 0.0 < result["coverage"] <= 1.0
