"""End-to-end demo: generate data, compare five models, recommend.

Run:  python examples/demo.py
Everything is deterministic — the same numbers come out on every run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from recoengine.data import generate_dataset, train_test_split  # noqa: E402
from recoengine.metrics import evaluate_model  # noqa: E402
from recoengine.models import (BiasedMF, ContentBased, GlobalMean,  # noqa: E402
                               Hybrid, Popularity)
from recoengine.recommend import recommend  # noqa: E402


def main() -> int:
    dataset = generate_dataset()
    train, test_pairs = train_test_split(dataset)
    print(f"Dataset: {dataset.n_users} users x {len(dataset.movies)} movies, "
          f"{dataset.observed_count()} ratings "
          f"({len(test_pairs)} held out for testing)")
    print()

    rows = []
    fitted = {}
    for model in [GlobalMean(), Popularity(), BiasedMF(), ContentBased(),
                  Hybrid()]:
        model.fit(train, dataset.movies)
        fitted[model.name] = model
        rows.append(evaluate_model(model, train, test_pairs,
                                   dataset.movies, k=10))

    header = (f"{'model':<24} {'RMSE':>6} {'MAE':>6} {'P@10':>6} "
              f"{'R@10':>6} {'NDCG@10':>8} {'cover':>6} {'diver':>6} "
              f"{'novel':>6}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['model']:<24} {r['rmse']:>6.3f} {r['mae']:>6.3f} "
              f"{r['precision@10']:>6.3f} {r['recall@10']:>6.3f} "
              f"{r['ndcg@10']:>8.3f} {r['coverage']:>6.3f} "
              f"{r['diversity']:>6.3f} {r['novelty']:>6.3f}")
    print()

    hybrid = fitted["hybrid"]
    for user_id in (0, 1, 2):
        recs = recommend(hybrid, user_id, train, dataset.movies, n=5,
                         diversity=0.3)
        print(f"Top 5 for user {user_id}:")
        for rank, rec in enumerate(recs, start=1):
            genres = ", ".join(dataset.movies[rec.movie_id].genres)
            print(f"  {rank}. {rec.title} ({genres}) — "
                  f"predicted {rec.predicted_rating:.2f} — {rec.reason}")
        print()

    # Cold start: a brand-new user with no ratings at all.
    cold_train = train.copy()
    cold_train[0, :] = np.nan
    cold_model = Hybrid().fit(cold_train, dataset.movies)
    recs = recommend(cold_model, 0, cold_train, dataset.movies, n=3,
                     diversity=0.0)
    print("Cold start (user with zero ratings) — popularity fallback:")
    for rank, rec in enumerate(recs, start=1):
        print(f"  {rank}. {rec.title} — predicted "
              f"{rec.predicted_rating:.2f} — {rec.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
