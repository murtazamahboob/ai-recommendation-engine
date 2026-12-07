"""Command-line interface: demo, evaluate, recommend."""

from __future__ import annotations

import argparse
import json
import sys

from .data import generate_dataset, train_test_split
from .metrics import evaluate_model
from .models import BiasedMF, ContentBased, GlobalMean, Hybrid, Popularity
from .recommend import recommend


def _all_models():
    return [GlobalMean(), Popularity(), BiasedMF(), ContentBased(), Hybrid()]


def cmd_evaluate(args) -> int:
    dataset = generate_dataset()
    train, test_pairs = train_test_split(dataset)
    rows = []
    for model in _all_models():
        model.fit(train, dataset.movies)
        rows.append(evaluate_model(model, train, test_pairs,
                                   dataset.movies, k=args.k))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    header = (f"{'model':<24} {'RMSE':>6} {'MAE':>6} "
              f"{'P@' + str(args.k):>6} {'R@' + str(args.k):>6} "
              f"{'NDCG':>6} {'cover':>6} {'diver':>6} {'novel':>6}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['model']:<24} {r['rmse']:>6.3f} {r['mae']:>6.3f} "
              f"{r[f'precision@{args.k}']:>6.3f} "
              f"{r[f'recall@{args.k}']:>6.3f} {r[f'ndcg@{args.k}']:>6.3f} "
              f"{r['coverage']:>6.3f} {r['diversity']:>6.3f} "
              f"{r['novelty']:>6.3f}")
    return 0


def cmd_recommend(args) -> int:
    dataset = generate_dataset()
    train, _ = train_test_split(dataset)
    model = Hybrid().fit(train, dataset.movies)
    recs = recommend(model, args.user, train, dataset.movies,
                     n=args.n, diversity=args.diversity)
    print(f"Top {args.n} for user {args.user} "
          f"(diversity={args.diversity}):")
    for rank, rec in enumerate(recs, start=1):
        genres = ", ".join(dataset.movies[rec.movie_id].genres)
        print(f"{rank}. {rec.title} ({genres}) — "
              f"predicted {rec.predicted_rating:.2f} — {rec.reason}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="recoengine",
        description="Offline hybrid movie recommendation engine "
                    "(matrix factorisation + content-based, from scratch).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Compare all five models")
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=cmd_evaluate)

    p_rec = sub.add_parser("recommend", help="Recommend for one user")
    p_rec.add_argument("--user", type=int, default=0)
    p_rec.add_argument("--n", type=int, default=5)
    p_rec.add_argument("--diversity", type=float, default=0.3)
    p_rec.set_defaults(func=cmd_recommend)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
