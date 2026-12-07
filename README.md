# AI Recommendation Engine — Hybrid Movie Recommender from Scratch (Matrix Factorisation + Content-Based, Explainable, Offline)

A complete movie recommendation system implemented from scratch in pure NumPy: biased **matrix factorisation** trained with alternating least squares (ALS), a **content-based** genre-profile model, and a **hybrid** blender with cold-start fallbacks — plus MMR diversity re-ranking, a human-readable reason for every recommendation, and a full offline evaluation harness (RMSE, MAE, Precision@K, Recall@K, NDCG@K, catalog coverage, diversity, novelty).

Fully offline and deterministic. No model downloads, no API keys, no real user data — the bundled dataset is fictional (60 users × 80 movies, 1,680 ratings) and generated from a fixed seed with known latent structure, so every number below reproduces exactly on every run.

## Features

- **Five models, one interface** — global mean, popularity (Bayesian-shrunk item mean), biased matrix factorisation (ALS), content-based (genre profile + cosine), and a hybrid that blends MF and content by how much history each user has.
- **Cold-start handling** — new users get popularity picks; new movies get content-based scores; the hybrid never crashes on an empty history.
- **Explainable recommendations** — every pick carries a checkable reason built from the user's own ratings ("Similar to *Velvet Lantern*, which you rated 4.5", "Matches your Drama preference"), never invented prose.
- **Diversity re-ranking (MMR)** — Maximal Marginal Relevance trades a little predicted score for genre variety, so top-5 lists are not five copies of the same genre.
- **Honest offline evaluation** — per-user holdout split, rating accuracy *and* ranking quality *and* beyond-accuracy metrics, so a model cannot win by recommending the same five popular movies to everyone.
- **Deterministic synthetic data** — ratings are generated from genre affinities + latent factors + noise, clipped to a 1–5 scale in 0.5 steps; the same seed always produces the same dataset and the same results.

## Results (held-out test set, 360 ratings)

| Model | RMSE | MAE | P@10 | R@10 | NDCG@10 | Coverage | Diversity | Novelty |
|---|---|---|---|---|---|---|---|---|
| global-mean | 1.134 | 0.944 | 0.028 | 0.163 | 0.148 | 0.225 | 0.839 | 6.389 |
| popularity | 1.111 | 0.934 | 0.053 | 0.251 | 0.158 | 0.225 | 0.720 | 6.424 |
| matrix-factorisation | 0.987 | 0.828 | 0.065 | 0.291 | 0.170 | 0.725 | 0.739 | 6.344 |
| content-based | 0.994 | 0.811 | 0.062 | 0.243 | 0.164 | 1.000 | 0.494 | 6.359 |
| **hybrid** | **0.959** | **0.800** | **0.072** | **0.311** | **0.190** | 0.925 | 0.625 | 6.345 |

Honest reading: on this sparse data (each user rates 28 of 80 movies) the content model alone roughly matches matrix factorisation — side information is worth a lot when ratings are scarce — and the hybrid beats both. Precision@10 looks small in absolute terms because each user has only ~1–2 relevant held-out movies among 52 candidates (random ranking scores ≈ 0.025); the hybrid's 0.072 is roughly 3× random.

Example output (user 0):

```
1. Gentle Mountain (Romance) — predicted 4.10 — Similar to 'Velvet Lantern', which you rated 4.5
2. Electric Ocean (Thriller) — predicted 4.05 — Similar to 'Gentle Garden', which you rated 5.0
3. Hidden Voyage (Comedy, Romance, Thriller) — predicted 4.03 — Similar to 'Iron Meadow', which you rated 5.0
```

## How it works

```
ratings ──► per-user holdout split ──► fit 5 models ──► evaluate (RMSE / ranking / beyond-accuracy)
                                            │
                                            └─► recommend: score unseen ─► MMR re-rank ─► explain each pick
```

- **Matrix factorisation** predicts `mu + bu + bi + p_u · q_i`. ALS solves each user/item factor in closed form with ridge regularisation; biases are shrunk residual means. No learning-rate tuning, deterministic given the seed.
- **Content-based** builds a user profile as the rating-deviation-weighted sum of genre vectors of rated movies, then scores candidates by cosine similarity.
- **Hybrid** weights MF by `0.5 × min(1, ratings/20)` and content by the rest. The 0.5 cap is deliberate: even for active users the genre signal stays useful, and the blend beats either model alone on held-out data.
- **MMR** re-ranks the top candidates with `(1−λ)·relevance − λ·similarity-to-already-picked`, λ = `--diversity`.

## Installation

```bash
git clone https://github.com/murtazamahboob/ai-recommendation-engine.git
cd ai-recommendation-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install .
```

## Usage

```bash
# Full demo: generate data, compare all five models, recommend, cold start
python examples/demo.py

# Compare all five models on the held-out split
recoengine evaluate
recoengine evaluate --json

# Top-5 recommendations for one user, with reasons
recoengine recommend --user 0 --n 5
recoengine recommend --user 0 --n 5 --diversity 0.6
```

As a library:

```python
from recoengine import generate_dataset, train_test_split, Hybrid, recommend

dataset = generate_dataset()
train, test_pairs = train_test_split(dataset)
model = Hybrid().fit(train, dataset.movies)
for rec in recommend(model, user_id=0, ratings=train,
                     movies=dataset.movies, n=5):
    print(rec.title, rec.predicted_rating, "—", rec.reason)
```

## Project structure

```
src/recoengine/
  data.py       deterministic fictional dataset + per-user holdout split
  models.py     GlobalMean, Popularity, BiasedMF (ALS), ContentBased, Hybrid
  metrics.py    RMSE/MAE, Precision/Recall/NDCG@K, coverage, diversity, novelty
  recommend.py  top-N recommendation, MMR re-ranking, explanations
  cli.py        recoengine evaluate | recommend
examples/
  demo.py       end-to-end demo (identical output on every run)
tests/          35 tests: data, models, metrics, recommendation, CLI
```

## Tech stack

Python 3.10+, NumPy (only runtime dependency), pytest for tests. No scikit-learn, no Surprise, no external datasets — every algorithm is implemented from scratch.

## Limitations (stated plainly)

- The dataset is synthetic and small (60 × 80). Absolute metric values do not transfer to real catalogs; the *relative* comparison and the code paths are the point.
- Content features are genres only — no cast, director, or text. A real system would add those.
- Evaluation is offline on a random per-user holdout, not a time-based split and not online A/B testing.
- MF uses explicit ratings only; implicit-feedback models (clicks, watch time) are out of scope.

## License

MIT — see [LICENSE](LICENSE).
