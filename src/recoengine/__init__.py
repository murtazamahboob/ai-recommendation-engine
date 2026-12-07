"""AI Recommendation Engine — hybrid movie recommendations from scratch.

Offline, deterministic, pure NumPy + stdlib. No model downloads, no API
keys, no real user data: the bundled dataset is fictional and generated
from a fixed seed.
"""

from .data import Dataset, Movie, generate_dataset, train_test_split
from .models import BiasedMF, ContentBased, GlobalMean, Hybrid, Popularity
from .recommend import Recommendation, recommend

__version__ = "1.0.0"
__all__ = [
    "Dataset", "Movie", "generate_dataset", "train_test_split",
    "BiasedMF", "ContentBased", "GlobalMean", "Hybrid", "Popularity",
    "Recommendation", "recommend",
]
