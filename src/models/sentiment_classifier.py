"""
Movie sentiment classifier using the Alibi movie sentiment dataset.

Trains a LogisticRegression classifier with CountVectorizer for binary
sentiment classification. This model serves as the base model for
Anchor Text explainers.
"""

import logging
from pathlib import Path
from typing import Callable, Tuple

import joblib
import numpy as np
from alibi.datasets import fetch_movie_sentiment
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def fetch_sentiment_data(
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[list, list, np.ndarray, np.ndarray]:
    """Fetch and split the movie sentiment dataset.

    Args:
        test_size: Fraction of data to use for testing.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_texts, test_texts, train_labels, test_labels).
    """
    movies = fetch_movie_sentiment()
    data = movies.data
    labels = movies.target

    train, test, train_labels, test_labels = train_test_split(
        data, labels, test_size=test_size, random_state=seed
    )
    train_labels = np.array(train_labels)
    test_labels = np.array(test_labels)

    logger.info(
        "Loaded movie sentiment dataset: train=%d, test=%d",
        len(train), len(test),
    )
    return train, test, train_labels, test_labels


def train_sentiment_classifier(
    train_texts: list,
    train_labels: np.ndarray,
    solver: str = "liblinear",
) -> Tuple[LogisticRegression, CountVectorizer, Callable]:
    """Train a sentiment classifier with text vectorization.

    Args:
        train_texts: List of training text strings.
        train_labels: Array of binary labels.
        solver: Solver for LogisticRegression.

    Returns:
        Tuple of (classifier, vectorizer, predict_fn) where predict_fn
        accepts raw text strings.
    """
    vectorizer = CountVectorizer(min_df=1)
    vectorizer.fit(train_texts)

    np.random.seed(0)
    clf = LogisticRegression(solver=solver)
    clf.fit(vectorizer.transform(train_texts), train_labels)

    predict_fn = lambda x: clf.predict(vectorizer.transform(x))  # noqa: E731

    logger.info("Sentiment classifier trained with solver=%s", solver)
    return clf, vectorizer, predict_fn


def save_sentiment_classifier(
    clf: LogisticRegression,
    vectorizer: CountVectorizer,
    output_dir: Path,
) -> Path:
    """Save the sentiment classifier and vectorizer to disk.

    Args:
        clf: Trained LogisticRegression classifier.
        vectorizer: Fitted CountVectorizer.
        output_dir: Directory to save artifacts.

    Returns:
        Path to the output directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, output_dir / "model.joblib")
    joblib.dump(vectorizer, output_dir / "vectorizer.joblib")
    logger.info("Sentiment classifier saved to %s", output_dir)
    return output_dir
