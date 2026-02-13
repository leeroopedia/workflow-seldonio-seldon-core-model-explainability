"""Base model training modules."""

from src.models.income_classifier import train_income_classifier
from src.models.sentiment_classifier import train_sentiment_classifier

__all__ = [
    "train_income_classifier",
    "train_sentiment_classifier",
]
