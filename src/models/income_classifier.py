"""
Income classifier using the Adult Census dataset.

Trains a RandomForestClassifier with preprocessing pipeline for the
Adult Census income prediction task. The trained model serves as the
base model that explainers will interpret.
"""

import logging
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
from alibi.datasets import fetch_adult
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def fetch_income_data(
    seed: int = 0,
    train_size: int = 30000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, dict]:
    """Fetch and split the Adult Census dataset.

    Args:
        seed: Random seed for reproducibility.
        train_size: Number of samples in the training set.

    Returns:
        Tuple of (X_train, Y_train, X_test, Y_test, feature_names, category_map).
    """
    np.random.seed(seed)
    adult = fetch_adult()
    data = adult.data
    target = adult.target
    feature_names = adult.feature_names
    category_map = adult.category_map

    data_perm = np.random.permutation(np.c_[data, target])
    data = data_perm[:, :-1]
    target = data_perm[:, -1]

    X_train, Y_train = data[:train_size, :], target[:train_size]
    X_test, Y_test = data[train_size + 1:, :], target[train_size + 1:]

    logger.info(
        "Loaded Adult Census dataset: train=%d, test=%d, features=%d",
        X_train.shape[0], X_test.shape[0], X_train.shape[1],
    )
    return X_train, Y_train, X_test, Y_test, feature_names, category_map


def train_income_classifier(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    feature_names: list,
    category_map: dict,
    n_estimators: int = 50,
) -> Pipeline:
    """Train a RandomForest classifier with column preprocessing.

    Args:
        X_train: Training features array.
        Y_train: Training labels array.
        feature_names: List of feature names.
        category_map: Mapping of categorical feature indices to category names.
        n_estimators: Number of trees in the random forest.

    Returns:
        Fitted sklearn Pipeline with preprocessing and classification.
    """
    ordinal_features = [
        x for x in range(len(feature_names)) if x not in list(category_map.keys())
    ]
    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_features = list(category_map.keys())
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", ordinal_transformer, ordinal_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    clf = RandomForestClassifier(n_estimators=n_estimators)
    model_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", clf),
        ]
    )

    model_pipeline.fit(X_train, Y_train)
    logger.info("Income classifier trained with %d estimators", n_estimators)
    return model_pipeline


def save_classifier(model_pipeline: Pipeline, output_dir: Path) -> Path:
    """Save the trained classifier to disk.

    Args:
        model_pipeline: Fitted sklearn Pipeline.
        output_dir: Directory to save the model artifact.

    Returns:
        Path to the saved model file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    joblib.dump(model_pipeline, model_path)
    logger.info("Classifier saved to %s", model_path)
    return model_path
