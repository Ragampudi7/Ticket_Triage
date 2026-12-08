"""TF-IDF + Logistic Regression ticket classifier."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.csv"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=10, max_iter=1000)),
    ])


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df["text"], df["category"]


def train() -> Pipeline:
    X, y = load_data()
    return build_pipeline().fit(X, y)


def cross_validate():
    """Out-of-fold predictions: every ticket is scored by a model that never saw it."""
    X, y = load_data()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return y, cross_val_predict(build_pipeline(), X, y, cv=folds)


def predict(model: Pipeline, text: str) -> tuple[str, float]:
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    return str(model.classes_[best]), float(probs[best])
