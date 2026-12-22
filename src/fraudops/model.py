"""Entraînement, choix du seuil par coût métier, évaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from .config import COST_FN, COST_FP, FEATURES, SEED, TARGET


class FraudModel:
    """Modèle + seuil de décision, avec une interface simple (scores, décisions)."""

    def __init__(self, clf, threshold: float):
        self.clf, self.threshold = clf, threshold

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(X[FEATURES])[:, 1]

    def decide(self, X: pd.DataFrame) -> np.ndarray:
        return (self.score(X) >= self.threshold).astype(int)


def make_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight={0: 1, 1: 20}, random_state=SEED)


def best_threshold(y, proba, cost_fn=COST_FN, cost_fp=COST_FP) -> float:
    """Seuil qui minimise coût = cost_fn × fraudes ratées + cost_fp × fausses alertes."""
    grid = np.unique(np.quantile(proba, np.linspace(0.5, 0.99999, 1500)))
    costs = [cost_fn * np.sum((proba < t) & (y == 1)) + cost_fp * np.sum((proba >= t) & (y == 0)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def train(train_df: pd.DataFrame, valid_df: pd.DataFrame, sample_weight=None) -> FraudModel:
    clf = make_classifier().fit(train_df[FEATURES], train_df[TARGET], sample_weight=sample_weight)
    proba = clf.predict_proba(valid_df[FEATURES])[:, 1]
    return FraudModel(clf, best_threshold(valid_df[TARGET].to_numpy(), proba))


def evaluate(model: FraudModel, df: pd.DataFrame) -> dict:
    y, p = df[TARGET].to_numpy(), model.score(df)
    pred = (p >= model.threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"n": int(len(y)), "frauds": int(y.sum()), "tp": tp, "fp": fp, "fn": fn,
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "pr_auc": float(average_precision_score(y, p)) if y.sum() else float("nan"),
            "cost": COST_FN * fn + COST_FP * fp, "cost_no_model": COST_FN * int(y.sum())}


def time_split(ref: pd.DataFrame, valid_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation = fin de la période (on ne valide jamais sur le passé)."""
    cut = int(len(ref) * (1 - valid_fraction))
    return ref.iloc[:cut], ref.iloc[cut:]
