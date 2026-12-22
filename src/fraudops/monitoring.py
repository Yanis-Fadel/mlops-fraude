"""Surveillance du modèle en production : dérive des données, dérive des scores, performance.

- PSI (Population Stability Index) : compare la distribution d'une variable entre la référence
  et le lot courant. < 0,1 stable ; 0,1–0,2 à surveiller ; > 0,2 dérive importante.
- Test de Kolmogorov-Smirnov : écart maximal entre deux distributions cumulées.
- Performance : rappel, précision et coût sur une fenêtre glissante, une fois les étiquettes connues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import DRIFT_MIN_FEATURES, FEATURES, PSI_ALERT, RECALL_ALERT


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """PSI = Σ (p_cur − p_ref) × ln(p_cur / p_ref), sur des classes définies par les quantiles de référence."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p_ref = np.histogram(reference, edges)[0] / len(reference)
    p_cur = np.histogram(current, edges)[0] / max(len(current), 1)
    p_ref, p_cur = np.clip(p_ref, eps, None), np.clip(p_cur, eps, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def data_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    per_feature = {}
    for f in FEATURES:
        ks = ks_2samp(reference[f], current[f])
        per_feature[f] = {"psi": psi(reference[f].to_numpy(), current[f].to_numpy()),
                          "ks": float(ks.statistic), "p_value": float(ks.pvalue)}
    drifted = [f for f, v in per_feature.items() if v["psi"] > PSI_ALERT]
    return {"features": per_feature, "drifted": drifted, "alert": len(drifted) >= DRIFT_MIN_FEATURES}


def score_drift(ref_scores: np.ndarray, cur_scores: np.ndarray) -> float:
    return psi(ref_scores, cur_scores)


def performance_alert(window_metrics: list[dict]) -> tuple[float, bool]:
    """Rappel agrégé sur la fenêtre (somme des TP / somme des fraudes) : plus stable qu'une moyenne."""
    tp = sum(m["tp"] for m in window_metrics)
    frauds = sum(m["tp"] + m["fn"] for m in window_metrics)
    recall = tp / frauds if frauds else 1.0
    return recall, frauds >= 10 and recall < RECALL_ALERT
