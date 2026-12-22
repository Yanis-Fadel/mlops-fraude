"""Données : chargement, découpage temporel en « référence » et en flux de production, et
injection de dérives contrôlées pour tester la chaîne MLOps (stress test).

Le jeu de données couvre 48 heures. Les 24 premières heures servent à entraîner le premier
modèle ; les 24 suivantes sont rejouées heure par heure comme si elles arrivaient en production.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA, FEATURES, SEED, TARGET

# Variables qui portent la « signature » des fraudes dans ce jeu de données
OLD_SIGNATURE = ["V14", "V12", "V10", "V17", "V4"]
# Variables utilisées par les fraudeurs « nouvelle génération » dans le scénario de dérive
NEW_SIGNATURE = ["V2", "V5", "V8"]


def load(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or DATA)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def split_reference_stream(df: pd.DataFrame, hours_ref: int = 24, batch_hours: int = 1):
    """Référence = premières heures ; flux = lots horaires suivants (liste de DataFrames)."""
    hour = (df["Time"] // 3600).astype(int)
    ref = df[hour < hours_ref].copy()
    stream = [g.copy() for _, g in df[hour >= hours_ref].groupby((hour[hour >= hours_ref] - hours_ref) // batch_hours)]
    return ref, stream


@dataclass
class DriftScenario:
    """Dérives progressives appliquées au flux de production.

    - concept drift (à partir de `concept_start`) : les fraudeurs changent de méthode. L'ancienne
      signature s'efface (les fraudes ressemblent aux transactions normales sur ces variables) et une
      nouvelle apparaît sur d'autres variables. Un modèle figé devient aveugle ; un modèle réentraîné
      sur des données récentes étiquetées peut apprendre la nouvelle signature.
    - data drift (à partir de `covariate_start`) : les montants augmentent (inflation, nouvelle
      clientèle) et certaines variables se décalent pour toutes les transactions.
    """

    concept_start: int = 6
    concept_ramp: int = 6
    concept_max: float = 0.85
    covariate_start: int = 14
    amount_factor: float = 1.8
    shift_features: tuple = ("V1", "V3", "V7")
    shift_sigma: float = 0.6

    def apply(self, batch: pd.DataFrame, t: int, ref_stats: dict, rng: np.random.Generator) -> pd.DataFrame:
        b = batch.copy()
        if t >= self.concept_start:
            a = self.concept_max * min(1.0, (t - self.concept_start + 1) / self.concept_ramp)
            fraud = b[TARGET] == 1
            for f in OLD_SIGNATURE:
                b.loc[fraud, f] = b.loc[fraud, f] + a * (ref_stats["mean0"][f] - b.loc[fraud, f])
            for f in NEW_SIGNATURE:
                b.loc[fraud, f] = b.loc[fraud, f] + a * 3.0 * ref_stats["std0"][f] \
                    + rng.normal(0, 0.3 * ref_stats["std0"][f], fraud.sum())
        if t >= self.covariate_start:
            b["Amount"] = b["Amount"] * self.amount_factor
            for f in self.shift_features:
                b[f] = b[f] + self.shift_sigma * ref_stats["std0"][f]
        return b


def reference_stats(ref: pd.DataFrame) -> dict:
    legit = ref[ref[TARGET] == 0]
    return {"mean0": legit[FEATURES].mean(), "std0": legit[FEATURES].std()}


def production_stream(df: pd.DataFrame, scenario: DriftScenario | None = None):
    ref, stream = split_reference_stream(df)
    if scenario is None:
        return ref, stream
    rng, stats = np.random.default_rng(SEED), reference_stats(ref)
    return ref, [scenario.apply(b, t, stats, rng) for t, b in enumerate(stream)]
