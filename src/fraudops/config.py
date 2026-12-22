"""Paramètres centraux du projet (chemins, coûts métier, seuils de surveillance)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("FRAUD_DATA", ROOT / "data" / "creditcard.csv"))
if not DATA.exists() and (ROOT.parent / "detection-fraude" / "data" / "creditcard.csv").exists():
    DATA = ROOT.parent / "detection-fraude" / "data" / "creditcard.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
ARTIFACTS = (ROOT / "mlartifacts").as_uri()
EXPERIMENT = "fraude-mlops"
MODEL_NAME = "detecteur-fraude"

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
SEED = 42

# Coût métier : une fraude ratée coûte 100, une fausse alerte (vérification manuelle) coûte 5
COST_FN, COST_FP = 100.0, 5.0

# Surveillance
PSI_ALERT = 0.2                # PSI > 0,2 : dérive importante d'une variable
DRIFT_MIN_FEATURES = 3         # au moins 3 variables en dérive -> alerte « data drift »
RECALL_ALERT = 0.70            # rappel glissant sous 70 % -> alerte « performance »
WINDOW = 4                     # fenêtre glissante (en lots) pour les métriques de performance
RETRAIN_WINDOW = 8             # lots récents étiquetés utilisés pour réentraîner
COOLDOWN = 3                   # lots minimum entre deux réentraînements
