"""Suivi des expériences et registre de modèles avec MLflow.

Chaque entraînement devient un « run » (paramètres, métriques, artefacts). Les modèles validés sont
enregistrés dans le registre sous un nom unique et versionnés ; l'alias « champion » désigne la
version servie en production. L'API charge toujours `models:/detecteur-fraude@champion`.
"""
from __future__ import annotations

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from .config import ARTIFACTS, EXPERIMENT, FEATURES, MLFLOW_URI, MODEL_NAME
from .model import FraudModel


class FraudPyfunc(mlflow.pyfunc.PythonModel):
    """Emballage MLflow : renvoie le score et la décision (score >= seuil)."""

    def __init__(self, model: FraudModel):
        self.model = model

    def predict(self, context, model_input: pd.DataFrame, params=None):
        scores = self.model.score(model_input)
        return pd.DataFrame({"score": scores, "fraud": (scores >= self.model.threshold).astype(int)})


def setup() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def log_and_register(model: FraudModel, sample: pd.DataFrame, params: dict, metrics: dict,
                     tags: dict | None = None, promote: bool = False) -> str:
    """Journalise un modèle entraîné, l'enregistre et le promeut éventuellement « champion »."""
    client = setup()
    with mlflow.start_run(run_name=tags.get("reason", "train") if tags else "train", nested=mlflow.active_run() is not None):
        mlflow.log_params({**params, "threshold": round(model.threshold, 5)})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.set_tags(tags or {})
        out = FraudPyfunc(model).predict(None, sample[FEATURES].head(5))
        info = mlflow.pyfunc.log_model(name="model", python_model=FraudPyfunc(model),
                                       signature=infer_signature(sample[FEATURES].head(5), out),
                                       input_example=sample[FEATURES].head(2), registered_model_name=MODEL_NAME)
    version = str(info.registered_model_version)
    if promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
    return version


def load_champion():
    setup()
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")


def champion_version() -> str | None:
    try:
        return setup().get_model_version_by_alias(MODEL_NAME, "champion").version
    except Exception:
        return None
