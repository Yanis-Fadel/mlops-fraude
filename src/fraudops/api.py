"""API de scoring (FastAPI) : sert la version « champion » du registre MLflow.

- GET  /health                 état du service et version servie
- POST /predict                liste de transactions -> score et décision pour chacune
- POST /reload                 recharge le champion (après une promotion)
Chaque prédiction est journalisée (reports/predictions.csv) pour la surveillance.

Lancement : uvicorn fraudops.api:app --port 8000
"""
from __future__ import annotations

import csv
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import FEATURES, REPORTS
from .registry import champion_version, load_champion

state: dict = {"model": None, "version": None, "loaded_at": None}
LOG = REPORTS / "predictions.csv"


class Transaction(BaseModel):
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float  # noqa: E702
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float  # noqa: E702
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float  # noqa: E702
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float  # noqa: E702
    Amount: float = Field(ge=0)


class Batch(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=10_000)


def _load() -> None:
    state["model"], state["version"] = load_champion(), champion_version()
    state["loaded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def startup() -> None:
    try:
        _load()
    except Exception as e:  # le service démarre quand même : /health signale l'absence de modèle
        state["error"] = str(e)


@asynccontextmanager
async def lifespan(_app):
    if state["model"] is None:
        startup()
    yield


app = FastAPI(title="Détection de fraude — API de scoring", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok" if state["model"] else "no_model", "model_version": state["version"],
            "loaded_at": state["loaded_at"]}


@app.post("/reload")
def reload():
    _load()
    return health()


@app.post("/predict")
def predict(batch: Batch):
    if state["model"] is None:
        raise HTTPException(503, "Aucun modèle champion disponible")
    t0 = time.perf_counter()
    X = pd.DataFrame([t.model_dump() for t in batch.transactions])[FEATURES]
    out = state["model"].predict(X)
    latency = (time.perf_counter() - t0) * 1000
    _log(X, out)
    return {"model_version": state["version"], "latency_ms": round(latency, 2),
            "predictions": [{"score": round(float(s), 5), "fraud": int(f)} for s, f in zip(out["score"], out["fraud"])]}


def _log(X: pd.DataFrame, out: pd.DataFrame) -> None:
    REPORTS.mkdir(exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "model_version", "amount", "score", "fraud"])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for a, s, d in zip(X["Amount"], out["score"], out["fraud"]):
            w.writerow([now, state["version"], round(float(a), 2), round(float(s), 5), int(d)])
