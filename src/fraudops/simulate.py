"""Rejoue 24 heures de production et compare trois politiques de maintenance du modèle :

- « figé »          : le modèle initial n'est jamais mis à jour ;
- « périodique »    : réentraînement toutes les 6 heures, quoi qu'il arrive ;
- « sur alerte »    : réentraînement déclenché par la surveillance (dérive des données ou
                      chute du rappel), avec comparaison champion / challenger avant promotion.

Usage : python -m fraudops.simulate [--no-drift] [--no-mlflow]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from .config import COOLDOWN, FEATURES, REPORTS, RETRAIN_WINDOW, TARGET, WINDOW
from .data import DriftScenario, load, production_stream
from .model import FraudModel, evaluate, time_split, train
from .monitoring import data_drift, performance_alert, score_drift


def retrain(ref_train: pd.DataFrame, labeled: list[pd.DataFrame]) -> FraudModel:
    """Réentraîne sur la référence + les lots récents étiquetés (pondérés ×5 : le présent compte plus).
    Le seuil est recalibré sur les deux lots les plus récents."""
    recent = labeled[-RETRAIN_WINDOW:]
    train_recent, valid = recent[:-2], pd.concat(recent[-2:])
    tr = pd.concat([ref_train] + train_recent)
    w = np.concatenate([np.ones(len(ref_train))] + [np.full(len(b), 5.0) for b in train_recent])
    return train(tr, valid, sample_weight=w)


def hour_of_day(df: pd.DataFrame) -> pd.Series:
    return (df["Time"] // 3600).astype(int) % 24


def run_policy(policy: str, ref: pd.DataFrame, stream: list[pd.DataFrame], log_mlflow: bool = False) -> dict:
    ref_train, ref_valid = time_split(ref)
    champion = train(ref_train, ref_valid)
    ref_hod = hour_of_day(ref)
    acknowledged: set[str] = set()             # variables dont la dérive a été « acquittée » par un réentraînement
    ref_scores = champion.score(ref_valid)
    if log_mlflow:
        from .registry import log_and_register
        log_and_register(champion, ref_valid, {"policy": policy, "trained_on": "reference"},
                         evaluate(champion, ref_valid), {"reason": "initial"}, promote=True)

    labeled, history, last_retrain, version = [], [], -COOLDOWN, 1
    for t, batch in enumerate(stream):
        m = evaluate(champion, batch)                       # décisions prises en production
        # Référence saisonnière : la même heure de la veille (la nuit ne ressemble pas au jour)
        same_hour = ref[ref_hod == int(hour_of_day(batch).iloc[0])]
        drift = data_drift(same_hour, batch)
        naive = data_drift(ref_train, batch)                # surveillance naïve, pour comparaison
        new_drift = [f for f in drift["drifted"] if f not in acknowledged]
        drift["alert"] = len(new_drift) >= 3
        s_drift = score_drift(ref_scores, champion.score(batch))
        labeled.append(batch)                               # les étiquettes arrivent ensuite
        window = [h["metrics"] for h in history[-(WINDOW - 1):]] + [m]
        recall_w, perf_alert = performance_alert(window)

        reason = None
        if policy == "periodic" and t > 0 and t % 6 == 0:
            reason = "périodique"
        elif policy == "triggered" and t - last_retrain >= COOLDOWN and len(labeled) >= 4:
            if perf_alert:
                reason = "alerte performance"
            elif drift["alert"]:
                reason = "alerte dérive"
        promoted = False
        if reason and len(labeled) >= 4:
            challenger = retrain(ref_train, labeled)
            holdout = pd.concat(labeled[-2:])
            c_new, c_old = evaluate(challenger, holdout)["cost"], evaluate(champion, holdout)["cost"]
            last_retrain = t
            if policy == "periodic" or c_new <= c_old:
                champion, promoted, version = challenger, True, version + 1
                acknowledged |= set(drift["drifted"])       # le nouveau modèle a vu ces distributions
                ref_scores = champion.score(holdout)
            if log_mlflow:
                from .registry import log_and_register
                log_and_register(challenger, holdout, {"policy": policy, "batch": t},
                                 {**evaluate(challenger, holdout), "champion_cost": c_old},
                                 {"reason": reason, "promoted": str(promoted)}, promote=promoted)
        history.append({"t": t, "metrics": m, "recall_window": recall_w, "n_drifted": len(drift["drifted"]), "n_drifted_naive": len(naive["drifted"]),
                        "naive_alert": naive["alert"], "new_drift": new_drift,
                        "drifted": drift["drifted"], "score_psi": s_drift, "data_alert": drift["alert"],
                        "perf_alert": perf_alert, "retrain": reason, "promoted": promoted, "version": version,
                        "psi": {f: round(v["psi"], 4) for f, v in drift["features"].items()},
                        "psi_naive": {f: round(v["psi"], 4) for f, v in naive["features"].items()}})
    tot = {k: sum(h["metrics"][k] for h in history) for k in ("tp", "fp", "fn", "cost", "cost_no_model")}
    tot["recall"] = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    tot["precision"] = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
    tot["retrains"] = sum(1 for h in history if h["retrain"])
    tot["promotions"] = sum(1 for h in history if h["promoted"])
    tot["data_alerts"] = sum(1 for h in history if h["data_alert"])
    tot["naive_alerts"] = sum(1 for h in history if h["naive_alert"])
    return {"policy": policy, "total": tot, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    df = load()
    scenario = None if args.no_drift else DriftScenario()
    ref, stream = production_stream(df, scenario)
    print(f"Référence : {len(ref):,} transactions ({int(ref[TARGET].sum())} fraudes) ; "
          f"flux : {len(stream)} lots horaires, {sum(len(b) for b in stream):,} transactions")
    results = {}
    for policy in ("static", "periodic", "triggered"):
        r = run_policy(policy, ref, stream, log_mlflow=(policy == "triggered" and not args.no_mlflow))
        results[policy] = r
        t = r["total"]
        print(f"  {policy:10s} coût={t['cost']:8.0f}  rappel={t['recall']:.1%}  précision={t['precision']:.1%}  "
              f"réentraînements={t['retrains']}  promotions={t['promotions']}")
    REPORTS.mkdir(exist_ok=True)
    name = "simulation_sans_derive.json" if args.no_drift else "simulation.json"
    (REPORTS / name).write_text(json.dumps({"scenario": None if scenario is None else scenario.__dict__,
                                            "results": results}, indent=1, ensure_ascii=False, default=str),
                                encoding="utf-8")
    print(f"Terminé en {time.time() - t0:.0f}s -> reports/{name}")


if __name__ == "__main__":
    main()
