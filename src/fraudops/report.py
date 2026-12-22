"""Figures du rapport à partir de reports/simulation.json."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FEATURES, FIGURES, REPORTS

COLORS = {"static": "#9ca3af", "periodic": "#f59e0b", "triggered": "#0f766e"}
LABELS = {"static": "Modèle figé", "periodic": "Réentraînement périodique (6 h)",
          "triggered": "Réentraînement sur alerte"}


def main() -> None:
    sim = json.loads((REPORTS / "simulation.json").read_text(encoding="utf-8"))
    res, sc = sim["results"], sim["scenario"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Coût cumulé
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for p, r in res.items():
        cum = np.cumsum([h["metrics"]["cost"] for h in r["history"]])
        ax.plot(range(1, len(cum) + 1), cum, color=COLORS[p], lw=2.4, label=f"{LABELS[p]} ({cum[-1]:,.0f})".replace(",", " "))
        for h in r["history"]:
            if h["promoted"] and p == "triggered":
                ax.axvline(h["t"] + 1, color=COLORS[p], alpha=0.25, lw=1)
    ax.axvspan(sc["concept_start"] + 0.5, len(res["static"]["history"]) + 0.5, color="#fee2e2", alpha=0.35, lw=0)
    ax.text(sc["concept_start"] + 0.8, ax.get_ylim()[1] * 0.92, "fraudeurs qui changent de méthode", fontsize=8.5,
            color="#991b1b")
    ax.axvline(sc["covariate_start"] + 0.5, color="#991b1b", ls=":", lw=1)
    ax.text(sc["covariate_start"] + 0.7, ax.get_ylim()[1] * 0.80, "hausse des montants", fontsize=8.5, color="#991b1b")
    ax.set_xlabel("Heure de production"); ax.set_ylabel("Coût cumulé (fraudes ratées + fausses alertes)")
    ax.set_title("Coût cumulé selon la politique de maintenance du modèle")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGURES / "cout_cumule.png", dpi=160); plt.close(fig)

    # 2. Rappel glissant
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for p, r in res.items():
        ax.plot([h["t"] + 1 for h in r["history"]], [h["recall_window"] for h in r["history"]], color=COLORS[p],
                lw=2.2, label=LABELS[p])
    ax.axhline(0.7, color="#991b1b", ls="--", lw=1, label="Seuil d'alerte (70 %)")
    ax.set_ylim(0, 1.05); ax.set_xlabel("Heure de production"); ax.set_ylabel("Rappel (4 dernières heures)")
    ax.set_title("Part des fraudes détectées au fil du temps"); ax.legend(fontsize=8.5, frameon=False, ncol=2)
    ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(FIGURES / "rappel_glissant.png", dpi=160); plt.close(fig)

    # 3. Cartes de chaleur du PSI : référence naïve (journée entière) vs même heure de la veille
    hist = res["static"]["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.6), sharey=True)
    for ax, key, title in [(axes[0], "psi_naive", "Référence naïve : toute la journée d'hier"),
                           (axes[1], "psi", "Référence saisonnière : même heure hier")]:
        mat = np.array([[h[key][f] for h in hist] for f in FEATURES])
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.5)
        ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7.5)
        ax.set_xticks(range(0, len(hist), 2), [h["t"] + 1 for h in hist][::2], fontsize=7)
        ax.set_xlabel("Heure de production"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, label="PSI (> 0,2 = dérive importante)", shrink=0.8)
    fig.suptitle("Dérive des variables : l'importance d'une bonne référence", fontsize=12)
    fig.savefig(FIGURES / "psi_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 4. Bilan
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ps = list(res)
    x = np.arange(len(ps))
    rec = [res[p]["total"]["recall"] for p in ps]
    pre = [res[p]["total"]["precision"] for p in ps]
    ax.bar(x - 0.18, rec, 0.36, color=[COLORS[p] for p in ps], label="Rappel")
    ax.bar(x + 0.18, pre, 0.36, color=[COLORS[p] for p in ps], alpha=0.45, label="Précision")
    for i, (a, b) in enumerate(zip(rec, pre)):
        ax.text(i - 0.18, a + 0.02, f"{a:.0%}", ha="center", fontsize=9)
        ax.text(i + 0.18, b + 0.02, f"{b:.0%}", ha="center", fontsize=9)
    ax.set_xticks(x, [LABELS[p] for p in ps], fontsize=8.5); ax.set_ylim(0, 1.1)
    ax.set_title("Bilan sur 24 h de production (rappel plein, précision clair)")
    fig.tight_layout(); fig.savefig(FIGURES / "bilan.png", dpi=160); plt.close(fig)
    print("Figures enregistrées dans", FIGURES)


if __name__ == "__main__":
    main()
