"""Tableau de bord de surveillance (Streamlit) : dérive, performance, versions du modèle, état de l'API."""
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).parent
API = os.environ.get("API_URL", "http://localhost:8000")
LABELS = {"static": "Modèle figé", "periodic": "Réentraînement périodique", "triggered": "Réentraînement sur alerte"}

st.set_page_config(page_title="Surveillance — détection de fraude", page_icon="📈", layout="wide")
st.title("📈 Surveillance du modèle de détection de fraude")

sim_path = ROOT / "reports" / "simulation.json"
if not sim_path.exists():
    st.info("Lancez d'abord `python -m fraudops.simulate` pour générer les données de surveillance.")
    st.stop()
sim = json.loads(sim_path.read_text(encoding="utf-8"))
res = sim["results"]

with st.sidebar:
    st.subheader("API de scoring")
    try:
        h = requests.get(f"{API}/health", timeout=2).json()
        st.success(f"En ligne — modèle v{h['model_version']}") if h["status"] == "ok" else st.warning("Aucun modèle")
    except requests.RequestException:
        st.error("API injoignable")
    policy = st.radio("Politique affichée", list(res), format_func=LABELS.get, index=2)

cols = st.columns(len(res))
for c, (p, r) in zip(cols, res.items()):
    t = r["total"]
    c.metric(LABELS[p], f"coût {t['cost']:,.0f}".replace(",", " "),
             f"rappel {t['recall']:.0%} · précision {t['precision']:.0%}", delta_color="off")

st.subheader("Coût cumulé")
cum = pd.DataFrame({LABELS[p]: pd.Series([h["metrics"]["cost"] for h in r["history"]]).cumsum()
                    for p, r in res.items()})
cum.index = cum.index + 1
st.line_chart(cum, x_label="Heure de production", y_label="Coût cumulé")

hist = res[policy]["history"]
c1, c2 = st.columns(2)
with c1:
    st.subheader("Rappel glissant (4 h)")
    st.line_chart(pd.DataFrame({"rappel": [h["recall_window"] for h in hist]}, index=range(1, len(hist) + 1)))
with c2:
    st.subheader("Variables en dérive (PSI > 0,2)")
    st.bar_chart(pd.DataFrame({"même heure hier": [h["n_drifted"] for h in hist],
                               "référence naïve": [h["n_drifted_naive"] for h in hist]}, index=range(1, len(hist) + 1)))

st.subheader("Journal des décisions")
log = pd.DataFrame([{"heure": h["t"] + 1, "version": h["version"], "fraudes": h["metrics"]["frauds"],
                     "détectées": h["metrics"]["tp"], "fausses alertes": h["metrics"]["fp"],
                     "coût": h["metrics"]["cost"], "alerte données": h["data_alert"],
                     "alerte performance": h["perf_alert"], "réentraînement": h["retrain"] or "",
                     "promu": "✅" if h["promoted"] else ""} for h in hist])
st.dataframe(log, hide_index=True, width="stretch")

st.subheader("PSI par variable (heure choisie)")
t = st.slider("Heure", 1, len(hist), len(hist))
psi = pd.Series(hist[t - 1]["psi"]).sort_values(ascending=False).head(12)
st.bar_chart(psi)
