# MLOps — détection de fraude surveillée et réentraînée automatiquement

[![Tests](https://github.com/Yanis-Fadel/mlops-fraude/actions/workflows/ci.yml/badge.svg)](https://github.com/Yanis-Fadel/mlops-fraude/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2)
![Licence](https://img.shields.io/badge/licence-MIT-green)

Un modèle de détection de fraude bancaire ne reste pas bon tout seul : les fraudeurs changent de méthode et les
habitudes des clients évoluent. Ce projet construit **tout ce qu'il y a autour du modèle** : suivi des expériences,
registre de versions, API de scoring, surveillance de la dérive et réentraînement automatique, puis **mesure ce que
chaque stratégie rapporte** sur 24 heures de production simulée.

## Résultat principal

Avec une fraude qui change de signature au fil des heures :

| Stratégie | Coût total | Fraudes détectées | Précision | Réentraînements |
|---|---|---|---|---|
| Modèle figé | 15 170 | 34 % | 23 % | 0 |
| Réentraînement toutes les 6 h | 6 335 | 73 % | 51 % | 3 |
| **Réentraînement sur alerte** | **5 340** | **78 %** | **53 %** | 5 |

*Coût = 100 par fraude manquée + 5 par fausse alerte. Sans aucun modèle, le coût serait de 21 100.*

**−65 % de coût** par rapport au modèle figé. Contrôle : **sans dérive simulée**, les trois stratégies coûtent
presque pareil (4 610 / 4 560 / 4 465) : le système ne se réentraîne pas pour rien.

![Coût cumulé](reports/figures/cout_cumule.png)

## Architecture

```
 transactions ──► API FastAPI ──► modèle « champion » (registre MLflow)
                      │
                      └─► journal des prédictions ──► surveillance (PSI, KS, rappel glissant)
                                                              │ alerte
                                                              ▼
                                         réentraînement ──► challenger ──► promu s'il fait mieux
```

1. **Données** : jeu public *Credit Card Fraud Detection* (284 807 transactions, 0,17 % de fraudes). Le premier jour
   sert de référence, le second est rejoué heure par heure comme un flux de production.
2. **Dérive simulée** : la signature de la fraude change progressivement à partir de la 6e heure (dérive de concept),
   puis les montants et certaines variables se décalent à partir de la 14e heure (dérive des données).
3. **Surveillance** :
   - **PSI** et test de **Kolmogorov-Smirnov** par variable, comparés à **la même heure de la veille** (la nuit ne
     ressemble pas au jour : une référence naïve sur toute la journée déclenchait une alerte 24 heures sur 24) ;
   - PSI des scores du modèle ;
   - **rappel glissant** sur 4 heures, une fois les étiquettes connues.
4. **Réentraînement** sur les 8 dernières heures étiquetées + la référence, les données récentes pesant 5 fois plus.
5. **Champion / challenger** : le nouveau modèle n'est promu que s'il coûte moins cher que l'actuel sur les
   dernières données.
6. **MLflow** : chaque entraînement est tracé (paramètres, métriques, raison), chaque modèle est versionné et l'alias
   `champion` désigne celui que sert l'API.

![Dérive](reports/figures/psi_heatmap.png)

## Lancer le projet

Données : télécharger `creditcard.csv` depuis
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) et le placer dans `data/`.

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=src

python -m fraudops.simulate               # 24 h de production, 3 stratégies, suivi MLflow
python -m fraudops.simulate --no-drift    # expérience de contrôle
python -m fraudops.report                 # figures
uvicorn fraudops.api:app --port 8000      # API (doc interactive : http://localhost:8000/docs)
streamlit run dashboard.py                # tableau de bord de surveillance
mlflow ui --backend-store-uri sqlite:///mlflow.db   # historique des modèles
python -m pytest -q
```

Ou avec Docker : `docker compose up` (MLflow sur le port 5000, API sur 8000, tableau de bord sur 8501).

### Exemple d'appel

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"transactions": [{"V1": -1.36, "V2": -0.07, ..., "V28": -0.02, "Amount": 149.62}]}'
# {"model_version": "6", "latency_ms": 12.4, "predictions": [{"score": 0.0004, "fraud": 0}]}
```

## Structure

```
src/fraudops/
  config.py      chemins, coûts, seuils d'alerte
  data.py        découpage référence / flux, scénario de dérive
  model.py       entraînement, choix du seuil au coût minimal, évaluation
  monitoring.py  PSI, Kolmogorov-Smirnov, dérive des scores, alerte de performance
  registry.py    MLflow : suivi, registre, alias champion
  simulate.py    rejeu de la production et des trois stratégies
  api.py         API de scoring FastAPI avec journalisation
  report.py      figures
dashboard.py     tableau de bord Streamlit
Dockerfile, docker-compose.yml
```

## Limites

- La dérive est **simulée** (le jeu de données ne couvre que deux jours) : les chiffres illustrent la méthode, pas
  un résultat bancaire réel.
- On suppose que les étiquettes (fraude ou non) arrivent une heure après ; en réalité, il faut souvent des jours.
- Les variables V1 à V28 sont anonymisées (ACP) : impossible d'interpréter métier ce qui dérive.

## Données et licence

Jeu de données *Credit Card Fraud Detection* (ULB Machine Learning Group, Worldline), licence
[ODbL](https://opendatacommons.org/licenses/odbl/1-0/), non redistribué ici. Code sous licence MIT.

## Auteur

**Yanis Fadel SOMDA** · [GitHub](https://github.com/Yanis-Fadel) · [Portfolio](https://yanis-fadel.github.io)
