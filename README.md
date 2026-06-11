# Interprétabilité ML — SHAP, PDP & ICE

> **Expliquer les prédictions d'un modèle Machine Learning aux équipes métier**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Domaine](https://img.shields.io/badge/Domaine-Machine%20Learning-green)
![Statut](https://img.shields.io/badge/Statut-Portfolio-orange)
![Données](https://img.shields.io/badge/Données-Simulées%2FAnonymisées-lightgrey)

---

## Contexte métier

L'adoption des modèles de Machine Learning en entreprise est freinée par leur manque de transparence. Les équipes métier et les régulateurs exigent des explications claires sur les décisions algorithmiques.

---

## Problème traité

Rendre les prédictions d'un RandomForestClassifier explicables à différents niveaux : importance globale des variables, impact individuel par prédiction (SHAP waterfall), et effet marginal d'une variable (PDP/ICE).

---

## Solution proposée

SHAP TreeExplainer pour l'importance globale (beeswarm) et locale (waterfall), PartialDependenceDisplay pour les PDP/ICE, analyse des erreurs du modèle pour identifier les zones de faiblesse.

---

## Technologies utilisées

| Outil | Usage |
|-------|-------|
| Python 3.10+ | Langage principal |
| pandas / numpy | Manipulation des données |
| scikit-learn | Machine Learning & preprocessing |
| matplotlib / seaborn | Visualisation |
| Jupyter Notebook | Exploration interactive |

> Voir `requirements.txt` pour la liste complète.

---

## Structure du projet

```
machine-learning-interpretability/
├── README.md              ← Ce fichier
├── PORTFOLIO.md           ← Documentation complète du cas d'usage
├── .gitignore
├── requirements.txt
├── notebooks/             ← Jupyter Notebooks d'exploration
├── src/                   ← Code Python modulaire
├── data_sample/           ← Données simulées (anonymisées)
├── figures/               ← Graphiques et visualisations
├── reports/               ← Rapports et synthèses
└── docs/                  ← Documentation complémentaire
```

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/TSAGUE25/machine-learning-interpretability.git
cd machine-learning-interpretability

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate    # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer Jupyter
jupyter notebook
```

---

## Métriques clés (données simulées)

```
ROC-AUC, F1-Score, SHAP values, Permutation Importance
```

---

## Valeur métier

Confiance accrue des utilisateurs métier. Détection de biais. Conformité réglementaire.

---

## Limites

SHAP sur RandomForest uniquement (TreeExplainer). Pas de LIME implémenté.

---

## Prochaines améliorations

Extension à XGBoost, LightGBM. LIME pour comparaison. Interface Streamlit.

---

## Avertissement — Confidentialité

> **Toutes les données utilisées dans ce projet sont simulées, synthétiques ou anonymisées.**
> Aucune donnée réelle, confidentielle ou propriétaire n'est présente dans ce dépôt.
> Ce projet est un cas d'usage pédagogique à destination du portfolio professionnel d'Emmanuel TSAGUE.

---

## Contributors

**TSAGUE EMMANUEL** - Data Scientist  
Specialise en Machine Learning, Data Analysis et systemes decisionnels.  
Formation Datascientest 2024 | EDF MAD EDVANCE  
Email : [emmatsague@yahoo.fr](mailto:emmatsague@yahoo.fr)  
LinkedIn : [emmanuel-tsague-114295414](https://www.linkedin.com/in/emmanuel-tsague-114295414)  
GitHub : [github.com/TSAGUE25](https://github.com/TSAGUE25)

