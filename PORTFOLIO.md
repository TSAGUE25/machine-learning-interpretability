# CAS D'USAGE 6 — Interprétabilité d'un Modèle Machine Learning
## Expliquer les prédictions aux métiers pour rendre le ML acceptable et actionnable

> **Auteur :** Emmanuel TSAGUE — Data Scientist / Data Analyst  
> **Domaine :** Machine Learning, Explicabilité, XAI, Aide à la décision  
> **Repository GitHub :** `machine-learning-interpretability`  
> **Statut :** Portfolio — données simulées  
> **Date :** Juin 2026

---

## 1. TITRE ET RÉSUMÉ EXÉCUTIF

**"Interprétabilité d'un modèle Machine Learning — Rendre les prédictions compréhensibles pour les décideurs métier"**

> **Interprétabilité (ou explicabilité) :** capacité à comprendre pourquoi un modèle prend une décision. Un modèle peut être très performant mais refusé par les équipes métier si elles ne comprennent pas sur quelle base il prédit.

> **XAI (eXplainable Artificial Intelligence) :** domaine de l'IA qui développe des méthodes pour rendre les décisions des modèles compréhensibles par les humains.

Un modèle Random Forest prédit le risque d'anomalie d'un équipement industriel. Les techniciens demandent : "Pourquoi cet équipement est-il classé à risque ?" Ce projet démontre comment expliquer les prédictions individuelles et globales avec SHAP, l'importance des variables et les graphiques PDP/ICE.

**Résultats hypothétiques :** modèle avec ROC-AUC = 0,87, top 3 variables explicatives identifiées, explications individuelles pour chaque prédiction critique.

---

## 2. CONTEXTE MÉTIER

Un modèle ML n'est utile que s'il est utilisé. Pour être utilisé, il doit être compris. Dans les environnements industriels, énergétiques ou financiers réglementés, la réglementation impose souvent de pouvoir justifier une décision algorithmique :

- **Crédit** : pourquoi ce client a-t-il été refusé ? (loi RGPD, article 22)
- **Maintenance** : pourquoi cet équipement est-il classé à risque ?
- **Qualité** : pourquoi cette pièce est-elle rejetée ?
- **RH** : pourquoi ce candidat n'a-t-il pas été présélectionné ?

> **RGPD Article 22 :** le droit à l'explication — toute personne a le droit de ne pas faire l'objet d'une décision entièrement automatisée ayant un effet juridique significatif sur elle, et d'obtenir une explication sur cette décision.

---

## 3. POURQUOI CE SUJET EXISTE

| Raison | Impact |
|--------|--------|
| **Confiance** | Les équipes n'utiliseront pas un modèle "boîte noire" | Adoption bloquée |
| **Réglementation** | RGPD, Bâle III (banque), etc. imposent la justification | Risque légal |
| **Débogage** | Comprendre pourquoi le modèle se trompe pour l'améliorer | Qualité |
| **Biais** | Vérifier que le modèle ne discrimine pas | Éthique |
| **Amélioration continue** | Identifier les variables importantes pour enrichir les données | Performance |

---

## 4. PROBLÈME MÉTIER

> "Notre modèle prédit correctement 87 % du temps, mais les techniciens refusent de l'utiliser. Ils disent qu'ils ne comprennent pas pourquoi il alerte sur certains équipements."

**Défis :**
1. Expliquer globalement quelles variables influencent le modèle
2. Expliquer localement pourquoi une prédiction spécifique a été faite
3. Identifier et corriger les biais éventuels
4. Rendre les explications compréhensibles pour des non-data scientists
5. Valider que le modèle utilise les "bonnes" variables selon l'expertise métier

---

## 5. OBJECTIFS DU PROJET

| Objectif | Méthode | Livrable |
|----------|---------|----------|
| Expliquer globalement | Feature Importance, SHAP global | Graphique importance variables |
| Expliquer localement | SHAP local, LIME | Fiche d'explication par prédiction |
| Visualiser les effets | PDP, ICE | Graphiques effet des variables |
| Détecter les biais | Analyse d'erreurs par segment | Rapport de biais |
| Communiquer | Fiches explicatives métier | Document non-technique |

---

## 6. DONNÉES UTILISÉES

> **Données simulées — cas équipements industriels.**

```python
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

np.random.seed(42)

# Génération d'un dataset de classification binaire simulé
# représentant des équipements industriels avec leur risque de panne
X, y = make_classification(
    n_samples=2000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    n_classes=2,
    weights=[0.85, 0.15],  # 15% de pannes (classe déséquilibrée)
    random_state=42
)

feature_names = [
    "temperature_moy",    # Température moyenne (°C)
    "vibration_rms",      # Vibration RMS (mm/s)
    "pression_bar",       # Pression (bar)
    "courant_amp",        # Courant électrique (A)
    "duree_fonctionnement",# Heures de fonctionnement depuis dernière maintenance
    "nb_demarrages",      # Nombre de démarrages du mois
    "taux_charge_pct",    # Taux de charge moyen (%)
    "age_equipement_ans", # Âge de l'équipement en années
    "temperature_ambiante",# Température ambiante (°C)
    "nb_alertes_mois"     # Nombre d'alertes le mois précédent
]

df = pd.DataFrame(X, columns=feature_names)
df["panne_30j"] = y  # 1 = panne dans les 30 prochains jours, 0 = pas de panne

df.to_csv("data_sample/equipements_capteurs.csv", index=False)
```

---

## 7. MODÉLISATION

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (roc_auc_score, classification_report,
                              confusion_matrix, RocCurveDisplay)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import shap

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(
    df[feature_names], df["panne_30j"],
    test_size=0.2, random_state=42, stratify=df["panne_30j"]
)

# Entraînement Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",  # Gestion du déséquilibre
    random_state=42
)
rf.fit(X_train, y_train)

# Évaluation
y_pred     = rf.predict(X_test)
y_proba    = rf.predict_proba(X_test)[:, 1]

print("=== PERFORMANCE DU MODÈLE ===")
print(classification_report(y_test, y_pred, target_names=["Normal","À risque"]))
print(f"ROC-AUC : {roc_auc_score(y_test, y_proba):.3f}")
```

---

## 8. MÉTHODES D'INTERPRÉTABILITÉ

### A. Importance des variables (Feature Importance)

> **Feature Importance :** mesure fournie par les modèles de type forêt qui indique combien chaque variable contribue à réduire l'impureté des nœuds dans les arbres. Plus la valeur est élevée, plus la variable est discriminante.

```python
import pandas as pd
import matplotlib.pyplot as plt

# Feature importance intrinsèque du Random Forest
importances = pd.DataFrame({
    "variable":   feature_names,
    "importance": rf.feature_importances_
}).sort_values("importance", ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(importances["variable"], importances["importance"],
         color="steelblue", edgecolor="white")
plt.xlabel("Importance (réduction d'impureté)")
plt.title("Importance des variables — Random Forest")
plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=150)
print(importances)
```

### B. Permutation Importance

> **Permutation Importance :** méthode d'interprétabilité qui mesure la dégradation de la performance du modèle quand on mélange aléatoirement les valeurs d'une variable. Si mélanger une variable dégrade beaucoup la performance, c'est qu'elle est importante.

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(
    rf, X_test, y_test,
    n_repeats=20, random_state=42, n_jobs=-1
)
perm_imp = pd.DataFrame({
    "variable":        feature_names,
    "importance_moy":  result.importances_mean,
    "importance_std":  result.importances_std
}).sort_values("importance_moy", ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(perm_imp["variable"], perm_imp["importance_moy"],
         xerr=perm_imp["importance_std"],
         color="coral", edgecolor="white")
plt.xlabel("Réduction ROC-AUC si variable mélangée")
plt.title("Permutation Importance (plus fiable que l'importance intrinsèque)")
plt.tight_layout()
plt.savefig("figures/permutation_importance.png", dpi=150)
```

### C. SHAP — Explication globale et locale

> **SHAP (SHapley Additive exPlanations) :** méthode mathématiquement fondée sur la théorie des jeux (valeurs de Shapley) qui attribue à chaque variable sa contribution à une prédiction individuelle. SHAP garantit cohérence et fidélité — c'est la méthode de référence en interprétabilité.

> **Valeur SHAP positive :** la variable pousse la prédiction vers la classe positive (risque). **Valeur SHAP négative :** la variable pousse vers la classe négative (normal).

```python
import shap

# Calcul des valeurs SHAP
explainer   = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test)
# shap_values[1] = contributions pour la classe 1 (à risque)
shap_vals_risk = shap_values[1]

# ─── SHAP Summary Plot (vue globale) ──────────────────────
shap.summary_plot(
    shap_vals_risk, X_test,
    feature_names=feature_names,
    show=False
)
plt.savefig("figures/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# ─── SHAP Waterfall (explication individuelle) ────────────
# Explication pour l'équipement n°42 (exemple)
idx = 42
shap.plots.waterfall(
    shap.Explanation(
        values       = shap_vals_risk[idx],
        base_values  = explainer.expected_value[1],
        data         = X_test.iloc[idx].values,
        feature_names= feature_names
    ),
    show=False
)
plt.savefig(f"figures/shap_waterfall_equip_{idx}.png",
            dpi=150, bbox_inches="tight")
plt.close()

# ─── Explication en langage naturel ───────────────────────
def expliquer_prediction(idx, shap_vals, X_data, feature_names, seuil=0.5):
    """Génère une explication textuelle pour un équipement donné."""
    contribs = pd.DataFrame({
        "variable":    feature_names,
        "shap_valeur": shap_vals[idx],
        "valeur_obs":  X_data.iloc[idx].values
    }).sort_values("shap_valeur", key=abs, ascending=False)

    prob = rf.predict_proba(X_data.iloc[[idx]])[0][1]
    decision = "À RISQUE" if prob >= seuil else "NORMAL"

    print(f"\n=== ÉQUIPEMENT #{idx} — Décision : {decision} "
          f"(probabilité : {prob:.1%}) ===")
    print("Facteurs qui AUGMENTENT le risque :")
    for _, row in contribs[contribs["shap_valeur"] > 0.05].head(3).iterrows():
        print(f"  ↑ {row['variable']:25s} = {row['valeur_obs']:.2f} "
              f"(+{row['shap_valeur']:.3f})")
    print("Facteurs qui RÉDUISENT le risque :")
    for _, row in contribs[contribs["shap_valeur"] < -0.05].head(3).iterrows():
        print(f"  ↓ {row['variable']:25s} = {row['valeur_obs']:.2f} "
              f"({row['shap_valeur']:.3f})")

expliquer_prediction(42, shap_vals_risk, X_test, feature_names)
```

### D. PDP — Partial Dependence Plot

> **PDP (Partial Dependence Plot) :** graphique qui montre l'effet marginal d'une variable sur la prédiction, toutes les autres variables étant "moyennées". Il répond à : "comment la probabilité de panne évolue-t-elle quand la vibration augmente ?"

> **ICE (Individual Conditional Expectation) :** version individuelle du PDP — une courbe par observation. Montre si l'effet est homogène ou hétérogène selon les équipements.

```python
from sklearn.inspection import PartialDependenceDisplay

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

PartialDependenceDisplay.from_estimator(
    rf, X_train, features=["vibration_rms","temperature_moy","age_equipement_ans"],
    feature_names=feature_names, kind="both",  # PDP + ICE
    ax=axes
)
plt.suptitle("Partial Dependence Plots — Effet des variables clés sur le risque")
plt.tight_layout()
plt.savefig("figures/pdp_ice.png", dpi=150, bbox_inches="tight")
```

### E. Analyse des erreurs

```python
# Identifier les faux négatifs (pannes manquées) — les plus dangereux
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

# Équipements mal classés
df_erreurs = X_test.copy()
df_erreurs["y_reel"]   = y_test.values
df_erreurs["y_predit"] = y_pred
df_erreurs["proba"]    = y_proba
df_erreurs["erreur"]   = df_erreurs["y_reel"] != df_erreurs["y_predit"]
df_erreurs["type_erreur"] = df_erreurs.apply(
    lambda r: "Faux Négatif (panne manquée)" if r["y_reel"]==1 and r["y_predit"]==0
    else ("Faux Positif (fausse alarme)" if r["y_reel"]==0 and r["y_predit"]==1
    else "Correct"), axis=1
)

# Profil des équipements avec faux négatifs
fn = df_erreurs[df_erreurs["type_erreur"] == "Faux Négatif (panne manquée)"]
print("Profil moyen des équipements dont la panne a été manquée :")
print(fn[feature_names].describe().loc[["mean","50%"]].T)
```

---

## 9. DÉMARCHE ÉTAPE PAR ÉTAPE

```
ÉTAPE 1 : Entraîner et évaluer le modèle (métriques standard)
ÉTAPE 2 : Calculer Feature Importance et Permutation Importance
ÉTAPE 3 : Calculer les valeurs SHAP (globales et individuelles)
ÉTAPE 4 : Tracer les PDP/ICE pour les variables clés
ÉTAPE 5 : Analyser les erreurs (FP, FN) — profiler les cas difficiles
ÉTAPE 6 : Vérifier les biais (performance par segment)
ÉTAPE 7 : Produire des fiches d'explication pour les métiers
ÉTAPE 8 : Valider avec les experts métier : "Est-ce que ça a du sens ?"
```

---

## 10. MÉTRIQUES

| Métrique | Définition | Valeur simulée | Interprétation |
|----------|------------|----------------|----------------|
| **ROC-AUC** | Aire sous la courbe ROC | 0,87 | Bon discriminant |
| **Précision** | Vrais positifs / (VP + FP) | 0,71 | 71 % des alertes sont réelles |
| **Rappel** | Vrais positifs / (VP + FN) | 0,78 | 78 % des pannes sont détectées |
| **F1-score** | Harmonie précision/rappel | 0,74 | Compromis équilibré |
| **PR-AUC** | Aire sous la courbe Précision-Rappel | 0,69 | Référence pour classes déséquilibrées |

> **Courbe ROC :** graphique qui trace le taux de vrais positifs vs le taux de faux positifs pour tous les seuils de décision. Une courbe proche du coin supérieur gauche indique un bon modèle.

> **PR-AUC (Precision-Recall AUC) :** plus pertinent que le ROC-AUC quand les classes sont très déséquilibrées. Si les pannes représentent 5 % des cas, un modèle qui prédit toujours "pas de panne" a un ROC-AUC de 0,5 mais un PR-AUC très bas.

---

## 11. RÉSULTATS SIMULÉS

**Top 3 variables les plus importantes (SHAP) :**
1. `vibration_rms` — contribution SHAP moyenne : +0,18
2. `age_equipement_ans` — contribution SHAP moyenne : +0,12
3. `temperature_moy` — contribution SHAP moyenne : +0,09

**Explication individuelle (équipement #42 — simulé) :**
- Probabilité de panne : 82 %
- Facteur principal : vibration_rms = 8,4 mm/s (seuil normal : < 5) → +0,31 SHAP
- Facteur secondaire : age = 12 ans → +0,18 SHAP
- Facteur protecteur : taux_charge = 45 % (faible) → -0,09 SHAP

---

## 12. VALEUR MÉTIER

| Valeur | Description |
|--------|-------------|
| **Adoption** | Les techniciens font confiance au modèle car ils comprennent ses alertes |
| **Action ciblée** | L'explication dit QUE faire, pas seulement QUOI surveiller |
| **Confiance réglementaire** | Les décisions automatisées peuvent être justifiées |
| **Amélioration** | Les faux négatifs identifiés permettent d'enrichir le modèle |
| **Formation** | Les SHAP plots éduquent les équipes sur les facteurs de risque |

---

## 13. LIMITES

| Limite | Description |
|--------|-------------|
| SHAP lent sur grands datasets | TreeExplainer est rapide, KernelExplainer est très lent |
| Corrélations entre variables | SHAP peut distribuer l'importance entre variables corrélées |
| PDP suppose l'indépendance | L'effet marginal peut être trompeur si les variables sont liées |
| Explications locales instables | Deux observations très proches peuvent avoir des explications très différentes |
| Compréhension des utilisateurs | Les graphiques SHAP ne sont pas toujours intuitifs pour les non-techniciens |

---

## 14. AMÉLIORATIONS

- LIME (Local Interpretable Model-agnostic Explanations) — alternative à SHAP pour les non-arbres
- Rapport HTML automatique avec Evidently AI
- Monitoring du drift des explications dans le temps
- Interface Streamlit pour que les techniciens consultent les explications
- Fiches explicatives automatiques en PDF par équipement

> **LIME :** méthode qui explique une prédiction individuelle en créant un modèle simple (régression linéaire) localement autour de l'observation à expliquer.

---

## 15. ARCHITECTURE GITHUB

```
machine-learning-interpretability/
├── README.md
├── requirements.txt
├── data_sample/
│   ├── equipements_capteurs.csv
│   └── generate_data.py
├── notebooks/
│   ├── 01_modele_baseline.ipynb
│   ├── 02_feature_importance.ipynb
│   ├── 03_shap_global.ipynb
│   ├── 04_shap_local.ipynb
│   └── 05_pdp_ice_erreurs.ipynb
├── src/
│   ├── model_trainer.py
│   ├── shap_explainer.py
│   └── report_generator.py
├── reports/
│   └── fiches_explication/
├── figures/
│   ├── feature_importance.png
│   ├── shap_summary.png
│   ├── shap_waterfall_equip_42.png
│   └── pdp_ice.png
└── docs/
    └── guide_lecture_shap.md
```

---

## 16. README GITHUB

```markdown
# Machine Learning Interpretability
## Rendre les prédictions ML compréhensibles pour les métiers

> **Auteur :** Emmanuel TSAGUE | **Données :** simulées

## Objectif
Démontrer les méthodes d'interprétabilité ML (Feature Importance, SHAP, PDP/ICE)
sur un cas de détection de risque d'équipement industriel.

## Méthodes démontrées
Feature Importance · Permutation Importance · SHAP global/local · PDP · ICE · Analyse erreurs

## Résultats (simulés)
ROC-AUC = 0,87 · Top variable : vibration_rms · Explications individuelles par équipement

## Avertissement
Données entièrement simulées — aucune donnée réelle.
```

---

## 17. VERSION CV

> Interprétabilité d'un modèle Random Forest de détection de risque industriel : Feature Importance, Permutation Importance, SHAP (global et local), PDP/ICE, analyse des faux négatifs, génération automatique de fiches d'explication métier — Python, scikit-learn, shap, matplotlib.

---

## 18. VERSION ENTRETIEN

"J'ai travaillé sur l'interprétabilité d'un modèle de détection de risque d'équipement. Le problème : un Random Forest performant (ROC-AUC = 0,87) était refusé par les techniciens qui ne comprenaient pas ses alertes. J'ai mis en place trois niveaux d'explication : d'abord, l'importance globale des variables pour montrer quels capteurs influencent le plus le modèle — la vibration et l'âge ressortent en premier ; ensuite, SHAP pour expliquer chaque prédiction individuelle : pour cet équipement précis, pourquoi le modèle alerte, et quels facteurs poussent vers le risque ou le protègent ; enfin, les PDP pour montrer comment la probabilité de panne évolue avec la vibration. La difficulté n'était pas technique — c'était pédagogique : traduire les graphiques SHAP en langage compréhensible pour un technicien de maintenance."

---

## 19. VERSION PORTFOLIO

Ce projet démontre une compétence différenciante pour un Data Scientist : ne pas seulement construire un modèle performant, mais le rendre acceptable par ses utilisateurs. L'interprétabilité est la clé du passage de la preuve de concept au déploiement en production. Les méthodes présentées (SHAP, PDP, analyse des erreurs) sont universelles et s'appliquent à tout modèle de classification ou régression.

---

## 20. POST LINKEDIN

**Un modèle performant que personne n'utilise, ça vaut zéro.**

Dans beaucoup d'organisations, les projets ML s'arrêtent à la proof of concept. Le modèle tourne en local, produit de belles métriques, puis disparaît dans un tiroir.

La raison la plus fréquente : les utilisateurs ne comprennent pas ses décisions.

C'est exactement le problème que j'ai traité dans ce cas d'usage sur l'interprétabilité ML :

Un Random Forest prédit le risque de panne d'équipements industriels avec un ROC-AUC de 0,87 (simulé). Mais les techniciens refusent de l'utiliser.

La solution : SHAP.

Pour chaque équipement alerté, le modèle explique maintenant : "Cet équipement est à risque principalement parce que sa vibration est à 8,4 mm/s (normale < 5), et qu'il a 12 ans. Son faible taux de charge le protège partiellement."

Ce n'est plus une boîte noire. C'est un outil de décision.

`#MachineLearning` `#XAI` `#SHAP` `#Interprétabilité` `#DataScience` `#Maintenance`

---

## 21. QUESTIONS D'ENTRETIEN

**Q : Quelle différence entre Feature Importance et SHAP ?**
> Feature Importance est une mesure globale fournie par le modèle : elle dit quelle variable est la plus utilisée en moyenne dans tous les arbres. SHAP est une mesure locale ET globale : elle dit combien chaque variable contribue à UNE prédiction spécifique, et on peut agréger ces contributions individuelles pour avoir une vue globale plus fiable. SHAP est plus précis mais plus lent.

**Q : Qu'est-ce qu'un Waterfall SHAP ?**
> Un graphique waterfall SHAP montre, pour une observation individuelle, comment chaque variable fait monter ou descendre la probabilité à partir de la valeur de base (la prédiction moyenne). On part de la gauche (valeur de base) et on additionne les contributions de chaque variable pour arriver à la prédiction finale.

**Q : Pourquoi utiliser Permutation Importance plutôt que Feature Importance ?**
> La Feature Importance intrinsèque d'un Random Forest favorise les variables à haute cardinalité (beaucoup de valeurs distinctes). La Permutation Importance est model-agnostic et mesure l'impact réel sur la performance : si mélanger une variable ne dégrade pas le score, elle n'est pas vraiment importante, quelle que soit sa position dans les arbres.

**Q : Comment expliquer SHAP à un non-technicien ?**
> "Imaginez un groupe de 10 joueurs qui marquent ensemble 100 points. SHAP calcule quelle part de ces 100 points chaque joueur a vraiment contribué, en considérant toutes les combinaisons d'équipes possibles. Pour votre équipement, la vibration a contribué à 31 points de risque, l'âge à 18 points. Sans eux, la probabilité de panne aurait été beaucoup plus faible."

---

## 22-23. COMPÉTENCES DÉMONTRÉES

| Compétence | Preuve | Valeur | Phrase CV |
|-----------|--------|--------|-----------|
| SHAP | Global + local + waterfall | Décisions justifiables | "Explicabilité ML avec SHAP : global, local, waterfall" |
| Random Forest | Entraînement, évaluation, tuning | Modèle performant | "Modélisation RF pour classification industrielle" |
| PDP / ICE | Effets marginaux des variables | Compréhension comportement | "PDP/ICE pour analyse d'effets marginaux" |
| Analyse erreurs | Profil des FN/FP | Amélioration modèle | "Analyse des erreurs de classification ML" |
| Communication | Fiches explicatives métier | Adoption | "Traduction des explications ML en langage métier" |

---

*Fin du document — Emmanuel TSAGUE — CAS 6 — Interprétabilité ML*
