# -*- coding: utf-8 -*-
"""SHAP, Feature Importance, PDP/ICE — explicabilité d'un modèle XGBoost/RandomForest."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode les colonnes catégorielles en entiers pour les modèles arbre."""
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df


def build_rf_model(X_train, y_train) -> RandomForestClassifier:
    """Entraîne un RandomForestClassifier standard."""
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    print(f"RF entraîné — AUC : {roc_auc_score(y_train, model.predict_proba(X_train)[:,1]):.4f} (train)")
    return model


def plot_feature_importance(model, feature_names: list, top_n: int = 10,
                             title: str = "Importance des variables") -> None:
    """Graphique importance sklearn (MDI — Mean Decrease Impurity)."""
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.4)))
    imp.tail(top_n).plot.barh(ax=ax, color="#2196F3")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Importance (MDI)")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def plot_shap_summary(model, X_sample: pd.DataFrame, max_display: int = 10) -> None:
    """SHAP beeswarm plot — importance globale + direction de l'effet."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        # Pour RandomForest multiclass, prendre la classe 1 (anomalie)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        shap.summary_plot(sv, X_sample, max_display=max_display, show=True)
    except ImportError:
        print("shap non installé — pip install shap")


def plot_shap_waterfall(model, X_sample: pd.DataFrame, idx: int = 0) -> None:
    """SHAP waterfall pour une prédiction individuelle."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer(X_sample.iloc[[idx]])
        shap.plots.waterfall(sv[0], max_display=10, show=True)
    except ImportError:
        print("shap non installé — pip install shap")


def plot_pdp(model, X: pd.DataFrame, features: list, target: str = "anomalie") -> None:
    """Partial Dependence Plots (effet marginal d'une variable sur la prédiction)."""
    num_features = [f for f in features if pd.api.types.is_numeric_dtype(X[f])][:4]
    if not num_features:
        print("Aucune feature numérique à afficher.")
        return
    fig, axes = plt.subplots(1, len(num_features), figsize=(4 * len(num_features), 4))
    if len(num_features) == 1:
        axes = [axes]
    PartialDependenceDisplay.from_estimator(
        model, X, num_features,
        kind="average", ax=axes, grid_resolution=50
    )
    plt.suptitle("Partial Dependence Plots — Effet marginal des variables", fontweight="bold")
    plt.tight_layout()
    plt.show()


def evaluate_and_report(model, X_test, y_test) -> dict:
    """Rapport de classification + ROC-AUC."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalie"]))
    return {"roc_auc": auc}
