# -*- coding: utf-8 -*-
"""Génération de données simulées — équipements industriels (anomalie/maintenance)."""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_equipment_data(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """Génère un dataset simulé de mesures d'équipements industriels."""
    np.random.seed(seed)
    df = pd.DataFrame({
        "temperature_c":    np.random.normal(75, 15, n),
        "vibration_mm_s":   np.abs(np.random.lognormal(1.2, 0.8, n)),
        "pression_bar":     np.random.normal(12, 3, n),
        "courant_a":        np.abs(np.random.normal(45, 10, n)),
        "age_equipement":   np.random.randint(0, 20, n),
        "nb_arrets_6m":     np.random.poisson(1.5, n),
        "type_equipement":  np.random.choice(["pompe", "moteur", "compresseur"], n,
                                              p=[0.40, 0.35, 0.25]),
        "site":             np.random.choice(["A", "B", "C"], n),
        "maintenance_km":   np.random.randint(0, 50_000, n),
    })
    # Anomalie simulée avec logique physique
    risk = (
        (df["temperature_c"] > 95).astype(float) * 0.35
        + (df["vibration_mm_s"] > 8).astype(float) * 0.30
        + (df["age_equipement"] > 15).astype(float) * 0.20
        + (df["nb_arrets_6m"] >= 3).astype(float) * 0.25
        + (df["courant_a"] > 60).astype(float) * 0.15
        + np.random.uniform(-0.05, 0.05, n)
    )
    df["anomalie"] = (risk > 0.40).astype(int)
    return df


def load_or_generate(csv_path=None, **kwargs) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        return pd.read_csv(csv_path)
    return generate_equipment_data(**kwargs)


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data_sample" / "equipment_anomaly_simulated.csv"
    df = generate_equipment_data()
    df.to_csv(out, index=False)
    print(f"Créé : {out} | {len(df):,} lignes | anomalie : {df.anomalie.mean():.1%}")
