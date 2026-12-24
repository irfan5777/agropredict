"""Loader model Deep Learning (PyTorch FNN) dan Machine Learning (Random Forest) untuk AgroPredict."""

import os
import json
from typing import Dict, List, Tuple, Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.features import ALL_FEATURE_COLS


class AgroFNN(nn.Module):
    """Feedforward Neural Network (4-layer MLP) dengan BatchNorm dan Dropout untuk klasifikasi tabular."""

    def __init__(self, input_dim: int = 13, num_classes: int = 22):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fallback_train_rf(data_csv: str, class_names: List[str]) -> RandomForestClassifier:
    """Latih ulang cepat Random Forest jika versi scikit-learn di server deployment berbeda."""
    df = pd.read_csv(data_csv)
    X = df[ALL_FEATURE_COLS].values.astype(np.float32)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    y = df["label"].map(class_to_idx).values
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    rf = RandomForestClassifier(
        n_estimators=140, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


def load_all_artifacts(base_dir: str = ".") -> Dict[str, Any]:
    """Memuat seluruh artefak model, parameter scaler JSON, dan metrik evaluasi."""
    models_dir = os.path.join(base_dir, "models")
    data_csv = os.path.join(base_dir, "data", "agropredict_dataset.csv")

    prep = load_json(os.path.join(models_dir, "preprocessing.json"))
    metrics = load_json(os.path.join(models_dir, "metrics.json"))

    # Load PyTorch FNN (aman lintas versi PyTorch 2.x)
    ckpt = torch.load(os.path.join(models_dir, "fnn_model.pt"), map_location="cpu", weights_only=True)
    fnn = AgroFNN(input_dim=ckpt["input_dim"], num_classes=ckpt["num_classes"])
    fnn.load_state_dict(ckpt["state_dict"])
    fnn.eval()

    # Load Random Forest (dengan fallback otomatis lintas versi scikit-learn)
    rf_path = os.path.join(models_dir, "rf_model.joblib")
    try:
        rf = joblib.load(rf_path)
        _ = rf.predict_proba(np.zeros((1, len(prep["feature_cols"])), dtype=np.float32))
    except Exception:
        rf = _fallback_train_rf(data_csv, prep["class_names"])

    return {
        "fnn": fnn,
        "rf": rf,
        "feature_cols": prep["feature_cols"],
        "class_names": prep["class_names"],
        "scaler_mean": np.array(prep["scaler_mean"], dtype=np.float32),
        "scaler_scale": np.array(prep["scaler_scale"], dtype=np.float32),
        "metrics": metrics,
    }


def predict_probabilities(artifacts: Dict[str, Any], features_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Menghasilkan matriks probabilitas prediksi dari FNN dan Random Forest."""
    X_raw = features_df[artifacts["feature_cols"]].values.astype(np.float32)
    X_scaled = (X_raw - artifacts["scaler_mean"]) / artifacts["scaler_scale"]

    with torch.no_grad():
        logits = artifacts["fnn"](torch.tensor(X_scaled, dtype=torch.float32))
        probs_fnn = torch.softmax(logits, dim=1).numpy()

    probs_rf = artifacts["rf"].predict_proba(X_raw)
    return probs_fnn, probs_rf


def extract_top_k(probs_row: np.ndarray, class_names: List[str], k: int = 3) -> List[Tuple[str, float]]:
    """Mengambil top-k rekomendasi tanaman beserta nilai probabilitasnya."""
    top_idx = np.argsort(probs_row)[::-1][:k]
    return [(class_names[i], float(probs_row[i])) for i in top_idx]