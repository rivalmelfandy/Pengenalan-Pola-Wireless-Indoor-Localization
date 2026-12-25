"""Model pipeline dan grid hyperparameter (bagian Rifan)."""
from __future__ import annotations

from typing import Any, Mapping

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VALID_MODELS = {"dummy", "knn", "gnb", "lda"}


def build(name: str, scale: bool = False, pca: bool = False, seed: int = 42, p1: bool = False) -> Pipeline:
    """Bangun Pipeline; P1, scaler, dan PCA selalu di-fit hanya pada fold pelatihan.

    ``p1=True`` (opsional) menambahkan fitur rekayasa P1 milik Radit sebagai langkah pertama.
    """
    if name not in VALID_MODELS:
        raise ValueError(f"Model '{name}' tidak dikenal. Pilih salah satu: {sorted(VALID_MODELS)}")
    steps: list[tuple[str, Any]] = []
    if p1:
        from .features import p1_transformer
        steps.append(("p1", p1_transformer()))
    if scale:
        steps.append(("scaler", StandardScaler()))
    if pca:
        steps.append(("pca", PCA(random_state=seed)))
    classifiers = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "knn": KNeighborsClassifier(weights="uniform"),
        "gnb": GaussianNB(),
        "lda": LinearDiscriminantAnalysis(),
    }
    steps.append(("clf", classifiers[name]))
    return Pipeline(steps)


def grid(name: str, pca: bool, cfg: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Grid pencarian. GNB, LDA, dan Dummy memakai parameter bawaan."""
    if name not in VALID_MODELS:
        raise ValueError(f"Model '{name}' tidak dikenal.")
    params: dict[str, list[Any]] = {}
    if name == "knn":
        params["clf__n_neighbors"] = list(cfg["k"])
        params["clf__metric"] = list(cfg["metric"])
    if pca:
        params["pca__n_components"] = list(cfg["n_components"])
    return params
