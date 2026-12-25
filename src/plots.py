"""Fungsi visualisasi bersama (kerangka bagian Rival; fungsi evaluasi Rifan ditempatkan di sini)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cv_summary(summary: pd.DataFrame, figures_dir: str | Path, selected_id: str | None = None) -> None:
    figures_dir = Path(figures_dir)
    plot = summary.sort_values("f1_macro_test_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(plot["model_id"], plot["f1_macro_test_mean"], xerr=plot["f1_macro_test_std"], capsize=3)
    ax.set_xlabel("Macro-F1 uji outer CV (rata-rata ± standar deviasi)")
    ax.set_title("Perbandingan 13 konfigurasi dengan nested 5-fold CV")
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", alpha=0.25)
    _save(fig, figures_dir / "perbandingan_macro_f1.png")

    top_id = summary.sort_values("f1_macro_test_mean", ascending=False).iloc[0]["model_id"]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(summary["inference_ms_per_sample_mean"], summary["f1_macro_test_mean"])
    for _, r in summary.iterrows():
        tags = []
        if r["model_id"] == top_id:
            tags.append("F1 tertinggi")
        if r["model_id"] == selected_id:
            tags.append("terpilih")
        if r["algorithm"] == "dummy":
            tags.append("baseline")
        if tags:
            ax.annotate(f"{r['model_id']} ({', '.join(tags)})",
                        (r["inference_ms_per_sample_mean"], r["f1_macro_test_mean"]),
                        fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Waktu inferensi (ms/sampel, skala log)")
    ax.set_ylabel("Macro-F1 uji")
    ax.set_title("Trade-off performa dan waktu inferensi")
    ax.grid(alpha=0.25)
    _save(fig, figures_dir / "tradeoff_f1_inferensi.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(summary["model_id"], summary["f1_train_test_gap"])
    ax.set_xlabel("Selisih macro-F1 latih − uji")
    ax.set_title("Indikasi overfitting berdasarkan skor latih dan uji")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, figures_dir / "gap_train_test.png")


def plot_confusion_matrix(cm: np.ndarray, classes, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    labels = [f"Ruangan {c}" for c in classes]
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)), xticklabels=labels, yticklabels=labels,
           xlabel="Label prediksi", ylabel="Label aktual", title="Confusion matrix prediksi out-of-fold")
    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > threshold else "black")
    _save(fig, Path(path))


def plot_roc_pr(y_bin: np.ndarray, proba: np.ndarray, classes, macro_auc: float, macro_ap: float,
                figures_dir: str | Path) -> None:
    figures_dir = Path(figures_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        ax.plot(fpr, tpr, label=f"Ruangan {cls} (AUC={roc_auc_score(y_bin[:, i], proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Acak")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"ROC one-vs-rest (macro AUC={macro_auc:.3f})")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, figures_dir / "roc_ovr_best.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cls in enumerate(classes):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
        ax.plot(recall, precision, label=f"Ruangan {cls} (AP={average_precision_score(y_bin[:, i], proba[:, i]):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall one-vs-rest (macro AP={macro_ap:.3f})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    _save(fig, figures_dir / "precision_recall_ovr_best.png")
