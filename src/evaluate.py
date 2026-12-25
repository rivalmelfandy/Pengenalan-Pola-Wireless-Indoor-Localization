"""Nested CV, evaluasi out-of-fold, trade-off, dan pembuatan artefak (bagian Rifan).

Prinsip anti-leakage:
- Semua transformasi (P1, StandardScaler, PCA) berada di dalam ``Pipeline``.
- Tuning (``GridSearchCV``, inner CV) hanya melihat data latih fold luar.
- Skor generalisasi yang dilaporkan berasal dari fold luar / prediksi out-of-fold.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from threadpoolctl import threadpool_limits

from .data import FEATURES, load_config, load_data, resolve  # noqa: F401  (re-export untuk notebook)
from .models import build, grid
from . import plots

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
}


def outer_cv(cfg: dict[str, Any]) -> StratifiedKFold:
    return StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])


def make_search(name: str, scale: bool, use_pca: bool, cfg: dict[str, Any], p1: bool = False) -> GridSearchCV:
    """Estimator yang menjalankan tuning inner CV di dalam ``fit``."""
    inner = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    return GridSearchCV(
        estimator=build(name, scale=scale, pca=use_pca, seed=cfg["seed"], p1=p1),
        param_grid=grid(name, use_pca, cfg),
        scoring="f1_macro",
        cv=inner,
        refit=True,
        n_jobs=cfg["n_jobs"],
        error_score="raise",
    )


def configurations(p1: bool = False) -> list[dict[str, Any]]:
    """13 konfigurasi dasar (Dummy + 3 algoritma x scale x PCA). Varian P1 tanpa Dummy (12)."""
    prefix = "p1__" if p1 else ""
    configs = [] if p1 else [{"model_id": "dummy__no-scale__no-pca", "algorithm": "dummy", "scale": False, "pca": False}]
    for algo in ("knn", "gnb", "lda"):
        for scale in (False, True):
            for use_pca in (False, True):
                configs.append({
                    "model_id": f"{prefix}{algo}__{'scale' if scale else 'no-scale'}__{'pca' if use_pca else 'no-pca'}",
                    "algorithm": algo, "scale": scale, "pca": use_pca,
                })
    for c in configs:
        c["p1"] = p1
    return configs


def inference_ms_per_sample(estimator: Any, X_test: pd.DataFrame, repeats: int) -> tuple[float, float]:
    """Rata-rata dan std waktu prediksi (ms/sampel) dari ``repeats`` pengulangan ``perf_counter``."""
    estimator.predict(X_test)  # warm-up
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        estimator.predict(X_test)
        elapsed.append((time.perf_counter() - start) / len(X_test) * 1000.0)
    return float(np.mean(elapsed)), float(np.std(elapsed, ddof=1))


def run_nested_cv(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any], p1: bool = False,
                  verbose: bool = True) -> pd.DataFrame:
    """Jalankan nested CV untuk semua konfigurasi; satu baris per konfigurasi per fold luar."""
    outer = outer_cv(cfg)
    splits = list(outer.split(X, y))
    rows: list[dict[str, Any]] = []
    specs = configurations(p1)
    with threadpool_limits(limits=1):
        for number, spec in enumerate(specs, start=1):
            if verbose:
                print(f"[{number}/{len(specs)}] {spec['model_id']}", flush=True)
            search = make_search(spec["algorithm"], spec["scale"], spec["pca"], cfg, p1=p1)
            cv = cross_validate(search, X, y, cv=outer, scoring=SCORING, return_train_score=True,
                                return_estimator=True, n_jobs=1, error_score="raise")
            for i, estimator in enumerate(cv["estimator"]):
                _, test_idx = splits[i]
                inf_mean, inf_std = inference_ms_per_sample(estimator, X.iloc[test_idx], cfg["inference_repeats"])
                best_params = estimator.best_params_
                n_in = len(FEATURES) + (3 if p1 else 0)
                row = {**spec, "fold": i + 1}
                for m in SCORING:
                    row[f"{m}_test"] = cv[f"test_{m}"][i]
                for m in SCORING:
                    row[f"{m}_train"] = cv[f"train_{m}"][i]
                row.update({
                    "fit_time_s": cv["fit_time"][i],
                    "score_time_s": cv["score_time"][i],
                    "inference_ms_per_sample": inf_mean,
                    "inference_ms_per_sample_std_repeats": inf_std,
                    "n_features_model": best_params.get("pca__n_components", n_in),
                    "best_inner_f1_macro": estimator.best_score_,
                    "best_params": json.dumps(best_params, sort_keys=True),
                })
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["model_id", "algorithm", "scale", "pca", "p1"]
    agg: dict[str, tuple[str, str]] = {}
    for name in ["accuracy_test", "precision_macro_test", "recall_macro_test", "f1_macro_test",
                 "accuracy_train", "precision_macro_train", "recall_macro_train", "f1_macro_train",
                 "fit_time_s", "inference_ms_per_sample", "n_features_model"]:
        agg[f"{name}_mean"] = (name, "mean")
        agg[f"{name}_std"] = (name, "std")
    summary = metrics.groupby(group_cols, as_index=False).agg(**agg)
    summary["f1_train_test_gap"] = summary["f1_macro_train_mean"] - summary["f1_macro_test_mean"]
    params = metrics.groupby("model_id")["best_params"].apply(lambda s: " | ".join(s))
    summary["best_params_per_fold"] = summary["model_id"].map(params)
    summary = summary.sort_values(["f1_macro_test_mean", "inference_ms_per_sample_mean"], ascending=[False, True])
    summary.insert(0, "rank_macro_f1", range(1, len(summary) + 1))
    return summary.reset_index(drop=True)


def select_best_model(summary: pd.DataFrame) -> dict[str, Any]:
    """Pilih berdasarkan macro-F1 rata-rata outer CV.

    Jika selisih terhadap model teratas tidak melebihi std terbesar dari pasangan, keunggulan
    dianggap tidak didukung data; dipilih konfigurasi lebih sederhana (tanpa PCA, tanpa scaler,
    fitur lebih sedikit, inferensi lebih cepat).
    """
    ranked = summary.sort_values("f1_macro_test_mean", ascending=False).reset_index(drop=True)
    top = ranked.iloc[0]
    eligible = [r for _, r in ranked.iterrows()
                if float(top["f1_macro_test_mean"]) - float(r["f1_macro_test_mean"])
                <= max(float(top["f1_macro_test_std"]), float(r["f1_macro_test_std"]))]
    chosen = sorted(eligible, key=lambda r: (bool(r["pca"]), bool(r["scale"]), float(r["n_features_model_mean"]),
                                             float(r["inference_ms_per_sample_mean"])))[0]
    return {
        "selected_model_id": str(chosen["model_id"]),
        "algorithm": str(chosen["algorithm"]),
        "scale": bool(chosen["scale"]),
        "pca": bool(chosen["pca"]),
        "p1": bool(chosen.get("p1", False)),
        "selected_macro_f1_mean": float(chosen["f1_macro_test_mean"]),
        "selected_macro_f1_std": float(chosen["f1_macro_test_std"]),
        "highest_macro_f1_mean_model": str(top["model_id"]),
        "highest_macro_f1_mean": float(top["f1_macro_test_mean"]),
        "highest_macro_f1_std": float(top["f1_macro_test_std"]),
        "near_tied_models_within_one_max_std": [str(r["model_id"]) for r in eligible],
        "selection_rule": ("Macro-F1 rata-rata outer CV tertinggi; bila selisih terhadap model teratas tidak melebihi "
                           "std terbesar dari pasangan, pilih konfigurasi lebih sederhana/cepat "
                           "(tanpa PCA, tanpa scaler, fitur lebih sedikit, inferensi lebih cepat)."),
    }


def save_main_results(metrics: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = resolve(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics_cv.csv", index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(out / "summary.csv", index=False)
    selection = select_best_model(summary)
    with open(out / "best_model_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False)
    plots.plot_cv_summary(summary, resolve(cfg["figures_dir"]), selection["selected_model_id"])
    return summary


def tradeoff_table(summary: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "model_id": "Konfigurasi",
        "f1_macro_test_mean": "Macro-F1 uji (mean)", "f1_macro_test_std": "Macro-F1 uji (std)",
        "accuracy_test_mean": "Akurasi uji (mean)",
        "f1_macro_train_mean": "Macro-F1 latih (mean)", "f1_train_test_gap": "Gap latih-uji",
        "n_features_model_mean": "Jumlah fitur ke model (mean)",
        "fit_time_s_mean": "Waktu fit+tuning (s/fold)",
        "inference_ms_per_sample_mean": "Inferensi (ms/sampel, mean)",
        "inference_ms_per_sample_std": "Inferensi (ms/sampel, std antar-fold)",
    }
    return summary[list(cols)].rename(columns=cols)


def compare_p1(base_summary: pd.DataFrame, p1_summary: pd.DataFrame) -> pd.DataFrame:
    b = base_summary[base_summary["algorithm"] != "dummy"].copy()
    p = p1_summary.copy()
    b["key"] = b["model_id"]
    p["key"] = p["model_id"].str.replace("p1__", "", regex=False)
    m = b.merge(p, on="key", suffixes=("_dasar", "_p1"))
    out = pd.DataFrame({
        "konfigurasi": m["key"],
        "f1_dasar_mean": m["f1_macro_test_mean_dasar"], "f1_dasar_std": m["f1_macro_test_std_dasar"],
        "f1_p1_mean": m["f1_macro_test_mean_p1"], "f1_p1_std": m["f1_macro_test_std_p1"],
    })
    out["delta_p1_minus_dasar"] = out["f1_p1_mean"] - out["f1_dasar_mean"]
    out["melebihi_std_maks"] = out["delta_p1_minus_dasar"].abs() > out[["f1_dasar_std", "f1_p1_std"]].max(axis=1)
    return out


def knn_k1_diagnostic(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    """Diagnostik overfitting k=1 (tanpa tuning; bukan konfigurasi ke-14)."""
    rows = []
    for metric in cfg["metric"]:
        for scale in (False, True):
            pipe = build("knn", scale=scale)
            pipe.set_params(clf__n_neighbors=1, clf__metric=metric)
            cv = cross_validate(pipe, X, y, cv=outer_cv(cfg), scoring=SCORING, return_train_score=True, n_jobs=1)
            for i in range(cfg["n_folds"]):
                rows.append({"metric": metric, "scale": scale, "fold": i + 1,
                             "accuracy_train": cv["train_accuracy"][i], "accuracy_test": cv["test_accuracy"][i],
                             "f1_macro_train": cv["train_f1_macro"][i], "f1_macro_test": cv["test_f1_macro"][i]})
    return pd.DataFrame(rows)


def run_best_evaluation(X: pd.DataFrame, y: pd.Series, cfg: dict[str, Any],
                        selection: dict[str, Any] | None = None) -> dict[str, Any]:
    """OOF predict/predict_proba via cross_val_predict(GridSearchCV), CM, ROC/PR, error, refit final."""
    out = resolve(cfg["results_dir"])
    fig_dir = resolve(cfg["figures_dir"])
    if selection is None:
        selection = select_best_model(pd.read_csv(out / "summary.csv"))
    algo, scale, use_pca, p1 = selection["algorithm"], selection["scale"], selection["pca"], selection.get("p1", False)
    outer = outer_cv(cfg)
    with threadpool_limits(limits=1):
        oof_pred = cross_val_predict(make_search(algo, scale, use_pca, cfg, p1), X, y, cv=outer, method="predict")
        oof_proba = cross_val_predict(make_search(algo, scale, use_pca, cfg, p1), X, y, cv=outer,
                                      method="predict_proba")
    classes = np.sort(y.unique())
    oof = X.copy()
    oof.insert(0, "indeks_baris", np.arange(len(X)))
    oof["label_benar"] = y.to_numpy()
    oof["label_prediksi"] = oof_pred
    for j, cls in enumerate(classes):
        oof[f"prob_ruangan_{cls}"] = oof_proba[:, j]
    oof.to_csv(out / "oof_predictions.csv", index=False)

    report = pd.DataFrame(classification_report(y, oof_pred, labels=classes, output_dict=True, zero_division=0)).T
    report.to_csv(out / "classification_report.csv")
    cm = confusion_matrix(y, oof_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"aktual_{c}" for c in classes], columns=[f"prediksi_{c}" for c in classes])
    cm_df.to_csv(out / "confusion_matrix.csv")

    y_bin = label_binarize(y, classes=classes)
    oof_metrics = {
        "model_id": selection["selected_model_id"],
        "accuracy_oof": float(accuracy_score(y, oof_pred)),
        "precision_macro_oof": float(precision_score(y, oof_pred, average="macro", zero_division=0)),
        "recall_macro_oof": float(recall_score(y, oof_pred, average="macro", zero_division=0)),
        "f1_macro_oof": float(f1_score(y, oof_pred, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": float(roc_auc_score(y, oof_proba, multi_class="ovr", average="macro")),
        "macro_average_precision": float(average_precision_score(y_bin, oof_proba, average="macro")),
        "n_errors": int((oof_pred != y.to_numpy()).sum()),
    }
    pd.DataFrame([oof_metrics]).to_csv(out / "oof_summary.csv", index=False)
    plots.plot_confusion_matrix(cm, classes, fig_dir / "confusion_matrix_best.png")
    plots.plot_roc_pr(y_bin, oof_proba, classes, oof_metrics["macro_roc_auc_ovr"],
                      oof_metrics["macro_average_precision"], fig_dir)
    errors = error_analysis(X, y, oof_pred, oof_proba, outer)
    errors.to_csv(out / "error_analysis.csv", index=False)
    k1 = knn_k1_diagnostic(X, y, cfg)
    k1.to_csv(out / "knn_k1_diagnostic.csv", index=False)

    final = make_search(algo, scale, use_pca, cfg, p1)
    with threadpool_limits(limits=1):
        final.fit(X, y)
    joblib.dump(final.best_estimator_, out / "best_model.joblib")
    metadata = {**selection, "final_best_params_full_data": final.best_params_,
                "final_inner_best_f1_macro": float(final.best_score_), "feature_names": FEATURES,
                "classes": [int(c) for c in classes], "seed": int(cfg["seed"]), "n_folds": int(cfg["n_folds"]),
                "catatan": "Performa generalisasi berasal dari nested CV/OOF, bukan dari model fit ulang seluruh data."}
    with open(out / "best_model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return {"selection": selection, "oof_metrics": oof_metrics, "confusion_matrix": cm_df,
            "classification_report": report, "errors": errors, "k1": k1, "final_params": final.best_params_}


def error_analysis(X: pd.DataFrame, y: pd.Series, pred: np.ndarray, proba: np.ndarray,
                   outer: StratifiedKFold, n: int = 8) -> pd.DataFrame:
    """Ambil ``n`` kesalahan OOF paling yakin; hipotesis berbasis jarak centroid fold latih."""
    wrong = np.flatnonzero(y.to_numpy() != pred)
    confidence = proba.max(axis=1)
    chosen = sorted(wrong, key=lambda i: confidence[i], reverse=True)[:n]
    splits = list(outer.split(X, y))
    fold_of = {int(i): f for f, (_, te) in enumerate(splits, start=1) for i in te}
    rows = []
    for idx in chosen:
        f = fold_of[int(idx)]
        tr = splits[f - 1][0]
        Xtr, ytr = X.iloc[tr], y.iloc[tr].to_numpy()
        x = X.iloc[idx].to_numpy(float)
        yt, yp = int(y.iloc[idx]), int(pred[idx])
        d_true = float(np.linalg.norm(x - Xtr[ytr == yt].mean().to_numpy()))
        d_pred = float(np.linalg.norm(x - Xtr[ytr == yp].mean().to_numpy()))
        if d_pred < d_true:
            hyp = (f"Hipotesis: vektor RSSI lebih dekat ke centroid Ruangan {yp} daripada Ruangan {yt} pada data "
                   f"latih fold {f} (tumpang tindih pola antar-ruangan, mis. lokasi dekat batas ruangan).")
        else:
            hyp = (f"Hipotesis: lebih dekat ke centroid kelas benar, tetapi distribusi per-fitur (asumsi model) "
                   f"menempatkannya di wilayah Ruangan {yp}; kemungkinan noise/fluktuasi RSSI pada sebagian router.")
        rows.append({"indeks_baris": int(idx), **{c: float(X.iloc[idx][c]) for c in FEATURES},
                     "label_benar": yt, "label_prediksi": yp, "probabilitas_prediksi": float(confidence[idx]),
                     "fold_uji": f, "jarak_centroid_label_benar": d_true, "jarak_centroid_label_prediksi": d_pred,
                     "hipotesis_penyebab": hyp})
    return pd.DataFrame(rows)
