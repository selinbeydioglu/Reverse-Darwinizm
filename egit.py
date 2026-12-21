"""Poz sınıflandırıcılarını eğitim verisinde karşılaştırır, seçilen modeli test eder."""
import argparse
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay, make_scorer)
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ozellikler import FEATURES, LABELS

ROOT = Path(__file__).resolve().parent


def prediction_ms(model, sample):
    # Tek örneklik tahmin süresi. MediaPipe süresi dahil değildir.
    model.predict(sample)
    start = time.perf_counter()
    for _ in range(100):
        model.predict(sample)
    return (time.perf_counter() - start) * 10


def save_learning_curve(model, x, y, folds, out):
    sizes, train_scores, val_scores = learning_curve(
        clone(model), x, y, cv=folds, scoring="f1_macro",
        train_sizes=[0.25, 0.5, 0.75, 1.0], shuffle=True, random_state=42,
        error_score="raise")
    train_mean, val_mean = train_scores.mean(axis=1), val_scores.mean(axis=1)
    pd.DataFrame({"egitim_ornek_sayisi": sizes, "egitim_f1": train_mean,
                  "dogrulama_f1": val_mean,
                  "egitim_std": train_scores.std(axis=1),
                  "dogrulama_std": val_scores.std(axis=1)}).to_csv(
                      out / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for scores, label in [(train_scores, "Eğitim"), (val_scores, "Doğrulama")]:
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, "o-", label=label)
        ax.fill_between(sizes, mean - std, mean + std, alpha=0.15)
    ax.set(xlabel="Eğitim örneği sayısı", ylabel="Macro F1",
           title="Öğrenme eğrisi (5 katlı doğrulama)", ylim=(0, 1.02))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "veri.csv")
    parser.add_argument("--test-session", required=True, help="Yalnızca son değerlendirme için ayrılan oturum")
    parser.add_argument("--max-ms", type=float, default=50, help="Tek tahmin için hedef süre (ms)")
    args = parser.parse_args()
    df = pd.read_csv(args.data, dtype={"session": str})
    required = FEATURES + ["label", "session"]
    if not set(required).issubset(df.columns):
        raise SystemExit("CSV sütunları eksik.")
    if df[required].isna().any().any() or not set(df.label).issubset(LABELS):
        raise SystemExit("Eksik değer veya geçersiz etiket var.")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise SystemExit("Özelliklerde sonlu olmayan değer var.")
    train = df[df.session != args.test_session]
    test = df[df.session == args.test_session]
    if set(train.label) != set(LABELS) or set(test.label) != set(LABELS):
        raise SystemExit("Eğitim ve ayrı test oturumunda dört sınıf da bulunmalı.")
    if train.label.value_counts().min() < 5:
        raise SystemExit("Her eğitim sınıfında en az 5 örnek gerekli.")
    x, y = train[FEATURES], train.label
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Her model aynı katlar üzerinde değerlendirilir.
    splits = list(folds.split(x, y))
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
    }
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, average="macro", zero_division=0),
        "recall": make_scorer(recall_score, average="macro", zero_division=0),
        "f1": make_scorer(f1_score, average="macro", zero_division=0),
    }
    out = ROOT / "sonuclar"
    out.mkdir(exist_ok=True)
    rows, fold_rows, fitted = [], [], {}
    for name, model in models.items():
        print("Doğrulanıyor:", name, flush=True)
        scores = cross_validate(model, x, y, cv=splits, scoring=scoring,
                                return_train_score=True, error_score="raise")
        fitted[name] = clone(model).fit(x, y)
        ms = prediction_ms(fitted[name], x.iloc[:1])
        row = {"model": name, "prediction_ms": ms}
        for metric in scoring:
            row[metric] = scores["test_" + metric].mean()
        row["f1_std"] = scores["test_f1"].std()
        row["train_f1"] = scores["train_f1"].mean()
        rows.append(row)
        for i in range(5):
            fold_rows.append({"model": name, "fold": i + 1,
                              **{m: scores["test_" + m][i] for m in scoring},
                              "train_f1": scores["train_f1"][i]})
    results = pd.DataFrame(rows).sort_values(["f1", "prediction_ms"], ascending=[False, True])
    results.to_csv(out / "karsilastirma.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "fold_sonuclari.csv", index=False)
    eligible = results[results.prediction_ms <= args.max_ms]
    if eligible.empty:
        print("Hiçbir model süre hedefini karşılamadı. En hızlı model seçiliyor.")
        best = results.sort_values("prediction_ms").iloc[0]["model"]
    else:
        best = eligible.iloc[0]["model"]
    model = fitted[best]
    print("Seçilen model:", best, flush=True)
    save_learning_curve(model, x, y, splits, out)
    # Ayrı test verisine ilk ve tek nihai değerlendirme.
    xt, yt = test[FEATURES], test.label
    pred = model.predict(xt)
    metrics = {
        "model": best, "test_count": len(test),
        "accuracy": accuracy_score(yt, pred),
        "precision_macro": precision_score(yt, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(yt, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(yt, pred, average="macro", zero_division=0),
    }
    pd.DataFrame([metrics]).to_csv(out / "test_ozet.csv", index=False)
    pd.DataFrame(classification_report(yt, pred, labels=LABELS, output_dict=True,
                                       zero_division=0)).T.to_csv(out / "sinif_raporu.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(yt, pred, labels=LABELS, cmap="Blues", ax=ax)
    ax.set_title("Ayrı test oturumu")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    joblib.dump({"model": model, "features": FEATURES, "name": best}, ROOT / "model.joblib")
    print("\n5-Fold ortalamaları")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nNihai test", metrics)
    print("Sonuçlar:", out)


if __name__ == "__main__":
    main()
