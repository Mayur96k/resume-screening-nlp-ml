"""
Train and evaluate the résumé category classifier.

Steps
  1. Load data/UpdatedResumeDataSet.csv (public Kaggle résumé dataset).
  2. Remove duplicate résumés: the raw file holds 962 rows but only 166 unique
     résumés; keeping duplicates leaks test résumés into training and inflates accuracy.
  3. Compare several TF-IDF models with stratified cross-validation.
  4. Fit the best model on all unique résumés and save one pipeline
     (cleaning-ready TF-IDF + classifier + labels) to models/resume_classifier.joblib.
  5. Save metrics and charts to reports/ and docs/images/.

Usage:
    python src/train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate  # noqa: E402
from sklearn.naive_bayes import ComplementNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from preprocessing import clean_resume  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "UpdatedResumeDataSet.csv"
MODEL = ROOT / "models" / "resume_classifier.joblib"
REPORTS = ROOT / "reports"
IMAGES = ROOT / "docs" / "images"
SEED = 42

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1, max_df=0.9)


CANDIDATES = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=1.0, class_weight="balanced"),
    "Complement Naive Bayes": ComplementNB(alpha=0.3),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=3, metric="cosine"),
}


def load() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(DATA)
    unique = raw.drop_duplicates(subset="Resume").reset_index(drop=True)
    unique["clean"] = unique["Resume"].map(clean_resume)
    stats = {"rows_raw": len(raw), "rows_unique": len(unique), "duplicates_removed": len(raw) - len(unique),
             "categories": int(unique["Category"].nunique())}
    return unique, stats


def evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, StratifiedKFold]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)  # smallest class has 3 résumés
    rows = []
    for name, clf in CANDIDATES.items():
        pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
        s = cross_validate(pipe, df["clean"], df["Category"], cv=cv,
                           scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"})
        rows.append({"model": name, "accuracy": s["test_accuracy"].mean(), "accuracy_std": s["test_accuracy"].std(),
                     "f1_macro": s["test_f1_macro"].mean()})
        print(f"  {name:<24} accuracy {rows[-1]['accuracy']:.3f} ± {rows[-1]['accuracy_std']:.3f}  "
              f"macro-F1 {rows[-1]['f1_macro']:.3f}")
    return pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True), cv


def leakage_demo(raw_path: Path) -> float:
    """Accuracy when duplicates are NOT removed (what the original notebook measured)."""
    raw = pd.read_csv(raw_path)
    pipe = Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000, C=10))])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return float(cross_validate(pipe, raw["Resume"].map(clean_resume), raw["Category"], cv=cv)["test_score"].mean())


def chart_categories(df: pd.DataFrame, path: Path) -> None:
    counts = df["Category"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
    ax.barh(counts.index, counts.values, color=PALETTE[0], height=0.65)
    for y, v in enumerate(counts.values):
        ax.text(v + 0.15, y, str(v), va="center", fontsize=8.5)
    ax.set_title("Unique résumés per job category", pad=24)
    ax.text(0, 1.015, f"{len(df)} unique résumés · 25 categories (after removing duplicates)",
            transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_models(results: pd.DataFrame, path: Path) -> None:
    r = results.sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    ax.barh(r["model"], r["f1_macro"], color=PALETTE[0], height=0.55)
    for y, row in enumerate(r.itertuples()):
        ax.text(row.f1_macro + 0.01, y, f"macro-F1 {row.f1_macro:.2f} · accuracy {row.accuracy:.0%}",
                va="center", fontsize=9)
    ax.set_title("Model comparison (3-fold stratified cross-validation)", pad=24)
    ax.text(0, 1.015, "Evaluated on 166 unique résumés · higher is better",
            transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")
    ax.set_xlim(0, 1.35); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def per_class(df: pd.DataFrame, best: str, cv: StratifiedKFold) -> pd.DataFrame:
    pipe = Pipeline([("tfidf", tfidf()), ("clf", CANDIDATES[best])])
    pred = cross_val_predict(pipe, df["clean"], df["Category"], cv=cv)
    out = (pd.DataFrame({"category": df["Category"], "correct": pred == df["Category"]})
           .groupby("category")["correct"].agg(["mean", "count"])
           .rename(columns={"mean": "recall", "count": "resumes"}).sort_values("recall"))
    return out


def main() -> None:
    for p in (MODEL.parent, REPORTS, IMAGES):
        p.mkdir(parents=True, exist_ok=True)

    df, stats = load()
    print(f"Loaded {stats['rows_raw']} rows → {stats['rows_unique']} unique résumés "
          f"({stats['duplicates_removed']} duplicates removed)")

    print("Cross-validating models:")
    results, cv = evaluate(df)
    best = results.iloc[0]["model"]
    leaky = leakage_demo(DATA)
    print(f"Best model: {best}. Accuracy with duplicates kept (leaky): {leaky:.3f}")

    final = Pipeline([("tfidf", tfidf()), ("clf", CANDIDATES[best])]).fit(df["clean"], df["Category"])
    joblib.dump({"pipeline": final, "model_name": best, "sklearn_version": sklearn.__version__}, MODEL, compress=3)

    results.to_csv(REPORTS / "model_comparison.csv", index=False)
    per_class(df, best, cv).to_csv(REPORTS / "per_category_recall.csv")
    metrics = {**stats, "best_model": best,
               "cv_accuracy": round(float(results.iloc[0]["accuracy"]), 4),
               "cv_f1_macro": round(float(results.iloc[0]["f1_macro"]), 4),
               "accuracy_with_duplicates_leaky": round(leaky, 4),
               "cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)"}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    chart_categories(df, IMAGES / "category_distribution.png")
    chart_models(results, IMAGES / "model_comparison.png")
    print(f"Saved model to {MODEL.relative_to(ROOT)} and reports to reports/")


if __name__ == "__main__":
    main()
