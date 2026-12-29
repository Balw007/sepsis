"""Train, choose on validation, report once on test.  Run: python train.py [archive.zip]"""
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sepsis.data import GROUP, TARGET, TrainMedians, build_features, load, split_patients
from sepsis.evaluate import best_f1_threshold, recall_threshold, scores

SEED = 42


def forest(**extra):
    return RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=50,
                                  max_samples=0.3, n_jobs=-1, random_state=SEED, **extra)


def boosting():
    # early_stopping off: its internal split would mix rows of one patient
    return HistGradientBoostingClassifier(learning_rate=0.03, max_iter=300, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)


def main(path="archive.zip"):
    df = load(path)
    X = build_features(df)
    y, ids = df[TARGET].to_numpy(), df[GROUP].to_numpy()
    parts = dict(zip(("train", "val", "test"), split_patients(df, SEED)))
    idx = {k: np.isin(ids, list(v)) for k, v in parts.items()}
    fill = TrainMedians().fit(X[idx["train"]])
    Xs = {k: fill.transform(X[m]) for k, m in idx.items()}
    ys = {k: y[m] for k, m in idx.items()}
    print({k: (len(parts[k]), len(ys[k]), int(ys[k].sum())) for k in idx}, flush=True)

    candidates = {
        "logistic_regression": lambda: (make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=500, class_weight="balanced")), Xs["train"], ys["train"]),
        "random_forest_weighted": lambda: (forest(class_weight="balanced_subsample"),
                                           Xs["train"], ys["train"]),
        "random_forest_smote": lambda: (forest(), *SMOTE(
            sampling_strategy=0.2, random_state=SEED).fit_resample(Xs["train"], ys["train"])),
        "gradient_boosting": lambda: (boosting(), Xs["train"], ys["train"]),
    }
    models, val_pr = {}, {}
    for name, make in candidates.items():
        t = time.time()
        model, Xt, yt = make()
        models[name] = model.fit(Xt, yt)
        val_pr[name] = float(average_precision_score(ys["val"], model.predict_proba(Xs["val"])[:, 1]))
        print(f"{name}: validation PR-AUC {val_pr[name]:.4f} ({time.time() - t:.0f}s)", flush=True)

    best = max(val_pr, key=val_pr.get)
    out = {"chosen": best, "validation_pr_auc": val_pr, "test": {}}
    for name, model in models.items():
        pv = model.predict_proba(Xs["val"])[:, 1]
        pt = model.predict_proba(Xs["test"])[:, 1]
        out["test"][name] = scores(ys["test"], pt, ids[idx["test"]], best_f1_threshold(ys["val"], pv))
        if name == best:
            high = best_f1_threshold(ys["val"], pv)
            medium = recall_threshold(ys["val"], pv, 0.70)
            medium = min(medium, high)
            out["thresholds"] = {"medium": medium, "high": high}
            out["test_at_medium"] = scores(ys["test"], pt, ids[idx["test"]], medium)
            out["risk_bands"] = {
                label: {"rows": int(m.sum()), "sepsis_rate": float(ys["test"][m].mean())}
                for label, m in (("low", pt < medium), ("medium", (pt >= medium) & (pt < high)),
                                 ("high", pt >= high))}
            p, r, _ = precision_recall_curve(ys["test"], pt)
            plt.figure(figsize=(6, 4))
            plt.plot(r, p)
            plt.axhline(ys["test"].mean(), ls="--", c="grey", label="no skill")
            plt.xlabel("Recall"), plt.ylabel("Precision"), plt.title(f"Test precision-recall: {name}")
            plt.legend(), plt.tight_layout(), plt.savefig("pr_curve.png", dpi=120), plt.close()

    # Sensitivity check: how much does time-in-ICU alone drive the result?
    m = boosting().fit(Xs["train"].drop(columns="ICULOS"), ys["train"])
    pv = m.predict_proba(Xs["val"].drop(columns="ICULOS"))[:, 1]
    pt = m.predict_proba(Xs["test"].drop(columns="ICULOS"))[:, 1]
    out["boosting_without_iculos"] = scores(ys["test"], pt, ids[idx["test"]],
                                            best_f1_threshold(ys["val"], pv))
    out["test_prevalence"] = float(ys["test"].mean())
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
