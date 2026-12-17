"""Step 3: train the models, choose the best on validation, test it ONCE.

Models compared
  naive_prior             predicts the base rate (= a random queue)        baseline
  text_logreg             statement text only, logistic regression          baseline
  full_logreg             text + subjects/venue/job/state + track record   challenger  <- released
  full_hgb                same information, gradient boosting               challenger
  leak_raw_history        dataset history counts (contain the answer)       NOT allowed, demo
  leak_corrected_history  dataset counts minus own verdict (still leaks)    NOT allowed, demo
  leak_justification      adds the journalist's ruling text                 NOT allowed, demo
  fair_with_party         adds political party                              fairness check only

Run:  python train.py
"""
import json
import os
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import settings as S
from data_prep import load
from features import model_input, text_and_metadata, text_and_metadata_dense, text_only


# ---------------------------------------------------------------- metrics
def top_share(scores, share):
    """True for the highest-scoring `share` of claims (the check queue)."""
    k = max(1, int(round(share * len(scores))))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    return mask


def evaluate(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    queue = top_share(p, S.CAPACITY)
    base = y.mean()
    return {"pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p),
            "precision_at_20": y[queue].mean(),          # share of checked claims that are false
            "recall_at_20": y[queue].sum() / y.sum(),    # share of all false claims that get checked
            "lift": y[queue].mean() / base,
            "accuracy": accuracy_score(y, p >= 0.5),
            "macro_f1": f1_score(y, p >= 0.5, average="macro"),
            "base_rate": base}


def confidence_interval(y, p, n=S.BOOTSTRAP_SAMPLES):
    """95% bootstrap interval for PR-AUC, ROC-AUC and precision@20%."""
    rng = np.random.default_rng(S.SEED)
    y, p = np.asarray(y), np.asarray(p)
    keys = ["pr_auc", "roc_auc", "precision_at_20"]
    draws = {k: [] for k in keys}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = evaluate(y[i], p[i])
        for k in keys:
            draws[k].append(m[k])
    return {f"{k}_ci": f"{np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f}" for k, v in draws.items()}


def business_value(precision, base):
    checks = S.CLAIMS_PER_WEEK * S.CAPACITY
    found, random_found = checks * precision, checks * base
    hours_saved = (found / base - checks) * S.HOURS_PER_CHECK
    return {"false_found_per_week": found, "false_found_random": random_found,
            "extra_false_per_week": found - random_found, "hours_saved_per_week": hours_saved,
            "eur_saved_per_year": hours_saved * S.HOURLY_COST_EUR * 48}


# ---------------------------------------------------------------- models
def logreg(C):
    return LogisticRegression(C=C, max_iter=3000, solver="liblinear", random_state=S.SEED)


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=6,
                                          l2_regularization=1.0, random_state=S.SEED)


# name: (build pipeline for a given C, model_input options, tune C?, allowed in production?)
EXPERIMENTS = {
    "naive_prior": (lambda C: Pipeline([("f", text_only()), ("m", DummyClassifier(strategy="prior"))]), {}, False, True),
    "text_logreg": (lambda C: Pipeline([("f", text_only()), ("m", logreg(C))]), {}, True, True),
    "full_logreg": (lambda C: Pipeline([("f", text_and_metadata()), ("m", logreg(C))]), {}, True, True),
    "full_hgb": (lambda C: Pipeline([("f", text_and_metadata_dense()), ("m", gbm())]), {}, False, True),
    "leak_raw_history": (lambda C: Pipeline([("f", text_and_metadata()), ("m", logreg(C))]), {"history": "raw"}, True, False),
    "leak_corrected_history": (lambda C: Pipeline([("f", text_and_metadata_dense()), ("m", gbm())]),
                       {"history": "corrected"}, False, False),
    "leak_justification": (lambda C: Pipeline([("f", text_and_metadata()), ("m", logreg(C))]),
                    {"with_justification": True}, True, False),
    "fair_with_party": (lambda C: Pipeline([("f", text_and_metadata(use_party=True)), ("m", logreg(C))]), {}, True, False),
}


def fit_best(name, train, val):
    build, options, tune, _ = EXPERIMENTS[name]
    Xtr, Xva = model_input(train, **options), model_input(val, **options)
    best = None
    for C in (S.C_GRID if tune else [1.0]):
        t0 = time.perf_counter()
        pipe = build(C).fit(Xtr, train["y"])
        seconds = time.perf_counter() - t0
        p = pipe.predict_proba(Xva)[:, 1]
        m = evaluate(val["y"], p)
        if best is None or m["pr_auc"] > best["val"]["pr_auc"]:
            best = {"C": C, "pipe": pipe, "val": m, "val_scores": p, "seconds": seconds}
    best["train"] = evaluate(train["y"], best["pipe"].predict_proba(Xtr)[:, 1])
    print(f"{name:23s} C={best['C']:<5} validation PR-AUC={best['val']['pr_auc']:.3f}")
    return best


def cross_validation(name, C, train):
    build, options, *_ = EXPERIMENTS[name]
    X, y = model_input(train, **options), train["y"].to_numpy()
    scores = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=S.SEED).split(X, y):
        p = build(C).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        scores.append(evaluate(y[te], p)["pr_auc"])
    return float(np.mean(scores)), float(np.std(scores))


def choose(results):
    """Best validation PR-AUC; a more complex model must win by MIN_GAIN."""
    best = "text_logreg"
    for name in ["full_logreg", "full_hgb"]:
        if results[name]["val"]["pr_auc"] >= results[best]["val"]["pr_auc"] + S.MIN_GAIN:
            best = name
    return best


def fairness(test, p):
    """Error rates by party at the 20% cut-off (party is not a model input)."""
    queue = top_share(p, S.CAPACITY)
    group = test["party"].where(test["party"].isin(["republican", "democrat"]), "other / none")
    rows = []
    for g in ["republican", "democrat", "other / none"]:
        m = (group == g).to_numpy()
        y, q = test["y"].to_numpy()[m], queue[m]
        rows.append({"group": g, "claims": int(m.sum()), "share_likely_false": y.mean(),
                     "share_flagged": q.mean(), "precision_flagged": y[q].mean(),
                     "recall_false": q[y == 1].mean(), "false_positive_rate": q[y == 0].mean()})
    return pd.DataFrame(rows)


def topics(test, p):
    queue = top_share(p, S.CAPACITY)
    t = test.assign(queued=queue, subject=test["subjects"].str.split(",")).explode("subject")
    g = t.groupby("subject").agg(claims=("y", "size"), share_false=("y", "mean"), flagged=("queued", "mean"))
    g["recall_false"] = t[t.y == 1].groupby("subject")["queued"].mean()
    return g.sort_values("claims", ascending=False).head(12).reset_index()


def six_class(train, val, test):
    """Same features, original 6 PolitiFact labels: comparison with Wang (2017)."""
    out = {}
    for name, feats in [("text_logreg", text_only), ("full_logreg", text_and_metadata)]:
        pipe = Pipeline([("f", feats()), ("m", LogisticRegression(C=1.0, max_iter=3000, random_state=S.SEED))])
        pipe.fit(model_input(train), train["label6"])
        out[name] = {s: float((pipe.predict(model_input(d)) == d["label6"]).mean())
                     for s, d in [("val", val), ("test", test)]}
    return out


def log_to_mlflow(results, chosen, test_metrics):
    """Optional experiment log (skipped if MLflow is not installed)."""
    try:
        import mlflow
    except ImportError:
        return
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import logging
    logging.getLogger("alembic").setLevel(logging.WARNING)
    mlflow.set_tracking_uri(f"sqlite:///{S.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("claimcheck")
    for name, r in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"allowed_in_production": EXPERIMENTS[name][3], "selected": name == chosen})
            mlflow.log_params({"C": r["C"], "seed": S.SEED, **EXPERIMENTS[name][1]})
            mlflow.log_metrics({f"val_{k}": float(v) for k, v in r["val"].items()})
            mlflow.log_metric("train_pr_auc", float(r["train"]["pr_auc"]))
            mlflow.log_metric("fit_seconds", float(r["seconds"]))
            if name == chosen:
                mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_metrics.items()})
                mlflow.log_artifact(str(S.MODEL_DIR / "model_card.json"))
                mlflow.log_artifact(str(S.RESULTS_DIR / "data_versions.csv"))


def main():
    for d in (S.RESULTS_DIR, S.MODEL_DIR):
        d.mkdir(exist_ok=True)
    train, val, test = load("train"), load("val"), load("test")

    # 1. fit every experiment on train, compare on validation
    results = {name: fit_best(name, train, val) for name in EXPERIMENTS}
    chosen = choose(results)
    print(f"\nchosen model: {chosen}")
    cv = {n: cross_validation(n, results[n]["C"], train) for n in ["text_logreg", "full_logreg", "full_hgb"]}

    # 2. the ONE look at the test set
    test_rows, scores = [], {}
    for name in ["naive_prior", "text_logreg", "full_logreg", "full_hgb"]:
        p = results[name]["pipe"].predict_proba(model_input(test))[:, 1]
        scores[name] = p
        m = evaluate(test["y"], p)
        test_rows.append({"model": name, **m, **confidence_interval(test["y"], p),
                          **business_value(m["precision_at_20"], m["base_rate"])})

    # 3. save tables
    pd.DataFrame([{"model": n, "allowed_in_production": EXPERIMENTS[n][3], "C": r["C"],
                   "train_pr_auc": r["train"]["pr_auc"], **{k: v for k, v in r["val"].items()},
                   "cv_pr_auc_mean": cv.get(n, (np.nan, np.nan))[0],
                   "cv_pr_auc_std": cv.get(n, (np.nan, np.nan))[1], "fit_seconds": r["seconds"]}
                  for n, r in results.items()]).to_csv(S.RESULTS_DIR / "validation_results.csv", index=False)
    test_table = pd.DataFrame(test_rows)
    test_table.to_csv(S.RESULTS_DIR / "test_results.csv", index=False)
    p_party = results["fair_with_party"]["pipe"].predict_proba(model_input(test))[:, 1]
    pd.concat([fairness(test, scores[chosen]).assign(model=chosen),
               fairness(test, p_party).assign(model="fair_with_party")]).to_csv(
        S.RESULTS_DIR / "fairness_by_party.csv", index=False)
    topics(test, scores[chosen]).to_csv(S.RESULTS_DIR / "topics_test.csv", index=False)
    (S.RESULTS_DIR / "six_class_accuracy.json").write_text(json.dumps(six_class(train, val, test), indent=2))
    pd.DataFrame({"id": test["id"], "y": test["y"], **{f"p_{k}": v for k, v in scores.items()}}).to_csv(
        S.RESULTS_DIR / "test_scores.csv", index=False)

    # 4. save the released model + its priority thresholds
    val_p = results[chosen]["val_scores"]
    card = {"model": chosen, "C": results[chosen]["C"],
            "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "threshold_high": float(np.quantile(val_p, 1 - S.CAPACITY)),   # top 20% -> HIGH
            "threshold_low": float(np.quantile(val_p, 0.5)),               # below median -> LOW
            "validation": {k: float(v) for k, v in results[chosen]["val"].items()},
            "test": {k: float(v) for k, v in evaluate(test["y"], scores[chosen]).items()}}
    joblib.dump(results[chosen]["pipe"], S.MODEL_DIR / "claimcheck_model.joblib")
    (S.MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2))
    (S.RESULTS_DIR / "model_card.json").write_text(json.dumps(card, indent=2))   # copy kept in GitHub
    log_to_mlflow(results, chosen, card["test"])

    pd.set_option("display.width", 200)
    print("\nTEST RESULTS\n" + test_table[["model", "pr_auc", "pr_auc_ci", "roc_auc", "precision_at_20",
                                           "lift", "extra_false_per_week"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
