"""Score new claims with the trained model, and explain the score.

Run:  python predict.py "Says crime has doubled in every big city since 2020."
"""
import json
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from data_prep import HIST_COLS, tidy_context
from features import HISTORY
from settings import DATA_DIR, MODEL_DIR


@lru_cache(maxsize=1)
def load_model():
    pipe = joblib.load(MODEL_DIR / "claimcheck_model.joblib")
    card = json.loads((MODEL_DIR / "model_card.json").read_text())
    history = pd.read_parquet(DATA_DIR / "speaker_history.parquet").set_index("speaker")
    return pipe, card, history


def _tidy(v):
    v = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    return " ".join(v.strip().lower().split()) or "unknown"


def prepare(claims):
    """Claim records -> model input (looks up the speaker's track record)."""
    _, _, history = load_model()
    c = claims.copy()
    for col in ["subjects", "speaker", "job", "state", "party", "context"]:
        c[col] = c[col].map(_tidy) if col in c else "unknown"
    c["context"] = tidy_context(c["context"])
    c["subjects"] = c["subjects"].str.replace(r"\s*,\s*", ",", regex=True).str.replace(" ", "-")
    record = history.reindex(c["speaker"]).fillna(0)
    X = c[["statement", "subjects", "context", "job", "state", "party"]].copy()
    for h, src in zip(HISTORY, HIST_COLS):
        X[h] = record[src].to_numpy(dtype=float)
    return X


def priority(p, card):
    if p >= card["threshold_high"]:
        return "HIGH - check first"
    if p >= card["threshold_low"]:
        return "MEDIUM - check if capacity allows"
    return "LOW - unlikely to be false"


def score(claims):
    pipe, card, _ = load_model()
    X = prepare(claims)
    out = claims.copy()
    out["p_likely_false"] = pipe.predict_proba(X)[:, 1]
    out["priority"] = [priority(p, card) for p in out["p_likely_false"]]
    out["speaker_known"] = (X[HISTORY].sum(axis=1) > 0).to_numpy()
    return out


def explain(claim, top=8):
    """Which signals pushed the score up or down (weight x value of the linear model)."""
    pipe, _, _ = load_model()
    X = prepare(claim)
    feats, model = pipe.named_steps["f"], pipe.named_steps["m"]
    x = feats.transform(X)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contrib = x * model.coef_[0]
    names = feats.get_feature_names_out().astype(str)
    is_hist = np.char.startswith(names, "history__")
    h = X[HISTORY].to_numpy(dtype=float)[0]
    record = ("speaker track record: none (new speaker)" if h.sum() == 0 else
              f"speaker track record: {int(h.sum())} checks, {h[:3].sum() / h.sum():.0%} false-ish")
    keep = np.flatnonzero((contrib != 0) & ~is_hist & ~np.char.startswith(names, "text__char__"))
    df = pd.DataFrame({"feature": list(names[keep]) + [record],
                       "contribution": list(contrib[keep]) + [contrib[is_hist].sum()]})
    df["feature"] = (df["feature"].str.replace("text__word__", "word: ", regex=False)
                     .str.replace("subjects__", "subject: ", regex=False)
                     .str.replace(r"cat_(\w+)__\w+?_", r"\1: ", regex=True)
                     .str.replace("infrequent_sklearn", "other / rare value", regex=False))
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).head(top)


def score_one(statement, **details):
    claim = pd.DataFrame([{"statement": statement, **details}])
    r = score(claim).iloc[0]
    reasons = explain(claim)
    return {"p_likely_false": round(float(r.p_likely_false), 4), "priority": r.priority,
            "speaker_known": bool(r.speaker_known),
            "explanation": [{"feature": f, "contribution": round(float(c), 4)}
                            for f, c in zip(reasons.feature, reasons.contribution)]}


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Says the unemployment rate has tripled since the governor took office."
    print(json.dumps(score_one(text), indent=2))
