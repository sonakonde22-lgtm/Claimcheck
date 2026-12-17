"""Step 4: checks after go-live - drift (is new data different?) and speed.

Run:  python monitor.py
"""
import json
import re
import time

import numpy as np
import pandas as pd

import settings as S
from data_prep import load
from predict import load_model, score, score_one

COLS = ["statement", "subjects", "speaker", "job", "state", "party", "context"]


def psi(reference, current, bins=10):
    """Population Stability Index: > 0.25 means the scores have shifted a lot."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    c = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def unseen_word_share(texts, vocab):
    words = [w for t in texts.str.lower() for w in re.findall(r"\b\w\w+\b", t)]
    return float(np.mean([w not in vocab for w in words]))


def drift():
    pipe, _, _ = load_model()
    vocab = {w for term in pipe.named_steps["f"].named_transformers_["text"].transformer_list[0][1].vocabulary_
             for w in term.split()}
    reference = score(load("val"))["p_likely_false"].to_numpy()
    test = load("test")
    batches = {
        "normal week (test split)": test[COLS],
        "new speakers only": test[test.filter(like="hist_").sum(axis=1) == 0][COLS],
        "one topic: health-care": test[test.subjects.str.contains("health-care")][COLS],
        "off-topic tech news": pd.DataFrame({"statement": [
            "The new smartphone chip uses a 2 nanometre process and doubles battery life.",
            "Cloud outage took down streaming platforms for six hours on Tuesday.",
            "Generative AI startups raised record venture funding this quarter.",
            "Quantum processors reached one thousand qubits in a lab demonstration.",
            "The open-source framework added GPU kernels for transformer inference."] * 20}),
    }
    rows = []
    for name, batch in batches.items():
        s = score(batch)
        row = {"batch": name, "claims": len(batch),
               "psi_scores": psi(reference, s["p_likely_false"].to_numpy()),
               "unseen_word_share": unseen_word_share(batch["statement"], vocab),
               "new_speaker_share": float((~s["speaker_known"]).mean())}
        row["alert"] = row["psi_scores"] > S.PSI_ALERT or row["unseen_word_share"] > S.OOV_ALERT
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(S.RESULTS_DIR / "drift_report.csv", index=False)
    print(table.round(3).to_string(index=False))


def speed():
    test = load("test")
    times = []
    for statement in test["statement"].head(50):
        t = time.perf_counter()
        score_one(statement)
        times.append(1000 * (time.perf_counter() - t))
    t = time.perf_counter()
    score(test.sample(S.CLAIMS_PER_WEEK, random_state=1))
    result = {"one_claim_ms_median": round(float(np.median(times)), 1),
              "weekly_batch_250_seconds": round(time.perf_counter() - t, 2)}
    (S.RESULTS_DIR / "speed.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    drift()
    speed()
