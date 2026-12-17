"""Step 1: download, check and clean the data.

Run:  python data_prep.py
"""
import hashlib

import numpy as np
import pandas as pd
import requests

from settings import DATA_DIR, DATA_FILES, DATA_URL, LABELS, LIKELY_FALSE, RESULTS_DIR, SEED

COLUMNS = ["row", "id", "label", "statement", "subjects", "speaker", "job", "state", "party",
           "barely_true_c", "false_c", "half_true_c", "mostly_true_c", "pants_fire_c",
           "context", "justification"]
COUNT_COLS = {"barely-true": "barely_true_c", "false": "false_c", "half-true": "half_true_c",
              "mostly-true": "mostly_true_c", "pants-fire": "pants_fire_c"}
HIST_COLS = ["hist_" + l.replace("-", "_") for l in LABELS]   # speaker track record


def download():
    """Download the three files once (skipped if they are already there) and record
    their SHA-256 fingerprint in results/data_versions.csv (the data version)."""
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    versions = []
    for name in DATA_FILES.values():
        path = DATA_DIR / name
        if not path.exists():
            path.write_bytes(requests.get(f"{DATA_URL}/{name}", timeout=60).content)
            print(f"downloaded {name}")
        content = path.read_bytes()
        versions.append({"file": name, "url": f"{DATA_URL}/{name}", "bytes": len(content),
                         "sha256": hashlib.sha256(content).hexdigest()})
    pd.DataFrame(versions).to_csv(RESULTS_DIR / "data_versions.csv", index=False)


def read_raw(path):
    # Normal CSV quoting is important: without it, quoted statements break into extra rows.
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, keep_default_na=False)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path.name}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df


def check(df, split):
    """Stop if the data is clearly broken; otherwise count the problems."""
    if len(df) < 500:
        raise ValueError(f"{split}: only {len(df)} rows")
    bad = ~df["label"].isin(LABELS)
    if bad.mean() > 0.01:
        raise ValueError(f"{split}: {bad.mean():.1%} unknown labels")
    return {"split": split, "rows_raw": len(df), "invalid_label": int(bad.sum()),
            "duplicate_id": int(df["id"].duplicated().sum()),
            "missing_job": int((df["job"].str.strip() == "").sum()),
            "missing_state": int((df["state"].str.strip() == "").sum()),
            "missing_context": int((df["context"].str.strip() == "").sum())}


def tidy(s):
    return s.fillna("").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def tidy_context(s):
    # "a tv ad" -> "tv ad", "speech." -> "speech"
    s = tidy(s).str.replace(r"^(a|an|the) ", "", regex=True).str.rstrip(" .;:,")
    return s.replace("", "unknown")


def clean(df):
    out = df[df["label"].isin(LABELS) & (df["statement"].str.strip() != "")].copy()
    out = out.drop_duplicates("id").drop(columns="row")
    out["statement"] = out["statement"].str.strip()
    out["justification"] = out["justification"].fillna("").str.strip()
    for c in ["speaker", "job", "state", "party"]:
        out[c] = tidy(out[c]).replace("", "unknown")
    out["context"] = tidy_context(out["context"])
    out["subjects"] = tidy(out["subjects"]).replace("", "unknown")
    for c in COUNT_COLS.values():
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    # Only for the leakage demo: the dataset's counts minus the claim's own verdict
    for label, col in COUNT_COLS.items():
        out[f"{col}_prior"] = (out[col] - (out["label"] == label).astype(int)).clip(lower=0)
    out["label6"] = out["label"].map({l: i for i, l in enumerate(LABELS)})
    out["y"] = out["label"].isin(LIKELY_FALSE).astype(int)
    return out.reset_index(drop=True)


def speaker_counts(df):
    """How many claims of each verdict every speaker has."""
    c = pd.crosstab(df["speaker"], df["label"]).reindex(columns=LABELS, fill_value=0)
    c.columns = HIST_COLS
    return c.drop(index="unknown", errors="ignore")


def add_track_record(train, others, folds=5):
    """Speaker track record built ONLY from training labels (no leakage).

    Training rows: counts from the other 4 folds, so a claim never sees its own verdict.
    Validation / test rows: counts from all training claims.
    """
    train = train.copy()
    fold = np.random.default_rng(SEED).integers(0, folds, len(train))
    record = np.zeros((len(train), len(HIST_COLS)))
    for k in range(folds):
        counts = speaker_counts(train[fold != k])
        rows = np.flatnonzero(fold == k)
        record[rows] = counts.reindex(train["speaker"].iloc[rows]).fillna(0).to_numpy()
    train[HIST_COLS] = record.astype(int)
    full = speaker_counts(train)
    result = []
    for d in others:
        d = d.copy()
        d[HIST_COLS] = full.reindex(d["speaker"]).fillna(0).astype(int).to_numpy()
        result.append(d)
    return train, result, full.reset_index()


def key(s):
    return (s.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
             .str.replace(r"\s+", " ", regex=True).str.strip())


def main():
    download()
    RESULTS_DIR.mkdir(exist_ok=True)
    report, seen, frames = [], set(), {}
    for split, name in DATA_FILES.items():
        raw = read_raw(DATA_DIR / name)
        info = check(raw, split)
        df = clean(raw)
        # a claim already in an earlier split is removed (test must be unseen)
        k = key(df["statement"])
        repeated = k.isin(seen)
        df, seen = df[~repeated].reset_index(drop=True), seen | set(k[~repeated])
        info.update(removed_repeats=int(repeated.sum()), rows_clean=len(df),
                    share_likely_false=round(float(df["y"].mean()), 3))
        report.append(info)
        frames[split] = df
    train, (val, test), history = add_track_record(frames["train"], [frames["val"], frames["test"]])
    for split, d in [("train", train), ("val", val), ("test", test)]:
        d.to_parquet(DATA_DIR / f"{split}.parquet", index=False)
    history.to_parquet(DATA_DIR / "speaker_history.parquet", index=False)
    table = pd.DataFrame(report)
    table.to_csv(RESULTS_DIR / "data_quality.csv", index=False)
    print(table.set_index("split").T.to_string())


def load(split):
    return pd.read_parquet(DATA_DIR / f"{split}.parquet")


if __name__ == "__main__":
    main()
