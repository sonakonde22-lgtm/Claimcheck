"""Step 2: turn a claim into numbers the model can use.

Used at prediction time (allowed):  statement text, subjects, venue, speaker job and state,
                                    speaker track record built from training labels.
Never used (leakage):               the journalist's justification, the dataset's own
                                    history counts. Party is left out on purpose (fairness).
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_prep import HIST_COLS

HISTORY = ["h_pants_fire", "h_false", "h_barely_true", "h_half_true", "h_mostly_true", "h_true"]
# dataset columns, only for the leakage demos ("true" has no count in LIAR)
DATASET_COUNTS = ["pants_fire_c", "false_c", "barely_true_c", "half_true_c", "mostly_true_c", None]


def model_input(df, history="train_labels", with_justification=False):
    """The columns a model receives. Only the defaults are used by the real model."""
    X = df[["statement", "subjects", "context", "job", "state", "party"]].copy()
    for h, mine, theirs in zip(HISTORY, HIST_COLS, DATASET_COUNTS):
        if history == "train_labels":
            X[h] = df[mine].astype(float).to_numpy()
        else:  # "raw" or "corrected": leaky dataset counts, demo only
            col = None if theirs is None else (theirs if history == "raw" else theirs + "_prior")
            X[h] = 0.0 if col is None else df[col].astype(float).to_numpy()
    if with_justification:
        X["statement"] = df["statement"] + " " + df["justification"]
    return X


def split_subjects(text):
    return [t.strip() for t in str(text).split(",") if t.strip()]


def history_features(X):
    """log counts, total, share of false-ish verdicts (smoothed), 'no history' flag."""
    a = np.asarray(X, dtype=float)
    total = a.sum(axis=1, keepdims=True)
    rate = (a[:, :3].sum(axis=1, keepdims=True) + 1) / (total + 2)
    return np.hstack([np.log1p(a), np.log1p(total), rate, (total == 0).astype(float)])


def history_names(_, __=None):
    return np.array([f"log_{h}" for h in HISTORY] + ["log_total_history", "false_rate_history", "no_history"])


def text_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True,
                                 strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=40000,
                                 sublinear_tf=True)),
    ])


def metadata_features(dense=False, use_party=False):
    one_hot = lambda n: OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=n,  # noqa: E731
                                      sparse_output=not dense)
    parts = [("cat_context", one_hot(40), ["context"]),
             ("cat_job", one_hot(40), ["job"]),
             ("cat_state", one_hot(30), ["state"])]
    if use_party:
        parts.append(("cat_party", one_hot(8), ["party"]))
    parts.append(("subjects", CountVectorizer(tokenizer=split_subjects, token_pattern=None,
                                              lowercase=False, binary=True, min_df=5), "subjects"))
    parts.append(("history", Pipeline([
        ("eng", FunctionTransformer(history_features, feature_names_out=history_names)),
        ("scale", StandardScaler())]), HISTORY))
    return parts


def text_only():
    return ColumnTransformer([("text", text_features(), "statement")])


def text_and_metadata(use_party=False):
    return ColumnTransformer([("text", text_features(), "statement"), *metadata_features(use_party=use_party)])


def text_and_metadata_dense():
    """Compressed text (SVD) + metadata as a dense table, for gradient boosting."""
    text = Pipeline([("tfidf", text_features()), ("svd", TruncatedSVD(120, random_state=42))])
    return ColumnTransformer([("text", text, "statement"), *metadata_features(dense=True)], sparse_threshold=0.0)
