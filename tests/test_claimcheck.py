"""Tests: run with  python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import settings as S  # noqa: E402
from data_prep import COLUMNS, add_track_record, clean, read_raw  # noqa: E402
from features import model_input  # noqa: E402
from train import business_value, evaluate, top_share  # noqa: E402


def raw_rows():
    rows = []
    for i, label in enumerate(["false", "true", "half-true", "pants-fire", "mostly-true", "nonsense"]):
        rows.append(["0", f"{i}.json", label, f"Claim number {i} about taxes.", "taxes", "jane-doe",
                     "Senator", "Ohio", "republican", "1", "3", "2", "0", "1", "a tv ad", "Ruling text."])
    df = pd.DataFrame(rows)
    df.columns = COLUMNS
    return df


def test_labels_become_the_right_target():
    out = clean(raw_rows())
    assert len(out) == 5   # the row with an unknown label is dropped
    assert out.set_index("label")["y"].to_dict() == {
        "false": 1, "true": 0, "half-true": 0, "pants-fire": 1, "mostly-true": 0}


def test_wrong_file_format_stops_the_pipeline(tmp_path):
    bad = tmp_path / "bad.tsv"
    bad.write_text("a\tb\tc\n")
    with pytest.raises(ValueError):
        read_raw(bad)


def test_track_record_never_contains_the_claims_own_verdict():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"speaker": rng.choice(["a", "b", "c"], 300), "label": rng.choice(S.LABELS, 300)})
    before, _, _ = add_track_record(train, [])
    flipped = train.copy()
    flipped.loc[0, "label"] = "true" if train.loc[0, "label"] != "true" else "false"
    after, _, _ = add_track_record(flipped, [])
    cols = [c for c in before.columns if c.startswith("hist_")]
    assert (before.loc[0, cols].to_numpy() == after.loc[0, cols].to_numpy()).all()


def test_model_never_sees_the_ruling_text():
    df = pd.DataFrame({"statement": ["a claim"], "justification": ["SECRET RULING"], "subjects": ["x"],
                       "context": ["y"], "job": ["z"], "state": ["w"], "party": ["p"],
                       **{c: [0] for c in ["hist_pants_fire", "hist_false", "hist_barely_true",
                                           "hist_half_true", "hist_mostly_true", "hist_true"]}})
    assert "SECRET" not in model_input(df)["statement"].iloc[0]


def test_queue_metrics():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert top_share(p, 0.2).sum() == 2
    m = evaluate(y, p)
    assert m["precision_at_20"] == 1.0 and abs(m["lift"] - 5) < 1e-9


def test_business_value():
    v = business_value(0.6, 0.4)
    assert abs(v["extra_false_per_week"] - 10) < 1e-9


@pytest.mark.skipif(not (S.MODEL_DIR / "claimcheck_model.joblib").exists(), reason="run python run_pipeline.py first")
def test_api_predicts_a_probability():
    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    r = client.post("/predict", json={"statement": "Says the governor cut school funding by 50 percent."})
    assert r.status_code == 200 and 0 <= r.json()["p_likely_false"] <= 1
    assert client.post("/predict", json={"statement": "short"}).status_code == 422
