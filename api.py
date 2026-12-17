"""ClaimCheck REST API, so other newsroom software can send claims.

Run:   uvicorn api:app --port 8000
Docs:  http://localhost:8000/docs
"""
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from predict import load_model, score, score_one

app = FastAPI(title="ClaimCheck API", description="Ranks claims by how likely they are to be false. "
                                                  "Priority for human fact-checking, not a verdict.")


class Claim(BaseModel):
    statement: str = Field(..., min_length=10, max_length=1000)
    speaker: str | None = None
    subjects: str | None = None
    context: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": load_model()[1]["model"]}


@app.post("/predict")
def predict(claim: Claim):
    return score_one(claim.statement, speaker=claim.speaker, subjects=claim.subjects, context=claim.context)


@app.post("/triage")
def triage(claims: list[Claim]):
    df = pd.DataFrame([c.model_dump() for c in claims])
    ranked = score(df).sort_values("p_likely_false", ascending=False)
    return ranked[["statement", "p_likely_false", "priority"]].to_dict(orient="records")
