# ClaimCheck: finding fake news faster

**M516 Business Project in Big Data & AI** · Topic: *Detecting and Mitigating Fake News*

| | |
|---|---|
| Author | Sona Tumkur Nataraju (Student ID: GH1050773) |
| Repository | https://github.com/sonakonde22-lgtm/Claimcheck |
| Video demonstration | `https://drive.google.com/file/d/1SnFeTSAdKQAOzFEcGDyukoJ9ZEPqJzEg/view?usp=sharing ' |
| Dataset | LIAR-PLUS (Alhindi et al., 2018): https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/train2.tsv (also `val2.tsv`, `test2.tsv`) |

## What it does

A fact-checking team receives about **250 political claims a week** but can check only **50**.
ClaimCheck reads each claim, estimates how likely it is to be **false**, and puts the riskiest
claims at the top of the list, so the team checks those first. It never decides what is true;
people do.

It includes:
- a **web app** with four tabs: check a claim · weekly queue · "can you beat the model?" quiz · results
- a **REST API** that other software can call
- a **pipeline** that downloads the data, trains the model and tests it with one command

**Status:** complete and working (pipeline, trained model, web app, API, tests, documentation).
Next step would be an 8-week pilot with a real fact-checking team.

## Results (test data the model never saw: 1,262 claims)

| Model | PR-AUC (95% interval) | ROC-AUC | False claims in the top 20% |
|---|---|---|---|
| Random choice (baseline) | 0.437 | 0.500 | 43.7% |
| Text only, logistic regression | 0.608 (0.567–0.651) | 0.673 | 64.7% |
| **Text + metadata, logistic regression (chosen)** | **0.649 (0.607–0.692)** | **0.705** | **69.8%** |
| Text + metadata, gradient boosting | 0.618 (0.576–0.665) | 0.681 | 65.1% |

**In practice:** when the team checks 50 claims, about **35 are false** instead of 22 at random,
which means **13 more false claims found every week**.

## Screenshots

| Check a claim | Weekly queue |
|---|---|
| ![Check a claim](figures/screen_check.png) | ![Weekly queue](figures/screen_queue.png) |

| Can you beat the model? | Results and fairness |
|---|---|
| ![Quiz](figures/screen_learn.png) | ![Insights](figures/screen_insights.png) |

## How to run

You need **Python 3.11 or newer** and an internet connection.

**Easiest:** one script installs everything and runs the project (about 5–10 minutes):

| Mac / Linux | Windows |
|---|---|
| `bash setup_and_run.sh` | `setup_and_run.bat` |

**Then start the app:**

| Mac / Linux | Windows |
|---|---|
| `source .venv/bin/activate && streamlit run app.py` | `.venv\Scripts\activate && streamlit run app.py` |

The app opens at http://localhost:8501. Other useful commands (with the environment active):

```bash
python run_pipeline.py          # run everything again
python -m pytest                # run the tests (7)
uvicorn api:app --port 8000     # start the API, docs at http://localhost:8000/docs
python predict.py "Says crime has doubled in every big city since 2020."
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment log (needs: pip install mlflow)
```

You can also open `run_project.ipynb` in Jupyter or VS Code and run it step by step.

## Files

| File | What it does |
|---|---|
| `settings.py` | All settings in one place (data links, business numbers) |
| `data_prep.py` | Step 1: downloads, checks and cleans the data |
| `features.py` | Step 2: turns a claim into numbers for the model |
| `train.py` | Step 3: trains and compares the models, tests the best one once |
| `monitor.py` | Step 4: drift check (is new data different?) and speed |
| `figures.py` | Step 5: draws the charts |
| `run_pipeline.py` | Runs steps 1–5 with one command |
| `predict.py` | Scores new claims and explains the score |
| `app.py` | The web app |
| `api.py` | The REST API |
| `tests/` | Automatic tests |
| `results/` | Result tables, data versions and model card (created by the pipeline) |
| `figures/` | Charts and screenshots |

![Architecture](figures/fig_architecture.png)

## How it works

1. **Data:** about 12,800 political claims rated by PolitiFact journalists on a six-point scale.
   *Pants-fire, false* and *barely-true* count as **likely false**. The official train / validation /
   test split is used; 12 claims that appeared twice across splits were removed.
2. **What the model sees:** the words of the claim, its topics, where it was said, the speaker's
   job and state, and the speaker's **track record** of earlier verdicts.
3. **Choosing a model:** four models are compared on validation data. The simpler logistic
   regression won, because the more complex gradient boosting was not better.
4. **Testing:** the chosen model is tested **once** on the untouched test data.

## Experiment log

Every training run is recorded with **MLflow** in the file `mlflow.db` (created by `python run_pipeline.py`;
not uploaded to GitHub, because it is recreated on every run).

- One run per model (8 runs), with its settings (`C`, seed, data options), validation scores and training time.
- Tags: `allowed_in_production` (False for the leakage demos and the party test) and `selected`.
- **The released model is the run `full_logreg` with tag `selected = True`.** It also stores the test
  scores, `model_card.json` and `data_versions.csv`.

To look at the runs in your browser:

```bash
pip install mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://localhost:5000
```

Copies of the key results are kept in `results/` so they are visible on GitHub:
`validation_results.csv` (all 8 models), `test_results.csv`, `fairness_by_party.csv`,
`model_card.json` (released model + thresholds) and `data_versions.csv` (SHA-256 of each data file).

## Data dictionary

| Field | Meaning | Known when a claim arrives? | Used by the model? |
|---|---|---|---|
| `statement` | The claim's text | yes | yes (words and word parts) |
| `subjects` | Topic tags, e.g. `health-care,taxes` | yes | yes |
| `context` | Where it was said, e.g. `tv ad`, `speech` | yes | yes (40 most common, rest = "other") |
| `job`, `state` | Speaker's job and US state (`unknown` if missing) | yes | yes |
| `speaker` | Speaker's name | yes | only to look up the track record |
| `hist_*` (6 columns) | Speaker's earlier verdicts, counted from **training data only** | yes | yes |
| `party` | Speaker's party | yes | **no** (fairness decision; used only for the fairness check) |
| `label` | PolitiFact verdict (6 levels) | **no**, this is the answer | becomes the target |
| `y` | 1 = pants-fire / false / barely-true, 0 = the rest | **no** | **target** |
| `justification` | Journalist's ruling text | **no**, written during the fact-check | **never** (leakage) |
| `*_c` count columns | The dataset's own speaker history | **no**, they include this claim's verdict | **never** (leakage) |

Data quality per split: `results/data_quality.csv` (2 invalid rows, 1 duplicate ID, 12 claims repeated
across splits removed, missing job / state / venue counts).

## Model card

- **Use it for:** ordering the weekly list of claims a fact-checking team will check, with reasons.
- **Do not use it for:** publishing "true / false" verdicts, removing content, judging people or
  parties, non-English or non-political text, or any decision without a human.
- **Model:** logistic regression (`C = 0.5`) on the claim's words, topics, venue, job, state and
  speaker track record. Priority: **HIGH** = top 20% of scores, **MEDIUM** = above the median, else **LOW**.
- **Trained on:** 10,240 PolitiFact claims (US politics, 2007–2016).
- **Performance (test, used once):** 69.8% false claims in the top 20% (95% interval 63.5–75.0%)
  vs 43.7% at random; PR-AUC 0.649; ROC-AUC 0.705; 6-class accuracy 27.7% (Wang, 2017: 27.4%).
- **Leakage found and fixed:** the dataset's own history columns already contain each claim's verdict.
  With them the score looks like 0.83, but the honest score is 0.71 (validation PR-AUC). The track
  record is rebuilt from training data only, and a test makes sure the leak cannot come back.
- **Fairness:** party is not an input, but true claims by Republican speakers are flagged more often
  than those by Democrats (16% vs 6%); base rates in this dataset also differ (46% vs 33% false).
  Adding party would widen the gap (18% vs 4%), so it stays out. A flag means *check first*, never *false*.
- **Limitations:** the model learns from wording and names, so it cannot verify facts. Two in three
  false claims still fall outside a 20% queue. Training score (0.85) is higher than validation
  (0.71), so it partly memorises. Data is old and US-only, so a pilot must confirm it works today.

## Reproduce the results

`python run_pipeline.py` always gives the same numbers (fixed random seed 42):
10,240 / 1,277 / 1,262 claims after cleaning, chosen model `full_logreg`,
test PR-AUC 0.649, ROC-AUC 0.705, 69.8% false claims in the top 20%.
