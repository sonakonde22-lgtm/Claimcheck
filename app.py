"""ClaimCheck web app.

Run:  streamlit run app.py      (after `python run_pipeline.py`)
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import settings as S

st.set_page_config(page_title="ClaimCheck", page_icon="🔎", layout="wide")

if not (S.MODEL_DIR / "claimcheck_model.joblib").exists():
    st.error("No trained model yet. Run `python run_pipeline.py` first.")
    st.stop()

from data_prep import load  # noqa: E402
from predict import explain, load_model, score  # noqa: E402

_, card, _ = load_model()


@st.cache_data
def test_claims():
    return load("test")


# ---------- sidebar
st.sidebar.title("🔎 ClaimCheck")
st.sidebar.caption("AI triage for a fact-checking desk")
st.sidebar.markdown(f"**Model:** `{card['model']}`  \n**Test ROC-AUC:** {card['test']['roc_auc']:.2f}  \n"
                    f"**False claims in top 20%:** {card['test']['precision_at_20']:.0%} "
                    f"(random: {card['test']['base_rate']:.0%})")
st.sidebar.warning("A high score means *check this first*, never *this is false*. "
                   "Every verdict is made by a human fact-checker.")

tab1, tab2, tab3, tab4 = st.tabs(["✍️ Check a claim", "📋 Triage queue", "🎓 Learn to spot", "📊 Model insights"])

# ---------- 1. one claim
with tab1:
    st.header("How urgently should this claim be checked?")
    examples = {
        "(type your own)": ("", "", ""),
        "Unemployment claim in a TV ad": ("Says the unemployment rate in the state has tripled since the governor "
                                          "took office.", "jobs,economy", "a tv ad"),
        "Health-care cost claim": ("Under the new health care law, premiums for every family will double next year.",
                                   "health-care", "a campaign rally"),
        "Budget statistic in a press release": ("The city's budget for road repairs increased by 4 percent compared "
                                                "with last year.", "transportation,state-budget", "a news release"),
    }
    s0, su0, c0 = examples[st.selectbox("Start from an example", list(examples))]
    statement = st.text_area("Claim", value=s0, height=90, placeholder="Paste a claim made by a public figure…")
    c1, c2, c3 = st.columns(3)
    speaker = c1.text_input("Speaker (optional)", placeholder="e.g. scott-walker")
    subjects = c2.text_input("Subjects (comma-separated)", value=su0, placeholder="e.g. taxes,economy")
    context = c3.text_input("Where was it said?", value=c0, placeholder="e.g. a tv ad")
    if st.button("Assess claim", type="primary", disabled=len(statement.strip()) < 10):
        claim = pd.DataFrame([{"statement": statement, "speaker": speaker, "subjects": subjects, "context": context}])
        r = score(claim).iloc[0]
        a, b, c = st.columns(3)
        a.metric("Probability 'likely false'", f"{r.p_likely_false:.0%}")
        b.metric("Priority", r.priority.split(" - ")[0])
        c.metric("Speaker track record", "known" if r.speaker_known else "none (new speaker)")
        {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[r.priority.split(" ")[0]](r.priority)
        reasons = explain(claim, top=10)
        reasons["direction"] = np.where(reasons.contribution > 0, "towards 'likely false'", "towards 'likely true'")
        st.subheader("Why? The signals that moved the score")
        st.altair_chart(alt.Chart(reasons).mark_bar().encode(
            x=alt.X("contribution:Q", title="contribution to the score"),
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=380)),
            color=alt.Color("direction:N", legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(domain=["towards 'likely false'", "towards 'likely true'"],
                                            range=["#ec4647", "#00b894"]))).properties(height=34 * len(reasons)),
            width="stretch")
        st.caption("Learned from 10,240 PolitiFact verdicts (2007-2016): patterns, not evidence about this claim.")

# ---------- 2. weekly queue
with tab2:
    st.header("This week's check queue")
    st.write("Upload a CSV with a `statement` column (optional: `speaker`, `subjects`, `context`), "
             "or use a sample of unseen test claims.")
    upload = st.file_uploader("Claims CSV", type="csv")
    n = st.slider("Claims arriving this week", 50, 500, S.CLAIMS_PER_WEEK, 25)
    cap = st.slider("Desk capacity (% of claims you can check)", 5, 60, int(100 * S.CAPACITY), 5)
    batch = pd.read_csv(upload) if upload is not None else test_claims().sample(n, random_state=7)
    ranked = score(batch).sort_values("p_likely_false", ascending=False).reset_index(drop=True)
    k = int(round(len(ranked) * cap / 100))
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    queue = ranked.head(k)
    if "y" in ranked:  # sample data has the real verdicts
        found, base = queue["y"].mean(), ranked["y"].mean()
        a, b, c = st.columns(3)
        a.metric("Claims checked", k)
        b.metric("Of which false", f"{found:.0%}", delta=f"{100 * (found - base):+.0f} pts vs random")
        c.metric("False claims found", int(queue["y"].sum()), delta=f"{queue['y'].sum() - k * base:+.1f} vs random")
    cols = [c for c in ["rank", "statement", "speaker", "p_likely_false", "priority", "label"] if c in queue]
    st.dataframe(queue[cols], hide_index=True, width="stretch",
                 column_config={"p_likely_false": st.column_config.ProgressColumn(
                     "p(likely false)", min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download ranked list (CSV)", ranked.to_csv(index=False), "claimcheck_queue.csv")

# ---------- 3. teaching mode
with tab3:
    st.header("Can you beat the model?")
    st.write("Guess whether this real claim was rated *likely false* (pants-fire, false or barely-true).")
    ss = st.session_state
    for key, value in {"i": 0, "you": 0, "ai": 0, "n": 0, "answered": False}.items():
        ss.setdefault(key, value)
    q = test_claims().sample(200, random_state=11).reset_index(drop=True).iloc[ss.i % 200]
    st.info(f"**“{q.statement}”**  \n— {q.speaker.replace('-', ' ').title()}, {q.context}")
    g1, g2 = st.columns(2)
    said_false = g1.button("🚩 Likely false", disabled=ss.answered)
    said_true = g2.button("✅ Likely true", disabled=ss.answered)
    guess = 1 if said_false else (0 if said_true else None)
    if guess is not None:
        p = score(pd.DataFrame([q]))["p_likely_false"].iloc[0]
        ss.n += 1
        ss.you += int(guess == q.y)
        ss.ai += int((p >= 0.5) == q.y)
        ss.answered, ss.last = True, (guess, int(p >= 0.5), p)
    if ss.answered:
        guess, ai, p = ss.last
        (st.success if guess == q.y else st.error)(
            f"PolitiFact rating: **{q.label}**. You were {'right' if guess == q.y else 'wrong'}.")
        st.write(f"Model: {p:.0%} likely false → {'🚩' if ai else '✅'} ({'right' if ai == q.y else 'wrong'})")
        if q.justification:
            with st.expander("What the fact-checkers found (excerpt)"):
                st.write(q.justification[:600] + ("…" if len(q.justification) > 600 else ""))
        if st.button("Next claim ➡️"):
            ss.i += 1
            ss.answered = False
            st.rerun()
    if ss.n:
        st.metric(f"Score after {ss.n} claims", f"You {ss.you}/{ss.n}  ·  Model {ss.ai}/{ss.n}")
    st.caption("In the training data, claims with precise numbers or percentages were rated false less often "
               "(31% vs 48%); predictions ('will ...') lean towards false. Patterns, not proof.")

# ---------- 4. insights
with tab4:
    st.header("How good is it, and where does it fail?")
    t = pd.read_csv(S.RESULTS_DIR / "test_results.csv")
    st.subheader("Untouched test set (1,262 claims)")
    st.dataframe(t[["model", "pr_auc", "pr_auc_ci", "roc_auc", "precision_at_20", "lift", "extra_false_per_week"]]
                 .style.format(precision=3), hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.image(str(S.FIGURES_DIR / "fig_capacity_curve.png"))
    b.image(str(S.FIGURES_DIR / "fig_model_comparison.png"))
    st.subheader("Fairness check by speaker's party")
    st.image(str(S.FIGURES_DIR / "fig_fairness.png"))
    a, b = st.columns(2)
    a.image(str(S.FIGURES_DIR / "fig_subjects.png"))
    b.image(str(S.FIGURES_DIR / "fig_top_words.png"))
    st.subheader("Drift check")
    st.dataframe(pd.read_csv(S.RESULTS_DIR / "drift_report.csv").round(3), hide_index=True, width="stretch")
