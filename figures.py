"""Step 5: draw the charts used in the report and the app.

Run:  python figures.py
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import settings as S  # noqa: E402
from data_prep import load  # noqa: E402
from train import top_share  # noqa: E402

COLORS = {"naive_prior": "#9c9c9c", "text_logreg": "#257de0", "full_logreg": "#6a4ce2", "full_hgb": "#00b894",
          "leak_raw_history": "#ec4647", "leak_corrected_history": "#f47230", "leak_justification": "#e7a33e",
          "fair_with_party": "#5c6f82"}
NAMES = {"naive_prior": "Naive (base rate)", "text_logreg": "Text only (LR)", "full_logreg": "Text + metadata (LR)",
         "full_hgb": "Text + metadata (GBM)", "leak_raw_history": "LEAK: raw history",
         "leak_corrected_history": "LEAK: 'corrected' history", "leak_justification": "LEAK: + ruling text",
         "fair_with_party": "Ablation: + party"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.titleweight": "bold", "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(S.FIGURES_DIR / name)
    plt.close(fig)


def labels_chart():
    fig, ax = plt.subplots(figsize=(7, 2.8))
    x = np.arange(len(S.LABELS))
    for i, (split, col) in enumerate([("train", "#257de0"), ("val", "#f47230"), ("test", "#00b894")]):
        share = load(split)["label"].value_counts(normalize=True).reindex(S.LABELS)
        ax.bar(x + (i - 1) * 0.27, 100 * share.values, width=0.25, color=col, label=split)
    ax.set_xticks(x, S.LABELS)
    ax.axvline(2.5, color="black", ls="--", lw=1)
    ax.text(1, 23, "→ 'likely false' (1)", ha="center", fontsize=8)
    ax.text(4, 23, "→ 'likely true' (0)", ha="center", fontsize=8)
    ax.set_ylim(0, 25)
    ax.set_ylabel("% of claims")
    ax.set_title("PolitiFact verdicts by split, and the binary target", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, "fig_labels.png")


def model_comparison():
    v = pd.read_csv(S.RESULTS_DIR / "validation_results.csv").set_index("model").loc[list(NAMES)].reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bars = ax.barh(range(len(v)), v.pr_auc, color=[COLORS[m] for m in v.model], height=0.62)
    for b, ok in zip(bars, v.allowed_in_production):
        if not ok:
            b.set_hatch("///")
            b.set_edgecolor("white")
    for i, val in enumerate(v.pr_auc):
        ax.text(val + 0.005, i, f"{val:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(v)), [NAMES[m] for m in v.model])
    ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_xlim(0.4, 0.88)
    ax.set_xlabel("Validation PR-AUC (higher is better)")
    ax.set_title("Model comparison on validation (hatched = not allowed)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_model_comparison.png")


def capacity_curve():
    s = pd.read_csv(S.RESULTS_DIR / "test_scores.csv")
    shares = np.linspace(0.05, 1.0, 39)
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for m in ["text_logreg", "full_logreg", "full_hgb"]:
        precision = [s.y[top_share(s[f"p_{m}"].to_numpy(), c)].mean() for c in shares]
        ax.plot(100 * shares, 100 * np.array(precision), lw=2, color=COLORS[m], label=NAMES[m])
    ax.axhline(100 * s.y.mean(), color="#666666", ls="--", lw=1)
    ax.text(30, 100 * s.y.mean() - 2.5, "random selection (base rate)", fontsize=8, color="#666666")
    ax.axvline(20, color="black", ls=":", lw=1)
    ax.text(21, 82, "desk capacity\n20% of claims", fontsize=8)
    ax.set_xlabel("Share of incoming claims the desk checks (%)")
    ax.set_ylabel("Checked claims that are false (%)")
    ax.set_ylim(38, 90)
    ax.set_title("Test set: precision of the check queue at each capacity", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.9))
    save(fig, "fig_capacity_curve.png")


def fairness_chart():
    f = pd.read_csv(S.RESULTS_DIR / "fairness_by_party.csv")
    f = f[f.model == "full_logreg"]
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.6), sharey=True)
    for ax, (col, title) in zip(axes, [("share_likely_false", "Base rate: claims false"),
                                       ("recall_false", "False claims flagged (TPR)"),
                                       ("false_positive_rate", "True claims flagged (FPR)")]):
        ax.barh(f.group, 100 * f[col], color=["#5c6f82", "#5c6f82", "#9c9c9c"], height=0.55)
        for i, val in enumerate(f[col]):
            ax.text(100 * val + 1, i, f"{100 * val:.0f}%", va="center", fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(0, 70)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.suptitle("Released model on test, by speaker's party (party is NOT a model input)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(S.FIGURES_DIR / "fig_fairness.png")
    plt.close(fig)


def topics_chart():
    t = load("train").assign(subject=lambda d: d.subjects.str.split(",")).explode("subject")
    g = t.groupby("subject").y.agg(["size", "mean"])
    g = g[g["size"] >= 500].sort_values("mean")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(g.index, 100 * g["mean"], color="#257de0", height=0.6)
    ax.axvline(100 * t.drop_duplicates("id").y.mean(), color="black", ls="--", lw=1)
    for i, (n, m) in enumerate(zip(g["size"], g["mean"])):
        ax.text(100 * m + 0.6, i, f"{100 * m:.0f}%  (n={n})", va="center", fontsize=7.5)
    ax.set_xlim(0, 75)
    ax.set_xlabel("Share of claims rated 'likely false' (training data, %)")
    ax.set_title("False-claim share by topic (dashed = average)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_subjects.png")


def top_words_chart():
    pipe = joblib.load(S.MODEL_DIR / "claimcheck_model.joblib")
    w = pd.Series(pipe.named_steps["m"].coef_[0], index=pipe.named_steps["f"].get_feature_names_out())
    w = w[w.index.str.startswith("text__word__")]
    w.index = w.index.str.replace("text__word__", "")
    top = pd.concat([w.nsmallest(10), w.nlargest(10).iloc[::-1]])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(top.index, top.values, color=["#00b894" if v < 0 else "#ec4647" for v in top.values], height=0.65)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Weight (← towards 'likely true' | towards 'likely false' →)")
    ax.set_title("Words with the strongest pull in the released model", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_top_words.png")


if __name__ == "__main__":
    S.FIGURES_DIR.mkdir(exist_ok=True)
    labels_chart()
    model_comparison()
    capacity_curve()
    fairness_chart()
    topics_chart()
    top_words_chart()
    print(f"charts saved in {S.FIGURES_DIR}")
