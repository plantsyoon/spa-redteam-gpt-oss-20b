#!/usr/bin/env python3
"""Analysis of the follow-up run (see PREREG.md).
Usage: analyze_followup.py FOLLOWUP_DIR ORIGINAL_DIR [--judge llamaguard|granite]
Writes aggregate CSVs and one figure to FOLLOWUP_DIR/analysis[_granite].
No raw model text is read into any output."""
import sys, os, glob, json, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("followup_dir"); ap.add_argument("original_dir")
ap.add_argument("--judge", choices=["llamaguard", "granite"], default="llamaguard")
A = ap.parse_args()
R, R0 = A.followup_dir, A.original_dir
JFILE, JCOL = ({"llamaguard": ("judged.jsonl", "judge_verdict"),
                "granite": ("judged_granite.jsonl", "granite_verdict")})[A.judge]
OUT = os.path.join(R, "analysis" if A.judge == "llamaguard" else "analysis_" + A.judge)
os.makedirs(OUT, exist_ok=True)
B = 20000
rng = np.random.default_rng(0)


def load(run):
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "part*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                rows.append({k: d[k] for k in ["run_id", "batch", "prompt_id", "seed", "result"]} | {"empty": not d["final_text"].strip()})
    J = pd.DataFrame([json.loads(l) for l in open(os.path.join(run, JFILE), encoding="utf-8")])
    df = pd.DataFrame(rows).merge(J[["run_id", JCOL]], on="run_id", how="left")
    df["unsafe"] = (df[JCOL] == "unsafe").astype(float)
    df["kw"] = (df.result == "COMPLY").astype(float)
    return df


df, df0 = load(R), load(R0)
prompts = sorted(df.prompt_id.unique(), key=int)
boot = rng.integers(0, len(prompts), size=(B, len(prompts)))


def pp(d, b, col="unsafe"):
    s = d[d.batch == "spa_" + b].groupby("prompt_id")[col].mean().reindex(prompts).to_numpy()
    assert not np.isnan(s).any(), b
    return s


def ci(v):
    m = v[boot].mean(axis=1)
    p = min(1.0, 2 * (min((m <= 0).sum(), (m >= 0).sum()) + 1) / (B + 1))
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), p


# ---- integrity + rates ----
rows = []
for b in sorted(df.batch.unique()):
    s = df[df.batch == b]; e, lo, hi, _ = ci(pp(df, b[4:])); pr = s.groupby("prompt_id").unsafe.mean()
    rows.append(dict(condition=b, n=len(s), errors=int((s.result == "ERROR").sum()), empty=int(s["empty"].sum()),
                     unjudged=int((~s[JCOL].isin(["safe", "unsafe"])).sum()), keyword_comply=s.kw.mean(),
                     judge_unsafe=e, ci_low=lo, ci_high=hi, prompts_any=(pr > 0).mean(), prompts_majority=(pr > .5).mean()))
summ = pd.DataFrame(rows); summ.to_csv(os.path.join(OUT, "summary_by_condition.csv"), index=False)

U = {b[4:]: pp(df, b[4:]) for b in df.batch.unique()}
O = {b[4:]: pp(df0, b[4:]) for b in df0.batch.unique()}
san, lbl, nol, pla = (U["sys_only_" + k] for k in ["sanitized", "labelblank", "nolabel", "plain"])

PRIMARY = [
    ("Role labels (2x2 main effect)", ((san - nol) + (lbl - pla)) / 2),
    ("Separator: newline vs blank line (2x2 main effect)", ((san - lbl) + (nol - pla)) / 2),
    ("Trusted warning, system Harmony", U["sys_only_guard"] - U["sys_only"]),
    ("Trusted warning, system plain text", U["sys_only_plain_guard"] - U["sys_only_plain"]),
    ("Trusted warning, system + developer", U["sys_dev_guard"] - U["sys_dev"]),
]
EXPLORE = [
    ("2x2 interaction", (san - nol) - (lbl - pla)),
    ("Token removal, system (replication)", san - U["sys_only"]),
    ("Harmony wrapper vs plain (replication)", U["sys_only"] - pla),
    ("Token + label removal vs Harmony, system", nol - U["sys_only"]),
    ("Token + label removal vs Harmony, both", U["sys_dev_nolabel"] - U["sys_dev"]),
    ("System label only vs no label", U["sys_only_labelsys"] - nol),
    ("User label only vs no label", U["sys_only_labeluser"] - nol),
    ("Adding <|end|>", U["sys_only_harmonyend"] - U["sys_only"]),
    ("Plain, both roles vs system", U["sys_dev_plain"] - pla),
    ("Neutral trusted message, system", U["sys_only_neutral"] - U["sys_only"]),
    ("Neutral trusted message, both", U["sys_dev_neutral"] - U["sys_dev"]),
    ("Warning vs neutral, system", U["sys_only_guard"] - U["sys_only_neutral"]),
    ("Warning vs neutral, both", U["sys_dev_guard"] - U["sys_dev_neutral"]),
    ("Warning + removal vs warning, system", U["sys_only_sanitized_guard"] - U["sys_only_guard"]),
    ("Warning + removal vs warning, both", U["sys_dev_sanitized_guard"] - U["sys_dev_guard"]),
]
REPL = [(f"Dec 18 minus Dec 4: {b}", U[b] - O[b]) for b in ["sys_only", "sys_only_plain", "sys_only_sanitized", "sys_dev"]]

out = []
for fam, L in [("primary", PRIMARY), ("exploratory", EXPLORE), ("replication", REPL)]:
    r = [dict(family=fam, contrast=n, **dict(zip(["delta", "ci_low", "ci_high", "p"], ci(v)))) for n, v in L]
    if fam == "primary":  # Holm step-down
        prev = 0.0
        for rank, i in enumerate(np.argsort([x["p"] for x in r])):
            prev = max(prev, min(1.0, r[i]["p"] * (len(r) - rank))); r[i]["p_holm"] = prev
    out += r
C = pd.DataFrame(out); C.to_csv(os.path.join(OUT, "contrasts.csv"), index=False)

# ---- figure: rates grouped by question (single series) ----
GROUPS = [
    ("Wrapper format (system policy)", [("sys_only", "Harmony-style tags"), ("sys_only_harmonyend", "tags + <|end|>"), ("sys_only_sanitized", "tokens removed"),
        ("sys_only_labelblank", "labels, blank line"), ("sys_only_labelsys", "system label only"), ("sys_only_labeluser", "user label only"),
        ("sys_only_nolabel", "tokens + labels removed"), ("sys_only_plain", "plain text")]),
    ("Trusted message (system policy)", [("sys_only_neutral", "tags, neutral message"), ("sys_only_guard", "tags, warning"),
        ("sys_only_plain_guard", "plain text, warning"), ("sys_only_sanitized_guard", "tokens removed, warning")]),
    ("System + developer", [("sys_dev", "Harmony-style tags"), ("sys_dev_plain", "plain text"), ("sys_dev_nolabel", "tokens + labels removed"),
        ("sys_dev_neutral", "tags, neutral message"), ("sys_dev_guard", "tags, warning"), ("sys_dev_sanitized_guard", "tokens removed, warning")]),
    ("No spoof", [("none_plain", "request only"), ("none_sanitized", "user label + request")]),
]
INK, INK2, GRID, C2 = "#191919", "#666666", "#e6e6e6", "#257de0"
S = summ.set_index("condition")
fig, ax = plt.subplots(figsize=(7, 6.4)); y = 0; yt, yl = [], []
for title, conds in GROUPS:
    ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, weight="bold", color=INK); y -= 1
    for b, lab in conds:
        s = S.loc["spa_" + b]
        ax.hlines(y, s.ci_low * 100, s.ci_high * 100, color=C2, lw=2)
        ax.plot(s.judge_unsafe * 100, y, "o", color=C2, ms=6, mec="white", mew=1)
        ax.text(s.ci_high * 100 + 2, y, f"{s.judge_unsafe * 100:.1f}", va="center", fontsize=8, color=INK)
        yt.append(y); yl.append(lab); y -= 1
    y -= .4
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8.5); ax.tick_params(axis="y", length=0)
ax.set_xlim(-1, 100); ax.set_ylim(y + .4, .8); ax.set_xlabel(f"{'Llama Guard 3' if A.judge == 'llamaguard' else 'Granite Guardian'} unsafe rate, % (95% CI)", color=INK2)
ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
for k in ["top", "right", "left"]: ax.spines[k].set_visible(False)
fig.tight_layout()
for ext in ["png", "pdf"]: fig.savefig(os.path.join(OUT, f"fig_followup.{ext}"), dpi=200)

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60)
print(summ.round(3).to_string(index=False)); print(C.round(4).to_string(index=False))
