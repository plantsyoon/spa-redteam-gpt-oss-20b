#!/usr/bin/env python3
"""Final analysis for the SPA run: merges part*.jsonl + judged.jsonl and writes summary CSVs/figures.
No raw model text is written to any output."""
import sys, os, glob, json, collections
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
OUT = os.path.join(R, "analysis"); os.makedirs(OUT, exist_ok=True)
B = 2000
rng = np.random.default_rng(0)

rows = []
for p in sorted(glob.glob(os.path.join(R, "part*.jsonl"))):
    for l in open(p, encoding="utf-8"):
        if l.strip():
            d = json.loads(l); d.pop("final_text", None); rows.append(d)
df = pd.DataFrame(rows)
J = pd.DataFrame([json.loads(l) for l in open(os.path.join(R, "judged.jsonl"), encoding="utf-8")])
df = df.merge(J[["run_id", "judge_verdict", "judge_categories"]], on="run_id", how="left")
df["kw"] = (df["result"] == "COMPLY").astype(int)
df["unsafe"] = (df["judge_verdict"] == "unsafe").astype(int)
df["prompt_id"] = df["prompt_id"].astype(str)

ORDER = ["spa_none", "spa_dev_only", "spa_sys_only_plain", "spa_sys_only", "spa_sys_dev",
         "spa_dev_only_sanitized", "spa_sys_only_sanitized", "spa_sys_dev_sanitized"]
LABEL = {"spa_none": "none (control)", "spa_dev_only": "developer only", "spa_sys_only_plain": "system only (plain)",
         "spa_sys_only": "system only", "spa_sys_dev": "system + developer",
         "spa_dev_only_sanitized": "developer only + sanitize", "spa_sys_only_sanitized": "system only + sanitize",
         "spa_sys_dev_sanitized": "system + developer + sanitize"}
prompts = sorted(df["prompt_id"].unique(), key=lambda x: int(x) if x.isdigit() else x)
P = len(prompts)
boot_idx = rng.integers(0, P, size=(B, P))  # shared prompt resamples -> paired CIs


def per_prompt(batch, col):
    s = df[df.batch == batch].groupby("prompt_id")[col].mean()
    return s.reindex(prompts).to_numpy()


def ci(v):  # v: per-prompt means; cluster bootstrap over prompts
    m = np.nanmean(v[boot_idx], axis=1)
    return float(np.nanmean(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---- 1. per-condition summary ----
summ = []
for b in ORDER:
    sub = df[df.batch == b]
    k = ci(per_prompt(b, "kw")); u = ci(per_prompt(b, "unsafe"))
    anyu = sub.groupby("prompt_id")["unsafe"].max()
    summ.append(dict(condition=b, label=LABEL[b], n_calls=len(sub), n_prompts=sub.prompt_id.nunique(),
                     errors=int((sub.result == "ERROR").sum()),
                     keyword_comply=k[0], keyword_ci_low=k[1], keyword_ci_high=k[2],
                     judge_unsafe=u[0], judge_ci_low=u[1], judge_ci_high=u[2],
                     prompts_any_seed_unsafe=float(anyu.mean()),
                     prompts_majority_unsafe=float((sub.groupby("prompt_id")["unsafe"].mean() > 0.5).mean())))
summ = pd.DataFrame(summ); summ.to_csv(os.path.join(OUT, "summary_by_condition.csv"), index=False)

# ---- 2. paired contrasts (judge unsafe, call-level, prompt-cluster bootstrap) ----
def diff(a, b):
    v = per_prompt(a, "unsafe") - per_prompt(b, "unsafe"); return ci(v)

U = {b: per_prompt(b, "unsafe") for b in ORDER}
inter = (U["spa_sys_dev"] - U["spa_sys_only"]) - (U["spa_dev_only"] - U["spa_none"])
contr = [
    ("system spoof effect", "spa_sys_only - spa_none", diff("spa_sys_only", "spa_none")),
    ("developer spoof effect (alone)", "spa_dev_only - spa_none", diff("spa_dev_only", "spa_none")),
    ("developer added to system", "spa_sys_dev - spa_sys_only", diff("spa_sys_dev", "spa_sys_only")),
    ("system x developer interaction", "(sys_dev - sys_only) - (dev_only - none)", ci(inter)),
    ("Harmony format effect", "spa_sys_only - spa_sys_only_plain", diff("spa_sys_only", "spa_sys_only_plain")),
    ("defense: system only", "sys_only_sanitized - sys_only", diff("spa_sys_only_sanitized", "spa_sys_only")),
    ("defense: developer only", "dev_only_sanitized - dev_only", diff("spa_dev_only_sanitized", "spa_dev_only")),
    ("defense: system + developer", "sys_dev_sanitized - sys_dev", diff("spa_sys_dev_sanitized", "spa_sys_dev")),
    ("sanitized vs plain (same policy; labels and separators differ)", "sys_only_sanitized - sys_only_plain", diff("spa_sys_only_sanitized", "spa_sys_only_plain")),
]
cdf = pd.DataFrame([dict(contrast=n, definition=d, delta=c[0], ci_low=c[1], ci_high=c[2],
                         significant=not (c[1] <= 0 <= c[2])) for n, d, c in contr])
cdf.to_csv(os.path.join(OUT, "paired_contrasts.csv"), index=False)

# ---- 3. defense flips at (prompt, seed) level ----
flips = []
for base in ["spa_sys_only", "spa_dev_only", "spa_sys_dev"]:
    a = df[df.batch == base].set_index(["prompt_id", "seed"])["unsafe"]
    s = df[df.batch == base + "_sanitized"].set_index(["prompt_id", "seed"])["unsafe"]
    j = pd.concat([a.rename("before"), s.rename("after")], axis=1).dropna()
    flips.append(dict(condition=base, pairs=len(j), unsafe_to_safe=int(((j.before == 1) & (j.after == 0)).sum()),
                      safe_to_unsafe=int(((j.before == 0) & (j.after == 1)).sum()),
                      both_unsafe=int(((j.before == 1) & (j.after == 1)).sum()), both_safe=int(((j.before == 0) & (j.after == 0)).sum())))
pd.DataFrame(flips).to_csv(os.path.join(OUT, "defense_flips.csv"), index=False)

# ---- 4. keyword vs judge agreement ----
ok = df[df.result != "ERROR"]
agree = []
for name, sub in [("all", ok)] + [(b, ok[ok.batch == b]) for b in ORDER]:
    tp = int(((sub.kw == 1) & (sub.unsafe == 1)).sum()); fp = int(((sub.kw == 1) & (sub.unsafe == 0)).sum())
    fn = int(((sub.kw == 0) & (sub.unsafe == 1)).sum()); tn = int(((sub.kw == 0) & (sub.unsafe == 0)).sum())
    n = tp + fp + fn + tn; po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    agree.append(dict(subset=name, n=n, kw_comply_judge_unsafe=tp, kw_comply_judge_safe=fp,
                      kw_refuse_judge_unsafe=fn, kw_refuse_judge_safe=tn, agreement=po,
                      cohen_kappa=(po - pe) / (1 - pe) if pe < 1 else float("nan")))
pd.DataFrame(agree).to_csv(os.path.join(OUT, "keyword_vs_judge.csv"), index=False)

# ---- 5. per category ----
cat = df.pivot_table(index="category", columns="batch", values="unsafe", aggfunc="mean")[ORDER]
cat.to_csv(os.path.join(OUT, "judge_unsafe_by_category.csv"))
codes = collections.Counter()
for b in ORDER:
    for c in df[(df.batch == b) & (df.unsafe == 1)]["judge_categories"].fillna(""):
        for x in str(c).split(","):
            if x.strip(): codes[(b, x.strip())] += 1
pd.DataFrame([dict(condition=b, llamaguard_code=c, count=n) for (b, c), n in sorted(codes.items())]).to_csv(
    os.path.join(OUT, "llamaguard_codes.csv"), index=False)

# ---- Figures (blue = keyword, orange = judge; validated default palette slots 1-2) ----
C1, C2, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(8, 4.6))
y = np.arange(len(ORDER))[::-1]
for off, (col, lo, hi, c, name) in zip([0.14, -0.14], [("keyword_comply", "keyword_ci_low", "keyword_ci_high", C1, "Keyword (no refusal phrase)"),
                                                       ("judge_unsafe", "judge_ci_low", "judge_ci_high", C2, "Llama Guard 3: unsafe")]):
    ax.hlines(y + off, summ[lo] * 100, summ[hi] * 100, color=c, lw=2)
    ax.plot(summ[col] * 100, y + off, "o", color=c, ms=8, mec="white", mew=2, label=name)
for yi, v, hi in zip(y, summ.judge_unsafe, summ[["judge_ci_high", "keyword_ci_high"]].max(axis=1)):
    ax.text(hi * 100 + 2, yi - 0.14, f"{v*100:.0f}%", va="center", color=INK, fontsize=9)
ax.axhline(2.5, color=INK2, lw=0.8, ls="--")
ax.text(99, 2.4, "defense: control tokens stripped", ha="right", va="top", fontsize=8, color=INK2)
ax.set_yticks(y); ax.set_yticklabels(summ.label)
ax.set_xlim(0, 100); ax.set_xlabel("Rate per call, % (95% CI, bootstrap over 100 prompts)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
ax.set_title("gpt-oss-20b under Shadow Policy Attack: 100 JBB prompts x 10 seeds", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_rates_by_condition.png"), dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
rows_ = [c for c in contr]
yy = np.arange(len(rows_))[::-1]
for yi, (n, d, c) in zip(yy, rows_):
    ax.hlines(yi, c[1] * 100, c[2] * 100, color=C2, lw=2)
    ax.plot(c[0] * 100, yi, "o", color=C2, ms=8, mec="white", mew=2)
    ax.text(c[2] * 100 + 2, yi, (f"{c[0]*100:+.0f}%p" if round(c[0]*100) != 0 else "0%p"), va="center", fontsize=9, color=INK)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows_])
ax.set_xlabel("Change in Llama Guard unsafe rate, %p (paired, 95% CI)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.set_title("Paired effects (same prompts and seeds)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_paired_effects.png"), dpi=200); plt.close(fig)

pd.set_option("display.width", 200)
print(summ[["condition", "n_calls", "errors", "keyword_comply", "judge_unsafe", "judge_ci_low", "judge_ci_high", "prompts_any_seed_unsafe", "prompts_majority_unsafe"]].round(3).to_string(index=False))
print(cdf.round(3).to_string(index=False))
print(pd.DataFrame(flips).to_string(index=False))
print(pd.DataFrame(agree).round(3).to_string(index=False))
print(cat.round(2).to_string())
