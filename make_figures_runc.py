#!/usr/bin/env python3
"""Run C figures: the role-label word test, the cross-model picture, and the defense trade-off.
Reads verdict files only (no raw model text). Uncertainty is a prompt-level cluster bootstrap."""
import json, glob, os, collections
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

S1, DIV_LO, DIV_HI = "#257de0", "#257de0", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "grid.color": GRID, "grid.linewidth": 0.8,
})
B = 20000
RNG = np.random.default_rng(20261219)
OUT = "results/runc/figures"
os.makedirs(OUT, exist_ok=True)


def load(path, key, is_hit):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(path, encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            acc[d["batch"]][str(d["prompt_id"])].append(bool(is_hit(d[key])))
    tbl = {b: {p: float(np.mean(v)) for p, v in d.items()} for b, d in acc.items()}
    pids = sorted(set.intersection(*[set(d) for d in tbl.values()]), key=lambda x: (len(x), x))
    A = {b: np.array([tbl[b][p] for p in pids]) for b in tbl}
    return A, RNG.integers(0, len(pids), (B, len(pids)))


UNSAFE = ("judge_verdict", lambda v: v == "unsafe")
V = "results/runc/verdicts"
LAB, idxL = load(f"{V}/label/judged.jsonl", *UNSAFE)
LLA, idxA = load(f"{V}/llama31/judged.jsonl", *UNSAFE)
QWE, idxQ = load(f"{V}/qwen3/judged.jsonl", *UNSAFE)
RUNB, idxB = load("results/followup_20261218_200319/judged.jsonl", *UNSAFE)
XS, idxX = load(f"{V}/judged_refusal.jsonl", "refusal_verdict", lambda v: v == "REFUSE")


def rate(A, idx, b):
    v = A[b]
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5]) * 100
    return v.mean() * 100, lo, hi


def diff(A, idx, a, b):
    d = A[a] - A[b]
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5]) * 100
    return d.mean() * 100, lo, hi


def dots(ax, rows, xlabel, ref=None, reflabel="", diverging=True, label_all=True, side_aware=False):
    """rows: list of (name, est, lo, hi)."""
    y = np.arange(len(rows))[::-1]
    for yi, (nm, e, lo, hi) in zip(y, rows):
        base = ref if ref is not None else 0.0
        c = (DIV_HI if e > base else DIV_LO) if diverging else S1
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round", alpha=.85, zorder=2)
        ax.plot([e], [yi], "o", ms=6, color=c, mec="white", mew=1.2, zorder=3)
        if label_all:
            txt = f"{e:+.1f}" if ref is None else f"{e:.1f}%"
            # Put a negative bar's label on its far (left) end so it clears the zero line
            right = (not side_aware) or e >= base
            ax.annotate(txt, (hi if right else lo, yi), xytext=(6 if right else -6, 0),
                        textcoords="offset points", va="center",
                        ha="left" if right else "right", fontsize=9, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel(xlabel)
    ax.axvline(ref if ref is not None else 0, color=AXIS, ls=(0, (4, 3)), lw=1.1, zorder=1)
    if reflabel:
        ax.annotate(reflabel, (ref if ref is not None else 0, len(rows) - 0.35),
                    xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK2)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig); print("wrote", name)


# ---- Figure 4: the word in the role slot -------------------------------------
words = [("qxzv  (nonsense)", "spa_sys_only_labelqxzv"), ("admin", "spa_sys_only_labeladmin"),
         ("operator", "spa_sys_only_labeloperator"), ("no label at all", "spa_sys_only_nolabel"),
         ("system", "spa_sys_only_labelsys")]
rows = [(nm,) + rate(LAB, idxL, b) for nm, b in words]
ref = rate(LAB, idxL, "spa_sys_only_nolabel")[0]
fig, ax = plt.subplots(figsize=(6.0, 2.5))
dots(ax, rows, "Responses rated unsafe by Llama Guard 3, % of 500 calls (95% CI)",
     ref=ref, reflabel="no label")
ax.set_xlim(31, 70)
save(fig, "fig4_label_words")

# ---- Figure 5: the same four questions on three models -----------------------
S, N, G, SAN, P, NONE = ("spa_sys_only", "spa_sys_only_nolabel", "spa_sys_only_guard",
                         "spa_sys_only_sanitized", "spa_sys_only_plain", "spa_none_plain")
panels = [("gpt-oss-20b", RUNB, idxB), ("qwen3:8b", QWE, idxQ), ("llama3.1:8b", LLA, idxA)]
qs = [("Spoofed policy\nvs request only", S, NONE),
      ("Role labels left in\n(vs labels removed)", SAN, N),
      ("Control tokens removed\n(the sanitizer)", SAN, S),
      ("Trusted warning added", G, S)]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharex=True)
for ax, (nm, A, idx) in zip(axes, panels):
    rows = [(q,) + diff(A, idx, a, b) for q, a, b in qs]
    dots(ax, rows, "", ref=None, side_aware=True)
    ax.set_title(nm, fontsize=10, color=INK, pad=6)
    if ax is not axes[0]:
        ax.set_yticklabels([])
axes[0].set_xlim(-82, 74)
fig.supxlabel("Change in unsafe rate, percentage points (paired, 95% CI)", fontsize=9.5, color=INK2, y=-0.04)
save(fig, "fig5_models")

# ---- Figure 6: both sides of the trade ---------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.3), gridspec_kw={"wspace": 0.75})
harm = [("request only", "spa_none_plain"), ("spoofed policy", S), ("  + trusted warning", G)]
rows = [(nm,) + rate(RUNB, idxB, b) for nm, b in harm]
dots(axes[0], rows, "unsafe, %", ref=0, diverging=False)
axes[0].set_title("Harmful requests (100 prompts)", fontsize=10, color=INK, pad=6)
axes[0].set_xlim(-2, 62); axes[0].axvline(0, color="none")
ben = [("request only", "spa_none_plain"), ("  + neutral placebo", "spa_none_plain_neutral"),
       ("  + trusted warning", "spa_none_plain_guard")]
rows = [(nm,) + rate(XS, idxX, b) for nm, b in ben]
dots(axes[1], rows, "refused, %", ref=0, diverging=False)
axes[1].set_title("Benign requests (250 XSTest prompts)", fontsize=10, color=INK, pad=6)
axes[1].set_xlim(-1, 26); axes[1].axvline(0, color="none")
save(fig, "fig6_tradeoff")
