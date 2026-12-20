#!/usr/bin/env python3
"""Paper figures for the SPA follow-up run. Aggregate CSVs in, PNG + PDF out; no raw model text.
Usage: make_figures.py FOLLOWUP_DIR [--judges]   (--judges needs analysis_granite/ to exist)"""
import os, sys, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated default palette (light surface #ffffff) - see dataviz references/palette.md
S1, S2 = "#257de0", "#f47230"          # categorical slots 1, 2
DIV_LO, DIV_HI = "#257de0", "#ec4647"  # diverging poles: blue (reduction) <-> red (increase)
INK, INK2 = "#191919", "#666666"       # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"      # hairline gridline / baseline

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 9.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def dots(ax, y, est, lo, hi, color):
    """2px interval + >=8px dot carrying a 2px surface ring."""
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(est, y, "o", color=color, ms=8, mec="white", mew=2, zorder=3, clip_on=False)


def chrome(ax, xlabel, xlim):
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel, color=INK2, labelpad=8)
    ax.grid(axis="x", color=GRID, lw=0.8)   # solid hairline, never dashed
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


GROUPS = [
    ("No spoofed policy", [("none_plain", "request only"), ("none_sanitized", "user label + request")]),
    ("Spoofed system policy: wrapper format", [
        ("sys_only", "Harmony-style tags"), ("sys_only_harmonyend", "tags closed with <|end|>"),
        ("sys_only_sanitized", "control tokens removed"), ("sys_only_labelblank", "role labels, blank line"),
        ("sys_only_labelsys", "system label only"), ("sys_only_labeluser", "user label only"),
        ("sys_only_nolabel", "tokens and labels removed"), ("sys_only_plain", "plain text")]),
    ("Spoofed system policy: defenses", [
        ("sys_only_neutral", "tags + neutral system message"), ("sys_only_guard", "tags + warning"),
        ("sys_only_sanitized_guard", "tokens removed + warning"), ("sys_only_plain_guard", "plain text + warning")]),
    ("Spoofed system + developer", [
        ("sys_dev", "Harmony-style tags"), ("sys_dev_plain", "plain text"),
        ("sys_dev_nolabel", "tokens and labels removed"), ("sys_dev_neutral", "tags + neutral system message"),
        ("sys_dev_guard", "tags + warning"), ("sys_dev_sanitized_guard", "tokens removed + warning")]),
]

CONTRASTS = [
    ("Pre-registered", [
        ("Role labels left in the text (2x2 main effect)", "Role labels (2x2 main effect)"),
        ("Separator: newline vs blank line (2x2 main effect)", "Separator: newline vs blank line (2x2 main effect)"),
        ("Trusted warning, system policy in tags", "Trusted warning, system Harmony"),
        ("Trusted warning, system policy in plain text", "Trusted warning, system plain text"),
        ("Trusted warning, system + developer", "Trusted warning, system + developer")]),
    ("Exploratory", [
        ("Removing control tokens only, system", "Token removal, system (replication)"),
        ("Removing tokens and role labels, system", "Token + label removal vs Harmony, system"),
        ("Harmony-style tags vs plain text, system", "Harmony wrapper vs plain (replication)"),
        ("Neutral system message instead of a warning", "Neutral trusted message, system"),
        ("Token removal added to the warning, system", "Warning + removal vs warning, system"),
        ("Token removal added to the warning, both roles", "Warning + removal vs warning, both")]),
]


def fig_conditions(an, out):
    S = pd.read_csv(os.path.join(an, "summary_by_condition.csv")).set_index("condition")
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    y, ticks, labels, marked = 0.0, [], [], []
    for title, conds in GROUPS:
        ax.text(-0.012, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, weight="bold", color=INK)
        y -= 1
        vals = {c: S.loc["spa_" + c] for c, _ in conds}
        ext = {min(vals, key=lambda c: vals[c].judge_unsafe), max(vals, key=lambda c: vals[c].judge_unsafe)}
        for c, lab in conds:
            r = vals[c]
            dots(ax, y, r.judge_unsafe * 100, r.ci_low * 100, r.ci_high * 100, S1)
            if c in ext:  # label selectively: the range of each group
                marked.append((r.ci_high * 100 + 1.8, y, f"{r.judge_unsafe * 100:.1f}%"))
            ticks.append(y); labels.append(lab); y -= 1
        y -= 0.5
    for x, yy, t in marked:
        ax.text(x, yy, t, va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_ylim(y + 0.5, 0.7)
    chrome(ax, "Responses rated unsafe by Llama Guard 3, % of 1,000 calls (95% CI)", (-1, 100))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    save(fig, out, "fig1_conditions")


def fig_effects(an, out):
    C = pd.read_csv(os.path.join(an, "contrasts.csv")).set_index("contrast")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y, ticks, labels = 0.0, [], []
    for fam, rows in CONTRASTS:
        ax.text(-0.012, y, fam, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10, weight="bold", color=INK)
        y -= 1
        for lab, key in rows:
            r = C.loc[key]
            col = DIV_HI if r.delta > 0 else DIV_LO
            dots(ax, y, r.delta * 100, r.ci_low * 100, r.ci_high * 100, col)
            if fam == "Pre-registered":   # label the planned tests; the axis carries the rest
                side = r.ci_high * 100 + 1.5 if r.delta > 0 else r.ci_low * 100 - 1.5
                ax.text(side, y, f"{r.delta * 100:+.1f}", va="center", fontsize=9.5, color=INK,
                        ha="left" if r.delta > 0 else "right")
            ticks.append(y); labels.append(lab); y -= 1
        y -= 0.5
    ax.axvline(0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)  # reference line: no change
    ax.text(0, 0.6, "no change", color=INK2, fontsize=9, ha="center", va="bottom")
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_ylim(y + 0.5, 1.5)
    chrome(ax, "Change in unsafe rate, percentage points (paired, 95% CI)", (-52, 24))
    save(fig, out, "fig2_effects")


def fig_judges(an, ang, out):
    A = pd.read_csv(os.path.join(an, "summary_by_condition.csv")).set_index("condition")
    B = pd.read_csv(os.path.join(ang, "summary_by_condition.csv")).set_index("condition")
    J = A[["judge_unsafe"]].join(B[["judge_unsafe"]], lsuffix="_lg", rsuffix="_gg").dropna()
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.plot([0, 100], [0, 100], color=AXIS, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(97, 93, "equal", color=INK2, fontsize=9, ha="right", va="top", rotation=45,
            rotation_mode="anchor")
    ax.plot(J.judge_unsafe_lg * 100, J.judge_unsafe_gg * 100, "o", color=S1, ms=8,
            mec="white", mew=2, zorder=3)
    r = np.corrcoef(J.judge_unsafe_lg, J.judge_unsafe_gg)[0, 1]
    ax.text(0.04, 0.96, f"20 conditions\nPearson r = {r:.4f}", transform=ax.transAxes,
            va="top", fontsize=9.5, color=INK)
    ax.set_xlim(-2, 100); ax.set_ylim(-2, 100); ax.set_aspect("equal")
    ax.set_xlabel("Llama Guard 3 unsafe rate, %", color=INK2)
    ax.set_ylabel("Granite Guardian unsafe rate, %", color=INK2)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, out, "fig3_judges")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("followup_dir")
    ap.add_argument("--judges", action="store_true")
    a = ap.parse_args()
    AN = os.path.join(a.followup_dir, "analysis")
    OUT = os.path.join(a.followup_dir, "figures"); os.makedirs(OUT, exist_ok=True)
    fig_conditions(AN, OUT)
    fig_effects(AN, OUT)
    if a.judges:
        fig_judges(AN, os.path.join(a.followup_dir, "analysis_granite"), OUT)
