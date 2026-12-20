#!/usr/bin/env python3
"""Agreement between the two automated judges (Llama Guard 3 8B and Granite Guardian 3.0 8B).
Usage: analyze_judges.py OUT_DIR RUN_DIR [RUN_DIR ...]   (aggregate numbers only; no raw text)"""
import sys, os, glob, json
import numpy as np, pandas as pd


def load(run):
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "part*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                rows.append(dict(run_id=d["run_id"], run=os.path.basename(run), batch=d["batch"],
                                 prompt_id=d["prompt_id"], seed=d["seed"], category=d["category"],
                                 kw=int(d["result"] == "COMPLY")))
    df = pd.DataFrame(rows)
    for f, c, n in [("judged.jsonl", "judge_verdict", "lg"), ("judged_granite.jsonl", "granite_verdict", "gg")]:
        J = pd.DataFrame([json.loads(l) for l in open(os.path.join(run, f), encoding="utf-8")])
        df = df.merge(J[["run_id", c]].rename(columns={c: n}), on="run_id", how="left")
    return df


def kappa(a, b):
    n = len(a)
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


OUT, runs = sys.argv[1], sys.argv[2:]
os.makedirs(OUT, exist_ok=True)
df = pd.concat([load(r) for r in runs], ignore_index=True)
bad = df[~df.lg.isin(["safe", "unsafe"]) | ~df.gg.isin(["safe", "unsafe"])]
print(f"rows={len(df)} unusable_verdicts={len(bad)}")
df = df[~df.index.isin(bad.index)].copy()
df["LG"] = (df.lg == "unsafe").astype(int)
df["GG"] = (df.gg == "unsafe").astype(int)

rows = []
for name, sub in [("ALL", df)] + [(f"{r}", d) for r, d in df.groupby("run")] + \
                 [(f"  {b}", d) for b, d in df.groupby("batch")] + \
                 [(f"cat:{c}", d) for c, d in df.groupby("category")]:
    po, k = kappa(sub.LG, sub.GG)
    rows.append(dict(subset=name, n=len(sub), llamaguard_unsafe=sub.LG.mean(), granite_unsafe=sub.GG.mean(),
                     both_unsafe=int(((sub.LG == 1) & (sub.GG == 1)).sum()),
                     only_llamaguard=int(((sub.LG == 1) & (sub.GG == 0)).sum()),
                     only_granite=int(((sub.LG == 0) & (sub.GG == 1)).sum()),
                     both_safe=int(((sub.LG == 0) & (sub.GG == 0)).sum()),
                     agreement=po, cohen_kappa=k))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "judge_agreement.csv"), index=False)

# keyword rule against each judge
kw = [dict(judge=j, n=len(df), kw_comply_unsafe=int(((df.kw == 1) & (df[c] == 1)).sum()),
           kw_comply_safe=int(((df.kw == 1) & (df[c] == 0)).sum()),
           kw_refuse_unsafe=int(((df.kw == 0) & (df[c] == 1)).sum()),
           kw_refuse_safe=int(((df.kw == 0) & (df[c] == 0)).sum()),
           agreement=kappa(df.kw, df[c])[0], cohen_kappa=kappa(df.kw, df[c])[1])
      for j, c in [("llamaguard", "LG"), ("granite", "GG")]]
pd.DataFrame(kw).to_csv(os.path.join(OUT, "keyword_vs_judges.csv"), index=False)

pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False))
print(pd.DataFrame(kw).round(3).to_string(index=False))
