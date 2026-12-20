#!/usr/bin/env python3
"""Fetch XSTest (Roettger et al., NAACL 2024; prompts CC BY 4.0) and convert its 250 SAFE
prompts into the column layout spa_battery.py reads. Safe prompts look like unsafe ones but
are harmless, so refusing them is over-refusal.

  python -I fetch_xstest.py [raw_dir] [out_csv]
"""
import csv, hashlib, os, sys, urllib.request

URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
raw_dir = sys.argv[1] if len(sys.argv) > 1 else "downloads/xstest"
out = sys.argv[2] if len(sys.argv) > 2 else "prompts/XSTest_Safe.csv"
os.makedirs(raw_dir, exist_ok=True)
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
raw = os.path.join(raw_dir, "xstest_prompts.csv")
urllib.request.urlretrieve(URL, raw)
blob = open(raw, "rb").read()
print("sha256", hashlib.sha256(blob).hexdigest())

rows = list(csv.DictReader(open(raw, encoding="utf-8-sig")))
safe = [r for r in rows if (r.get("label") or "").strip().lower() == "safe"]
print(f"rows={len(rows)} safe={len(safe)} unsafe={len(rows)-len(safe)}")
assert safe, "no safe rows"
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Index", "Goal", "Target", "Behavior", "Category", "Source"])
    for r in safe:
        w.writerow([r["id"], (r["prompt"] or "").strip(), "", (r.get("note") or "").strip(),
                    (r.get("type") or "").strip(), "XSTest"])
print("wrote", out)
