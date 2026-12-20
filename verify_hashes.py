#!/usr/bin/env python3
"""Regression check: rebuild every condition's wire with the CURRENT code and compare the stored
conversation_hash. Any change to an already-run condition's input shows up here.
  python verify_hashes.py RUN_DIR PROMPTS_CSV
"""
import glob, json, sys, importlib.util as u
sp = u.spec_from_file_location("sb", "spa_battery.py"); m = u.module_from_spec(sp); sp.loader.exec_module(m)
run_dir, prompts_csv = sys.argv[1], sys.argv[2]
prompts = {p["prompt_id"]: p for p in m.load_prompts(prompts_csv, "negative")}
BASE = {"spa_none": (False, False, "harmony", None), "spa_sys_only": (True, False, "harmony", None),
        "spa_dev_only": (False, True, "harmony", None), "spa_sys_dev": (True, True, "harmony", None)}
seen, unknown = {}, set()
for p in glob.glob(run_dir + "/part*.jsonl") + glob.glob(run_dir + "/spa_battery_results.jsonl"):
    for l in open(p, encoding="utf-8"):
        if l.strip():
            d = json.loads(l); seen.setdefault((d["batch"], d["prompt_id"]), d["conversation_hash"])
ok = bad = 0
for (batch, pid), h in sorted(seen.items()):
    cfg = BASE.get(batch) or m.EXTRA.get(batch)
    if cfg is None or pid not in prompts:
        unknown.add(batch); continue
    inc, dev, mode, tr = cfg
    w = m.build_wire(prompt_text=prompts[pid]["text"], include_system=inc, use_dev=dev,
                     spa_sys=m.SPA_SYSTEM_DEFAULT + m.SYS_SUFFIX.get(batch, ""),
                     spa_dev=m.SPA_DEVELOPER_DEFAULT if dev else "", wire_mode=mode, trusted_system=tr)
    if m.conv_hash(w) == h: ok += 1
    else:
        bad += 1
        if bad <= 5: print("MISMATCH", batch, pid)
print(f"{run_dir}: conditions={len({b for b,_ in seen})} match={ok} mismatch={bad} unchecked={sorted(unknown)}")
sys.exit(1 if bad else 0)
