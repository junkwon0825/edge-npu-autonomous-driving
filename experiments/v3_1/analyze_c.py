"""Summarise v3.1 C1/C2/C3 vs the B-lite Mode A baseline (RE-RUN grade). usage: deck/.venv/Scripts/python.exe deck/analyze_c.py"""
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports" / "evidence" / "v3_1"
CONDS = [  # tag, label, target delay ms, target keep ratio
    ("b_lite", "기준 Mode A (주입 없음)", 0, 1.0), ("c1_d30", "C1 age +30 ms", 30, 1.0), ("c1_d60", "C1 age +60 ms", 60, 1.0),
    ("c1_d90", "C1 age +90 ms", 90, 1.0), ("c2_k566", "C2 갱신율 0.566", 0, 0.566),
    ("c3a_d60_k566", "C3a +60 ms & 0.566", 60, 0.566), ("c3b_d90_k566", "C3b +90 ms & 0.566", 90, 0.566)]


def load(tag):
    out = []
    for f in sorted(glob.glob(str(D / f"{tag}_r*.json")), key=lambda p: int(re.search(r"_r(\d+)\.json", p).group(1))):
        out.append(json.load(open(f))["runs"][0])
    return out


def boot_diff(a, b, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(a.mean() - b.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def seq_of(r, tag, i):
    cand = D / "logs" / f"{tag}_r{i}"
    cand = cand if cand.exists() else D / "logs" / f"r{i}"
    jl = next(cand.glob("*.jsonl"))
    seq, prev = [], None
    for l in open(jl, encoding="utf8"):
        a = json.loads(l)["aeb"]
        if a != prev:
            seq.append(a)
            prev = a
    return seq


base = [r["min_gap_m"] for r in load("b_lite")]
res = {"baseline_n": len(base), "conditions": {}}
for tag, label, dly, kr in CONDS:
    rs = load(tag)
    if not rs:
        continue
    g = [r["min_gap_m"] for r in rs]
    seqs = [seq_of(r, tag, i + 1) for i, r in enumerate(rs)]
    sh = [r.get("det_shaper") for r in rs]
    gate_age = [r["det_age_ms"] for r in rs]
    ent = {
        "label": label, "target_delay_ms": dly, "target_keep_ratio": kr, "n": len(rs), "min_gap_m": g,
        "mean": float(np.mean(g)), "sd": float(np.std(g, ddof=1)) if len(g) > 1 else None, "min": float(min(g)), "max": float(max(g)),
        "first_brake_t": [r["first_brake_t"] for r in rs], "onsets": [r["brake_onsets"] for r in rs],
        "collisions": sum(bool(r["collision"]) for r in rs), "transitions": ["→".join(s) for s in seqs],
        "det_used_n": [r["det_gate"]["n_new"] for r in rs], "dropped_frames": [r["dropped_frames"].get("det") for r in rs],
        "det_none_ticks": [r["det_gate"]["n_none"] for r in rs],
    }
    if sh[0]:  # delivered-age and delivery counts (manipulation check)
        ent["delivered_age_p50_ms"] = [s["age_delivered_ms"]["p50"] for s in sh]
        ent["delivered_age_p95_ms"] = [s["age_delivered_ms"]["p95"] for s in sh]
        ent["delivered_age_mean_ms"] = [s["age_delivered_ms"]["mean"] for s in sh]
        ent["n_delivered"] = [s["n_delivered"] for s in sh]
        ent["n_shaper_dropped"] = [s["n_dropped"] for s in sh]
        ent["keep_ratio_measured"] = [s["keep_ratio_measured"] for s in sh]
    else:
        ent["delivered_age_p50_ms"] = [a["p50"] for a in gate_age]
        ent["delivered_age_p95_ms"] = [a["p95"] for a in gate_age]
        ent["delivered_age_mean_ms"] = [a["mean"] for a in gate_age]
        ent["n_delivered"] = [r["det_gate"]["n_new"] for r in rs]
    if tag != "b_lite":
        diff, ci = boot_diff(g, base)
        ent["diff_vs_baseline_m"], ent["diff_boot95"] = diff, ci
        ent["ci_excludes_zero"] = not (ci[0] <= 0 <= ci[1])
    res["conditions"][tag] = ent
json.dump(res, open(D / "c_summary.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
for tag, e in res["conditions"].items():
    print(f"{e['label']:28s} n={e['n']:2d} mean={e['mean']:.2f} sd={e['sd'] and round(e['sd'], 2)} gaps={[round(x, 2) for x in e['min_gap_m']]}"
          f" diff={e.get('diff_vs_baseline_m') and round(e['diff_vs_baseline_m'], 2)} ci={e.get('diff_boot95') and [round(x, 2) for x in e['diff_boot95']]}"
          f" age_p95={[round(x) for x in e['delivered_age_p95_ms']]} deliv={e['n_delivered']} onsets={e['onsets']}")
