"""Aggregate B-lite repeats (RE-RUN grade). usage: deck/.venv/Scripts/python.exe deck/analyze_blite.py <tag> <out_prefix>
Reads reports/evidence/v3_1/<tag>_r*.json, per-tick logs, resource csv. Bootstrap: 10,000 resamples, seed 0."""
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports" / "evidence" / "v3_1"
tag = sys.argv[1] if len(sys.argv) > 1 else "b_lite"
pre = sys.argv[2] if len(sys.argv) > 2 else "b_lite"


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def runs():
    for f in sorted(glob.glob(str(D / f"{tag}_r*.json")), key=lambda p: int(re.search(r"_r(\d+)\.json", p).group(1))):
        yield int(re.search(r"_r(\d+)\.json", f).group(1)), json.load(open(f))["runs"][0]


rows = []
for i, r in runs():
    logdir = D / "logs" / (f"{tag}_r{i}" if (D / "logs" / f"{tag}_r{i}").exists() else f"r{i}")
    jl = next(logdir.glob("*.jsonl"))
    tk = [json.loads(l) for l in open(jl, encoding="utf8")]
    seq, prev = [], None
    for t in tk:
        if t["aeb"] != prev:
            seq.append(t["aeb"])
            prev = t["aeb"]
    res = D / "resource" / f"{tag}_r{i}.csv"
    free = gpu = None
    if res.exists():
        rr = list(csv.DictReader(open(res)))
        free = min(float(x["free_ram_gb"]) for x in rr)
        g = [float(x["gpu_util_pct"]) for x in rr if x["gpu_util_pct"] != ""]
        gpu = float(np.mean(g)) if g else None
    rows.append({
        "rep": i, "min_gap_m": r["min_gap_m"], "first_brake_t": r["first_brake_t"], "onsets": r["brake_onsets"],
        "transitions": "→".join(seq), "n_transitions": len(seq), "det_age_p50_ms": r["det_age_ms"]["p50"],
        "det_age_p95_ms": r["det_age_ms"]["p95"], "det_age_mean_ms": r["det_age_ms"]["mean"],
        "dropped_det_frames": r["dropped_frames"].get("det"), "det_n_used": r["det_gate"]["n_new"],
        "det_n_none_ticks": r["det_gate"]["n_none"], "stopped": r["stopped"], "collision": r["collision"],
        "free_ram_gb_min": free if free is not None else r["memory_before"]["free_gb"], "gpu_util_mean_pct": gpu,
        "wall_s": r["wall_s"], "code_commit": r["code_commit"],
    })
g = np.array([x["min_gap_m"] for x in rows])
s = {"tag": tag, "n": len(rows), "min_gap_mean": float(g.mean()), "min_gap_sd": float(g.std(ddof=1)) if len(g) > 1 else None,
     "min_gap_min": float(g.min()), "min_gap_max": float(g.max()), "min_gap_median": float(np.median(g)),
     "min_gap_boot95_mean": boot_ci(g), "cv": float(g.std(ddof=1) / g.mean()) if len(g) > 1 else None}
for k in (1, 2):
    sel = [x["min_gap_m"] for x in rows if (x["onsets"] == k if k == 1 else x["onsets"] >= 2)]
    s[f"onset_{'1' if k == 1 else '2plus'}"] = {"n": len(sel), "mean": float(np.mean(sel)) if sel else None,
                                                 "values": sel}
dr = np.array([x["dropped_det_frames"] for x in rows], float)
s["corr_dropped_vs_min_gap"] = float(np.corrcoef(dr, g)[0, 1]) if dr.std() > 0 and len(g) > 2 else None
s["rows"] = rows
json.dump(s, open(D / f"{pre}_summary.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in s.items() if k != "rows"}, ensure_ascii=False, indent=1))
for x in rows:
    print(x["rep"], round(x["min_gap_m"], 2), x["first_brake_t"], x["onsets"], x["transitions"], round(x["det_age_p95_ms"]),
          x["dropped_det_frames"], x["det_n_none_ticks"], x["free_ram_gb_min"], x["gpu_util_mean_pct"])
