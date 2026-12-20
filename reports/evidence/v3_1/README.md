# v3.1 evidence (re-runs of 2026-12-08, added 2026-12-20)

- **Runs:** GPU Mode A re-runs of `curve_lead_brake`, all with the original V3 script of this repository
  (`code_commit` `7a122a3+dirty`):
  - `b_lite`: 50 km/h, N = 10
  - `b_lite30`: 30 km/h, N = 5
  - GPU proxy injections of detection age and update rate: `c1_d30` / `c1_d60` / `c1_d90`, `c2_k566`,
    `c3a_d60_k566`, `c3b_d90_k566`
- **Files:** 41 per-run JSONs and 3 summary JSONs (`b_lite_summary.json`, `b_lite30_summary.json`, `c_summary.json`).
  - The summaries were written by `experiments/v3_1/analyze_blite.py` and `analyze_c.py` (bootstrap 10,000
    resamples, seed 0).
  - `experiments/v3_1/summarize.py` turns them into
    [`experiments/results/v3_1_summary.md`](../../../experiments/results/v3_1_summary.md).
- **Not included:** the per-tick logs and resource samples (about 40 MB). The analysis scripts need them, so they
  do not rerun from this repository alone; the summaries are the record.
- **Reading:**
  - The c* conditions are **GPU proxies of the remote path, not RNGD runs**.
  - Absolute min_gap values include a simulator sliding state (`docs/ros2_extension/INVESTIGATION.md` §4).
    They are relative comparisons inside this simulator, not real braking margins.
