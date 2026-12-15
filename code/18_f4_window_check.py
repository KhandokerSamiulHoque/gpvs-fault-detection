"""Test of the F4L observation, plan in docs/prereg_f4_2026-12-07.md.

Is the share of sliding-detector alarms in F4L and F4M between 7 and 8 s larger than in fault-free 1 s spans?
Reads stored scores only. Nothing is refit.

Run:  python code/18_f4_window_check.py
Writes results_faulttime/f4_window_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
B = Path(__file__).resolve().parents[1]
RES, OUT = B / "results", B / "results_faulttime"
BASE_T, GUARD_T, HALF_WIN = 3.0, 0.5, 0.01
START, T_PUB, CAL = 4.0, 7.0, (4.0, 9.0)
PCTS = [99.0, 99.5, 99.9]
DET = ["Ipv_mean", "Vpv_mean", "Vdc_mean", "Iabc_mean", "Ipv_std", "Vdc_std",
       "ia_std", "ib_std", "ic_std", "phys_I_unbalance", "phys_Pdc", "phys_Vdc_ripple"]

traces = json.loads((RES / "t2_traces.json").read_text())
on = pd.read_csv(RES / "onsets.csv").set_index("file")
w = pd.read_csv(RES / "windows.csv")
T = {f: np.array(v["t"]) for f, v in traces.items()}
S = {f: np.array(v["slide"]) for f, v in traces.items()}
MODE = {f: "MPPT" if f.endswith("M") else "IPPT" for f in traces}

# thresholds and the fault-free median, from the fault-free run of each mode between 4 and 9 s
thr, f0_med = {}, {}
for mode, f0 in [("MPPT", "F0M"), ("IPPT", "F0L")]:
    cal = S[f0][(T[f0] >= CAL[0]) & (T[f0] < CAL[1])]
    thr[mode] = {p: float(np.percentile(cal, p)) for p in PCTS}
    f0_med[mode] = float(np.median(cal))
    assert abs(thr[mode][99.5] - traces[f0]["slide_thr"]) < 1e-3, "stored threshold not reproduced"


def stats(f, lo):
    """Alarm share at each threshold and the scaled median score, for the 1 s span of run f that starts at lo."""
    s = S[f][(T[f] >= lo) & (T[f] < lo + 1)]
    assert 49 <= len(s) <= 51, (f, lo, len(s))
    out = {f"share_{p}": float((s > thr[MODE[f]][p]).mean()) for p in PCTS}
    out["median_ratio"] = float(np.median(s) / f0_med[MODE[f]])
    return {"file": f, "start": lo, "n": len(s), **out}


def limit(f):
    if f[1] == "0":
        return T[f][-1] + HALF_WIN
    if f[1] == "4" or not on.loc[f, "locatable"]:
        return T_PUB
    return min(T_PUB, on.loc[f, "onset_t"] - GUARD_T)


ref = pd.DataFrame([stats(f, lo) for f in sorted(traces) for lo in np.arange(START, limit(f) - 1 + 1e-9)])
test = pd.DataFrame([stats(f, T_PUB) for f in ["F4L", "F4M"]])
obs = test.set_index("file")
KEYS = [f"share_{p}" for p in PCTS] + ["median_ratio"]
rows = []
for with_f2l in [False, True]:
    r = ref if with_f2l else ref[ref.file != "F2L"]
    for key in KEYS:
        p = {f: (1 + int((r[key] >= obs.loc[f, key]).sum())) / (1 + len(r)) for f in obs.index}
        order = sorted(p, key=p.get)                         # Holm over the two F4 runs
        holm, running = {}, 0.0
        for rank, f in enumerate(order):
            running = max(running, min(1.0, (len(order) - rank) * p[f]))
            holm[f] = running
        for f in p:
            rows.append({"reference_with_F2L": with_f2l, "statistic": key, "file": f,
                         "observed": float(obs.loc[f, key]), "reference_max": float(r[key].max()),
                         "n_reference": len(r), "p": p[f], "p_holm": holm[f]})
res = pd.DataFrame(rows)
prim = res[~res.reference_with_F2L].set_index(["statistic", "file"])
verdict = {}
for f in ["F4L", "F4M"]:
    verdict[f"P1_{f}"] = bool(prim.loc[("share_99.5", f), "p_holm"] < 0.05)
    verdict[f"P2_{f}"] = bool(all(prim.loc[(k, f), "p_holm"] < 0.05 for k in ["share_99.0", "share_99.9", "median_ratio"]))

# ---------- P3, descriptive ----------
desc = {}
for f in ["F4L", "F4M"]:
    dm = w[w["mode"] == MODE[f]]
    sd = dm[dm.t_center < BASE_T].groupby("file")[DET].std().median().to_numpy() + 1e-9
    g = dm[dm.file == f].reset_index(drop=True)
    X, t = g[DET].to_numpy(), g.t_center.to_numpy()
    idx = np.where((t >= T_PUB) & (t < T_PUB + 1))[0]
    z2 = np.array([((X[i] - X[i - 200:i - 50].mean(0)) / sd) ** 2 for i in idx]).mean(0)
    desc[f] = {
        "score_share_by_feature": dict(zip(DET, (z2 / z2.sum()).round(4).tolist())),
        "Ipv_mean_6_to_7": float(g.Ipv_mean[(t >= 6) & (t < 7)].mean()),
        "Ipv_mean_7_to_8": float(g.Ipv_mean[(t >= 7) & (t < 8)].mean()),
        "Pdc_6_to_7": float(g.phys_Pdc[(t >= 6) & (t < 7)].mean()),
        "Pdc_7_to_8": float(g.phys_Pdc[(t >= 7) & (t < 8)].mean()),
        "alarm_share_by_second": {f"{lo:.0f}": stats(f, lo)["share_99.5"]
                                  for lo in np.arange(START, T[f][-1] + HALF_WIN - 1 + 1e-9)},
    }

(OUT / "f4_window_check.json").write_text(json.dumps({
    "thresholds": {m: {str(k): v for k, v in d.items()} for m, d in thr.items()}, "test_spans": test.to_dict("records"),
    "reference_spans": ref.to_dict("records"), "tests": rows, "supported": verdict, "descriptive": desc}, indent=1),
    encoding="utf-8")
print(test.round(3).to_string())
print(ref.groupby("file")[KEYS].max().round(3).to_string())
print(res.round(4).to_string())
for f, d in desc.items():
    top = sorted(d["score_share_by_feature"].items(), key=lambda kv: -kv[1])[:4]
    print(f, "top features:", top)
    print(f, {k: round(v, 3) for k, v in d.items() if k[0] in "IP"})
    print(f, "alarm share by second:", {k: round(v, 2) for k, v in d["alarm_share_by_second"].items()})
print("supported by the frozen rules:", verdict)
