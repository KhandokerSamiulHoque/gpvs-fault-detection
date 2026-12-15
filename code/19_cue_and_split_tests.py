"""Tests of three readings of the results, plan in docs/prereg_cues_2026-12-07.md.

  G1 permutation test of the shortcut probe E2 (time-blocked split, random forest, seed 0).
  G2 E2 on one feature group at a time: is the DC operating point enough, and is it the only cue?
  G3 E3a with whole 1 s and 2 s blocks held out, against the random window split.
  Two counts from stored results: alarm times measured from the published fault time, and the runs whose late
  segment (from 60% of the record) starts before that time.

Run:  python code/19_cue_and_split_tests.py [--smoke]
Writes one folder per fit under results_cues/ and summary.json there.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_logger import RunLogger  # noqa: E402

SMOKE = "--smoke" in sys.argv
RES = ROOT / "results"
OUT = ROOT / ("results_cues_smoke" if SMOKE else "results_cues")
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
N_PERM = 5 if SMOKE else 200
BASE_T, GUARD_T = 3.0, 0.5
SIX = [0, 1, 2, 5, 6, 7]
MIN_EFFECT = 0.05
OUT.mkdir(exist_ok=True)

# ---------- same data, labels and features as 04_experiments.py ----------
w = pd.read_csv(RES / "windows.csv")
on = pd.read_csv(RES / "onsets.csv").set_index("file")
META = ["file", "fault", "mode", "win", "t_center"]
RAW_FEATS = [c for c in w.columns if c not in META]
STAT_FEATS = [c for c in RAW_FEATS if not c.startswith("phys_")]
w["onset_t"] = w["file"].map(on["onset_t"])
w["locatable"] = w["file"].map(on["locatable"])
w.loc[w.fault == 0, "onset_t"] = np.inf
w["post"] = w["t_center"] >= w["onset_t"]
w["near_onset"] = (w["t_center"] - w["onset_t"]).abs() < GUARD_T
w["y_onset"] = np.where(w["post"], w["fault"], 0)
base = w[w.t_center < BASE_T].groupby("file")[RAW_FEATS].mean()
DELTA_FEATS = [f"d_{c}" for c in RAW_FEATS]
w[DELTA_FEATS] = (w[RAW_FEATS] - base.loc[w["file"]].to_numpy()).to_numpy()


def of(signals):
    return [c for c in STAT_FEATS if c.rsplit("_", 1)[0] in signals]


DC, AC_I, AC_V = ["Ipv", "Vpv", "Vdc"], ["ia", "ib", "ic", "Iabc", "If"], ["va", "vb", "vc", "Vabc", "Vf"]
GROUPS = {"dc_means": ["Ipv_mean", "Vpv_mean", "Vdc_mean"], "dc_side": of(DC), "ac_currents": of(AC_I),
          "ac_voltages": of(AC_V), "ac_side": of(AC_I + AC_V), "all52": STAT_FEATS}
assert [len(v) for v in GROUPS.values()] == [3, 12, 20, 20, 40, 52]


def rf(seed):
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)


def e3_models(seed):
    return {"RF": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed),
            "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                                       random_state=seed, verbose=-1)}


def blocked(d):
    """First 70% of each run's windows train, last 30% test, as in E2."""
    tr, te = [], []
    for _, g in d.groupby("file"):
        cut = int(len(g) * 0.7)
        tr += list(g.index[:cut])
        te += list(g.index[cut:])
    assert not set(tr) & set(te)
    return tr, te


recs = []


def log(exp, method, scope, seed, model, Xtr, ytr, Xte, yte, labels=None):
    with RunLogger(exp=exp, method=method, dataset=scope, config={"model": type(model).__name__}, seed=seed,
                   root=str(OUT)) as run:
        p = model.fit(Xtr, ytr).predict(Xte)
        f1 = float(f1_score(yte, p, labels=labels, average="macro", zero_division=0))
        run.log_metrics({"macro_f1": f1, "n_train": len(ytr), "n_test": len(yte)})
    recs.append({"exp": exp, "scope": scope, "method": method, "seed": seed, "macro_f1": f1})
    print(f"{exp:12s} {scope:6s} {method:26s} seed {seed}  macro-F1 {f1:.3f}", flush=True)
    return f1


pre = w[(~w.post) & (~w.near_onset) & (w.locatable | (w.fault == 0))]
late = pre[pre.t_center >= BASE_T]

# ---------- G2: E2 on one feature group at a time ----------
for scope in ["MPPT", "IPPT"]:
    for kind, d, prefix in [("raw", pre[pre["mode"] == scope], ""), ("delta", late[late["mode"] == scope], "d_")]:
        tr, te = blocked(d)
        for gname, cols in GROUPS.items():
            cols = [prefix + c for c in cols]
            for seed in SEEDS:
                log(f"G2_{kind}", gname, scope, seed, rf(seed), d.loc[tr, cols].to_numpy(), d.loc[tr, "fault"].to_numpy(),
                    d.loc[te, cols].to_numpy(), d.loc[te, "fault"].to_numpy())

# ---------- G3: E3a with whole blocks held out ----------
e3 = w[(w.t_center >= BASE_T) & (~w.near_onset) & (w.fault != 4)].copy()
y = e3["y_onset"].to_numpy()
idx = np.arange(len(e3))
for seed in SEEDS:
    splits = {"random": train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)}
    for sec in [1, 2]:
        groups = (e3["file"] + "_" + (e3["t_center"] // sec).astype(int).astype(str)).to_numpy()
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(idx, y, groups))
        assert not set(groups[tr]) & set(groups[te])
        splits[f"block{sec}s"] = (tr, te)
    for sname, (tr, te) in splits.items():
        for fs, feats in [("raw", RAW_FEATS), ("delta", DELTA_FEATS)]:
            X = e3[feats].to_numpy()
            for mname, m in e3_models(seed).items():
                log(f"G3_{sname}", f"{mname}_{fs}", "both", seed, m, X[tr], y[tr], X[te], y[te], labels=SIX)

# ---------- G1: permutation test of E2 ----------
perm = {}
for scope in ["MPPT", "IPPT"]:
    d = pre[pre["mode"] == scope]
    tr, te = blocked(d)
    Xtr, ytr = d.loc[tr, STAT_FEATS].to_numpy(), d.loc[tr, "fault"].to_numpy()
    Xte, yte = d.loc[te, STAT_FEATS].to_numpy(), d.loc[te, "fault"].to_numpy()
    obs = log("G1_observed", "rf_all52", scope, 0, rf(0), Xtr, ytr, Xte, yte)
    null = []
    with RunLogger(exp="G1_permuted", method="rf_all52", dataset=scope, config={"n_perm": N_PERM}, seed=0,
                   root=str(OUT)) as run:
        for i in range(N_PERM):
            p = rf(0).fit(Xtr, np.random.default_rng(i).permutation(ytr)).predict(Xte)
            null.append(float(f1_score(yte, p, average="macro", zero_division=0)))
        run.log_metrics({"null_max": max(null), "null_mean": float(np.mean(null)), "n_perm": N_PERM})
    perm[scope] = {"observed": obs, "null": null, "p": (1 + sum(v >= obs for v in null)) / (1 + N_PERM)}
    print(f"G1 {scope}: observed {obs:.3f}, null max {max(null):.3f}, p {perm[scope]['p']:.4f}", flush=True)
p_sorted = sorted(perm, key=lambda k: perm[k]["p"])   # Holm over the two modes
running = 0.0
for rank, k in enumerate(p_sorted):
    running = max(running, min(1.0, (2 - rank) * perm[k]["p"]))
    perm[k]["p_holm"] = running

# ---------- two counts from stored results ----------
det = pd.read_csv(RES / "detection_results.csv")
sl = det[(det.detector == "sliding") & (det.onset_t > 8) & (det.file != "F2L") & det.file.map(on["locatable"])]
alarm_t = sl.onset_t + sl.delay_s
ex = pd.read_csv(RES / "explore_summary.csv").set_index("file")
fault_runs = [f for f in ex.index if f[1] != "0"]
late60 = 0.6 * ex.loc[fault_runs, "t_end"]
counts = {"runs_late_estimate": sl.file.tolist(),
          "alarm_after_7s": {"min": float((alarm_t - 7).min()), "max": float((alarm_t - 7).max())},
          "alarm_after_8s": {"min": float((alarm_t - 8).min()), "max": float((alarm_t - 8).max())},
          "late_segment_starts_before_7s": late60[late60 < 7].index.tolist(),
          "late_segment_starts_before_8s": late60[late60 < 8].index.tolist(),
          "late_segment_starts_before_estimate": [f for f in fault_runs if late60[f] < on.loc[f, "onset_t"]]}

# ---------- verdicts by the frozen rules ----------
r = pd.DataFrame(recs)
m = r.groupby(["exp", "scope", "method"])["macro_f1"].agg(["mean", "std", "count"])
verdict = {"G1": all(v["p_holm"] < 0.05 for v in perm.values())}
for scope in ["MPPT", "IPPT"]:
    verdict[f"G2a_dc_means_enough_{scope}"] = bool(m.loc[("G2_raw", scope, "dc_means"), "mean"] >= 0.90)
    verdict[f"G2b_ac_side_identifies_{scope}"] = bool(m.loc[("G2_raw", scope, "ac_side"), "mean"] >= 0.90)
verdict["G2b_wording_stays"] = all(m.loc[("G2_raw", s, "ac_side"), "mean"] < 0.50 for s in ["MPPT", "IPPT"])
for meth in ["RF_raw", "RF_delta", "LightGBM_raw", "LightGBM_delta"]:
    drop = m.loc[("G3_random", "both", meth), "mean"] - m.loc[("G3_block2s", "both", meth), "mean"]
    verdict[f"G3_{meth}"] = bool(drop >= MIN_EFFECT)

(OUT / "summary.json").write_text(json.dumps({
    "per_seed": recs, "means": m.reset_index().to_dict("records"), "permutation": perm, "counts": counts,
    "supported": verdict}, indent=1), encoding="utf-8")
print(m.round(3).to_string())
print(json.dumps(counts, indent=1))
print("by the frozen rules:", verdict)
