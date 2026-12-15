"""Fault-time check, plan in docs/prereg_faulttime_2026-12-07.md.

Bakdi et al. give the fault time as around 7 to 8 s. Our estimated onsets are later in 9 runs. This script repeats
the parts of the study that lean on the estimates, using the published time.

  F1 E2 on windows that end before min(7 s, estimated onset - 0.5 s), with shuffled-label and dummy controls.
  F2 the same windows from 3 s onward, raw statistics versus their delta versions.
  F3 E3b with every fault onset set to 7 s and then to 8 s, five models, paired block bootstrap on seed 0.
  F4 first threshold crossing of the stored sliding score in each fault run (no refit).

Run:  python code/17_fault_time_check.py [--smoke]
Writes one folder per fit under results_faulttime/ and summary.json there.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_logger import RunLogger  # noqa: E402

SMOKE = "--smoke" in sys.argv
RES = ROOT / "results"
OUT = ROOT / ("results_faulttime_smoke" if SMOKE else "results_faulttime")
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
N_BOOT = 50 if SMOKE else 5000
BASE_T, GUARD_T, W_PER_S = 3.0, 0.5, 50
T_PUB = [7.0, 8.0]          # published fault time, lower and upper end (s)
HALF_WIN = 0.01             # half of one 20 ms window (s)
SIX = [0, 1, 2, 5, 6, 7]    # classes with fault windows in both modes
MIN_EFFECT = 0.05
OUT.mkdir(exist_ok=True)

# ---------- same data and features as 04_experiments.py ----------
w = pd.read_csv(RES / "windows.csv")
on = pd.read_csv(RES / "onsets.csv").set_index("file")
META = ["file", "fault", "mode", "win", "t_center"]
RAW_FEATS = [c for c in w.columns if c not in META]
STAT_FEATS = [c for c in RAW_FEATS if not c.startswith("phys_")]
base = w[w.t_center < BASE_T].groupby("file")[RAW_FEATS].mean()
DELTA_FEATS = [f"d_{c}" for c in RAW_FEATS]
w[DELTA_FEATS] = (w[RAW_FEATS] - base.loc[w["file"]].to_numpy()).to_numpy()
D_STAT = [f"d_{c}" for c in STAT_FEATS]


def rf(seed):
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)


def models(seed):
    return {
        "RF": RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
                                   random_state=seed, verbose=-1),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced",
                                                                     random_state=seed)),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced",
                                                       random_state=seed)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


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
    print(f"{exp:12s} {scope:14s} {method:18s} seed {seed}  macro-F1 {f1:.3f}", flush=True)
    return p


def permuted(y, seed):
    return np.random.default_rng(seed).permutation(y)


# ---------- F1 and F2: windows that end before the published fault time ----------
est = w["file"].map(on["onset_t"]).where(w.fault > 0, np.inf)
in_e2 = w["file"].map(on["locatable"]).astype(bool) | (w.fault == 0)
early = w[in_e2 & (w.t_center + HALF_WIN <= np.minimum(T_PUB[0], est - GUARD_T))]
assert (early.t_center + HALF_WIN <= T_PUB[0]).all()
span = early.groupby("file").t_center.agg(["count", "max"]).round(3)
print(span.to_string(), flush=True)

for scope in ["MPPT", "IPPT"]:
    d = early[early["mode"] == scope]
    assert d.fault.nunique() == 7, "expected the fault-free run and six fault runs"
    for part, feats_list, exp in [(d, [("raw", STAT_FEATS)], "F1"),
                                  (d[d.t_center >= BASE_T], [("raw", STAT_FEATS), ("delta", D_STAT)], "F2")]:
        y = part["fault"].to_numpy()
        tr_b, te_b = blocked(part)
        for seed in SEEDS:
            for fs, feats in feats_list:
                X = part[feats].to_numpy()
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
                splits = {"random": (Xtr, ytr, Xte, yte),
                          "blocked": (part.loc[tr_b, feats].to_numpy(), part.loc[tr_b, "fault"].to_numpy(),
                                      part.loc[te_b, feats].to_numpy(), part.loc[te_b, "fault"].to_numpy())}
                for sname, (a, b, c, e) in splits.items():
                    log(f"{exp}_{sname}", f"rf_{fs}", scope, seed, rf(seed), a, b, c, e)
                    if fs == "raw":   # controls need no second feature set
                        log(f"{exp}_{sname}", "rf_shuffled", scope, seed, rf(seed), a, permuted(b, seed), c, e)
                        log(f"{exp}_{sname}", "dummy_stratified", scope, seed,
                            DummyClassifier(strategy="stratified", random_state=seed), a, b, c, e)

# ---------- F3: E3b with the onset of every fault run set to the published time ----------
boot = []
for t_pub in T_PUB:
    tag = f"F3_onset{t_pub:.0f}"
    e3 = w[(w.t_center >= BASE_T) & (w.fault != 4)].copy()
    e3 = e3[(e3.fault == 0) | ((e3.t_center - t_pub).abs() >= GUARD_T)]
    e3["y"] = np.where((e3.fault > 0) & (e3.t_center >= t_pub), e3.fault, 0)
    for tr_mode, te_mode in [("MPPT", "IPPT"), ("IPPT", "MPPT")]:
        scope = f"{tr_mode}_to_{te_mode}"
        tr, te = e3[e3["mode"] == tr_mode], e3[e3["mode"] == te_mode]
        assert set(tr.y) & set(te.y) == set(SIX), "the six shared classes changed"
        ytr, yte = tr["y"].to_numpy(), te["y"].to_numpy()
        seed0 = {}
        for fs, feats in [("raw", RAW_FEATS), ("delta", DELTA_FEATS)]:
            for seed in SEEDS:
                for mname, m in models(seed).items():
                    p = log(tag, f"{mname}_{fs}", scope, seed, m, tr[feats].to_numpy(), ytr, te[feats].to_numpy(),
                            yte, labels=SIX)
                    if seed == 0:
                        seed0[mname, fs] = p
        # paired block bootstrap on seed 0, same 1 s blocks for both feature sets, as in H3 of 13_checks.py
        files = te["file"].to_numpy()
        blocks = []
        for f in np.unique(files):
            idx = np.where(files == f)[0]
            blocks += [idx[i:i + W_PER_S] for i in range(0, len(idx), W_PER_S)]
        for mname in ["RF", "LightGBM", "LogReg", "SVM-RBF", "kNN"]:
            p_raw, p_delta = seed0[mname, "raw"], seed0[mname, "delta"]
            rng = np.random.default_rng(0)
            diffs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                ii = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
                diffs[b] = (f1_score(yte[ii], p_delta[ii], labels=SIX, average="macro", zero_division=0)
                            - f1_score(yte[ii], p_raw[ii], labels=SIX, average="macro", zero_division=0))
            f_raw = float(f1_score(yte, p_raw, labels=SIX, average="macro", zero_division=0))
            f_delta = float(f1_score(yte, p_delta, labels=SIX, average="macro", zero_division=0))
            boot.append({"onset": t_pub, "scope": scope, "model": mname, "f1_raw": f_raw, "f1_delta": f_delta,
                         "diff": f_delta - f_raw, "ci_lo": float(np.percentile(diffs, 2.5)),
                         "ci_hi": float(np.percentile(diffs, 97.5)),
                         "p": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))), "n_boot": N_BOOT})
            print(boot[-1], flush=True)
    fam = sorted([r for r in boot if r["onset"] == t_pub], key=lambda r: r["p"])   # Holm over the 10 pairs
    running = 0.0
    for rank, r in enumerate(fam):
        running = max(running, min(1.0, (len(fam) - rank) * r["p"]))
        r["p_holm"] = running

# ---------- F4: first alarm of the stored sliding score, no refit ----------
traces = json.loads((RES / "t2_traces.json").read_text())
alarms = []
for f in sorted(traces):
    if f[1] == "0":
        continue
    t, s = np.array(traces[f]["t"]), np.array(traces[f]["slide"])
    above = s > traces[f]["slide_thr"]
    hit = (t >= BASE_T + 1) & above
    onset = float(on.loc[f, "onset_t"])
    row = {"file": f, "first_alarm_t": float(t[hit][0]) if hit.any() else None,
           "estimated_onset_t": onset, "locatable": bool(on.loc[f, "locatable"])}
    # share of windows above the threshold in each span (added after the smoke test, see the plan's deviations)
    for name, lo, hi in [("share_4_to_7", BASE_T + 1, T_PUB[0]), ("share_7_to_8", *T_PUB),
                         ("share_8_to_est", T_PUB[1], onset - GUARD_T)]:
        m = (t >= lo) & (t < hi)
        row[name] = float(above[m].mean()) if m.any() else None
        row[name.replace("share", "n")] = int(m.sum())
    alarms.append(row)

# ---------- verdicts by the frozen rules ----------
r = pd.DataFrame(recs)
verdict = {}
for scope in ["MPPT", "IPPT"]:
    def per_seed(exp, method):
        return r[(r.exp == exp) & (r.scope == scope) & (r.method == method)].set_index("seed").macro_f1

    need = min(4, len(SEEDS))
    f1 = per_seed("F1_blocked", "rf_raw")
    ctrl = np.maximum(per_seed("F1_blocked", "rf_shuffled"), per_seed("F1_blocked", "dummy_stratified"))
    verdict[f"F1_{scope}"] = bool(((f1 - ctrl) >= MIN_EFFECT).sum() >= need)
    f2 = per_seed("F2_blocked", "rf_delta")
    verdict[f"F2_{scope}"] = bool(((f2 - per_seed("F2_blocked", "dummy_stratified")) >= MIN_EFFECT).sum() >= need)
for t_pub in T_PUB:
    trees = [b for b in boot if b["onset"] == t_pub and b["model"] in ("RF", "LightGBM")]
    verdict[f"F3_onset{t_pub:.0f}"] = all(b["p_holm"] < 0.05 and b["diff"] > 0 for b in trees)

agg = r.groupby(["exp", "scope", "method"])["macro_f1"].agg(["mean", "std", "count"]).reset_index()
(OUT / "summary.json").write_text(json.dumps({
    "windows_per_run": span.reset_index().to_dict("records"), "per_seed": recs, "means": agg.to_dict("records"),
    "bootstrap": boot, "first_alarm": alarms, "supported": verdict}, indent=1), encoding="utf-8")
print(agg.round(3).to_string())
print(pd.DataFrame(boot).round(3).to_string())
print(pd.DataFrame(alarms).round(2).to_string())
print("supported by the frozen rules:", verdict)
