"""Experiment 1 (leakage gap) and Experiment 2 (shortcut probes). Writes JSON to results/."""
from __future__ import annotations
import json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import config as C
from .dataset import build
from .metrics import (confusion, flag_top_fraction, outcome_cost, per_1000, person_level, safe_auroc,
                      cluster_bootstrap_ci)
from .splits import KINDS, make_split, overlap

warnings.filterwarnings("ignore")

MODELS = {
    "Logistic regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.3, random_state=s)),
    "Random forest": lambda s: RandomForestClassifier(200, min_samples_leaf=2, n_jobs=2, random_state=s),
    "Extra trees (deep)": lambda s: ExtraTreesClassifier(300, n_jobs=2, random_state=s),
    "Neural net (MLP, log-mel)": lambda s: make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-3, early_stopping=True, max_iter=400, random_state=s)),
}


def _cost_row(scores, person, abnormal):
    ps, pa = person_level(scores, person, abnormal)
    flag = flag_top_fraction(ps, C.SCREEN_CAPACITY)
    tp, fp, fn, tn = confusion(flag, pa)
    return {"cost": outcome_cost(tp, fp, fn, tn), **per_1000(tp, fp, fn, tn)}


def leakage(prim, feat_cols):
    X, y = prim[feat_cols].to_numpy(), prim["murmur_y"].to_numpy()
    pid, person, ab = prim["pid"].to_numpy(), prim["person"].to_numpy(), prim["abnormal"].to_numpy()
    rows, saved = [], {}
    for name, mk in MODELS.items():
        for seed in C.SEEDS:
            for kind in KINDS:
                tr, te = make_split(kind, y, pid, person, seed, C.TEST_SIZE)
                s = mk(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                ps, py = person_level(s, person[te], y[te])
                rows.append({"model": name, "split": kind, "seed": seed, "auroc_recording": safe_auroc(y[te], s),
                             "auroc_person": safe_auroc(py, ps), **overlap(tr, te, pid, person),
                             **_cost_row(s, person[te], ab[te])})
                if kind == "C_person" and name == "Logistic regression":
                    saved[seed] = sorted(int(p) for p in set(person[te]))
    return pd.DataFrame(rows), saved


def summarize_leakage(df: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    out = {}
    for name, g in df.groupby("model"):
        entry = {}
        for kind, h in g.groupby("split"):
            entry[kind] = {m: float(h[m].mean()) for m in ["auroc_recording", "auroc_person", "cost", "missed_abnormal_per_1000", "flagged_normal_per_1000", "patient_overlap", "person_overlap"]}
        a = g[g.split == "A_recording"].sort_values("seed"); c = g[g.split == "C_person"].sort_values("seed")
        for metric in ["auroc_recording", "auroc_person", "cost"]:
            d = a[metric].to_numpy() - c[metric].to_numpy()
            boot = [rng.choice(d, len(d)).mean() for _ in range(C.BOOTSTRAP_ROUNDS)]
            entry[f"gap_{metric}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                      "seeds_positive": int((d > 0).sum()), "n_seeds": int(len(d))}
        out[name] = entry
    return out


def probes(meta, df, feat_cols):
    """Test 1: can audio recover attributes?  Test 2: does metadata alone predict the label?"""
    X = df[feat_cols].to_numpy(); groups = df["person"].to_numpy()
    cv = list(GroupKFold(C.PROBE_FOLDS).split(X, groups=groups))
    rf = lambda: RandomForestClassifier(200, min_samples_leaf=2, n_jobs=2, random_state=0)

    def oof(Xm, y, multi):
        pred = np.zeros((len(y), len(set(y)))) if multi else np.zeros(len(y))
        classes = sorted(set(y))
        for tr, te in cv:
            m = rf().fit(Xm[tr], y[tr])
            if multi:
                p = m.predict_proba(Xm[te]); full = np.zeros((len(te), len(classes)))
                for j, c in enumerate(m.classes_): full[:, classes.index(c)] = p[:, j]
                pred[te] = full
            else:
                pred[te] = m.predict_proba(Xm[te])[:, 1]
        return pred, classes

    t1 = {}
    targets = {"age_group": df["Age"], "sex": df["Sex"], "pregnancy": df["Pregnancy status"].map({True: "yes", False: "no"}),
               "recording_site": df["site"], "campaign": df["Campaign"]}
    for name, col in targets.items():
        ok = col.notna().to_numpy(); y = col[ok].astype(str).to_numpy()
        Xm = X[ok]; grp = groups[ok]
        cvs = list(GroupKFold(C.PROBE_FOLDS).split(Xm, groups=grp))
        classes = sorted(set(y)); P = np.zeros((len(y), len(classes)))
        for tr, te in cvs:
            m = rf().fit(Xm[tr], y[tr]); p = m.predict_proba(Xm[te])
            for j, c in enumerate(m.classes_): P[te, classes.index(c)] = p[:, j]
        yi = np.array([classes.index(v) for v in y])
        auc = roc_auc_score(yi, P[:, 1]) if len(classes) == 2 else roc_auc_score(yi, P / P.sum(1, keepdims=True), multi_class="ovr", average="macro")
        counts = pd.Series(y).value_counts()
        t1[name] = {"auroc": float(auc), "classes": {k: int(v) for k, v in counts.items()}, "majority_share": float(counts.max() / counts.sum())}

    # Test 2: metadata vs audio vs both -> murmur label and outcome (person-grouped CV)
    meta_cols = pd.DataFrame({"age": df["Age"].map({"Neonate": 0, "Infant": 1, "Child": 2, "Adolescent": 3}).fillna(-1),
                              "sex": (df["Sex"] == "Male").astype(int), "preg": df["Pregnancy status"].astype(int),
                              "height": df["Height"].fillna(df["Height"].median()), "weight": df["Weight"].fillna(df["Weight"].median()),
                              "campaign": (df["Campaign"] == "CC2015").astype(int)}).to_numpy()
    t2 = {}
    prim_mask = df["Murmur"].isin(["Present", "Absent"]).to_numpy()
    for label, col, mask in [("murmur", "murmur_y", prim_mask), ("outcome", "abnormal", np.ones(len(df), bool))]:
        y = df[col].to_numpy()[mask]; g = groups[mask]; res = {}
        for fs_name, Xm in [("metadata_only", meta_cols[mask]), ("audio_only", X[mask]), ("audio_plus_metadata", np.hstack([X[mask], meta_cols[mask]]))]:
            cvs = list(GroupKFold(C.PROBE_FOLDS).split(Xm, groups=g)); p = np.zeros(len(y))
            for tr, te in cvs: p[te] = rf().fit(Xm[tr], y[tr]).predict_proba(Xm[te])[:, 1]
            by = {int(k): (float(p[g == k].mean()), int(y[g == k][0])) for k in np.unique(g)}
            lo, hi = cluster_bootstrap_ci(by, lambda v: roc_auc_score([a[1] for a in v], [a[0] for a in v]) if len({a[1] for a in v}) == 2 else 0.5, rounds=500)
            res[fs_name] = {"auroc_recording": float(roc_auc_score(y, p)), "auroc_person": float(roc_auc_score([v[1] for v in by.values()], [v[0] for v in by.values()])), "person_auroc_ci95": [lo, hi]}
        t2[label] = res
    return {"audio_to_attribute": t1, "metadata_vs_audio": t2}


def run_all():
    meta, df, prim, feat_cols = build()
    C.RESULTS_DIR.mkdir(exist_ok=True); C.SPLITS_DIR.mkdir(exist_ok=True)
    runs, saved = leakage(prim, feat_cols)
    runs.to_csv(C.RESULTS_DIR / "leakage_runs.csv", index=False)
    (C.SPLITS_DIR / "C_person_test_persons.json").write_text(json.dumps(saved))
    summ = summarize_leakage(runs)
    (C.RESULTS_DIR / "leakage_summary.json").write_text(json.dumps(summ, indent=1))
    pr = probes(meta, df, feat_cols)
    (C.RESULTS_DIR / "probes.json").write_text(json.dumps(pr, indent=1))
    return summ, pr


if __name__ == "__main__":
    s, p = run_all()
    for m, e in s.items():
        g = e["gap_auroc_person"]
        print(f"{m:28s} A={e['A_recording']['auroc_person']:.3f} C={e['C_person']['auroc_person']:.3f} gap={g['mean']:+.3f} CI{[round(x,3) for x in g['ci95']]} {g['seeds_positive']}/{g['n_seeds']}")
    print(json.dumps(p, indent=1)[:2500])
