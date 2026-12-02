"""Metrics. The cost model is the 2022 PhysioNet Challenge clinical-outcome cost
(Reyna et al., PLOS Digit Health 2023, eqs 2-8), implemented from the paper and unit-tested.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score

C_ALGORITHM, C_TREATMENT, C_ERROR = 10.0, 10_000.0, 50_000.0


def f_expert(s: float, t: float) -> float:
    """Total expert-screening cost for s screenings out of t patient encounters."""
    if t <= 0:
        return 0.0
    x = s / t
    return (25 + 397 * x - 1718 * x**2 + 11296 * x**4) * t


def outcome_cost(tp: int, fp: int, fn: int, tn: int, per_patient: bool = True) -> float:
    n = tp + fp + fn + tn
    total = C_ALGORITHM * n + f_expert(tp + fp, n) + C_TREATMENT * tp + C_ERROR * fn
    return total / n if per_patient and n else total


def confusion(flag, abnormal):
    flag, abnormal = np.asarray(flag, bool), np.asarray(abnormal, bool)
    return (int((flag & abnormal).sum()), int((flag & ~abnormal).sum()),
            int((~flag & abnormal).sum()), int((~flag & ~abnormal).sum()))


def per_1000(tp: int, fp: int, fn: int, tn: int) -> dict:
    n = tp + fp + fn + tn
    return {"missed_abnormal_per_1000": 1000 * fn / n, "flagged_normal_per_1000": 1000 * fp / n}


def flag_top_fraction(scores, fraction: float):
    """Flag the highest-scoring `fraction` of cases: a fixed screening capacity, no tuned threshold."""
    scores = np.asarray(scores)
    k = max(1, int(round(fraction * len(scores))))
    flag = np.zeros(len(scores), bool)
    flag[np.argsort(-scores, kind="stable")[:k]] = True
    return flag


def person_level(scores, groups, labels):
    """Mean score per person; label taken from the first row (constant within person)."""
    import pandas as pd
    df = pd.DataFrame({"g": groups, "s": scores, "y": labels}).groupby("g").agg(s=("s", "mean"), y=("y", "first"))
    return df["s"].to_numpy(), df["y"].to_numpy()


def cluster_bootstrap_ci(values_by_group: dict, stat, rounds: int = 2000, seed: int = 0):
    """95% CI resampling whole persons (the independent unit), not recordings."""
    rng = np.random.default_rng(seed)
    keys = list(values_by_group)
    out = []
    for _ in range(rounds):
        pick = rng.choice(len(keys), len(keys))
        out.append(stat([values_by_group[keys[i]] for i in pick]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def safe_auroc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
