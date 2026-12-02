import numpy as np
from stethaudit.metrics import f_expert, outcome_cost, confusion, per_1000, flag_top_fraction, cluster_bootstrap_ci

def test_expert_cost_matches_paper_polynomial():
    # g(x) = 25 + 397x - 1718x^2 + 11296x^4 ; x=0.25 -> 61.0 ; x=0.5 -> 500.0 ; x=0 -> 25
    assert abs(f_expert(25, 100) / 100 - 61.0) < 1e-9
    assert abs(f_expert(50, 100) / 100 - 500.0) < 1e-9
    assert abs(f_expert(0, 100) / 100 - 25.0) < 1e-9

def test_outcome_cost_all_negative():
    # nobody flagged: 10n + expert(0,n) + 50000*FN  (expert(0,n)=25n by the polynomial)
    n, fn = 100, 50
    assert abs(outcome_cost(0, 0, fn, n - fn, per_patient=False) - (10 * n + 25 * n + 50_000 * fn)) < 1e-6

def test_outcome_cost_perfect_classifier():
    tp, tn = 50, 50
    expected = 10 * 100 + 500 * 100 + 10_000 * 50
    assert abs(outcome_cost(tp, 0, 0, tn, per_patient=False) - expected) < 1e-6
    assert abs(outcome_cost(tp, 0, 0, tn) - expected / 100) < 1e-9

def test_per_1000_units():
    tp, fp, fn, tn = confusion([1] * 160 + [0] * 840, [1] * 120 + [0] * 40 + [1] * 80 + [0] * 760)
    assert (tp, fp, fn, tn) == (120, 40, 80, 760)
    u = per_1000(tp, fp, fn, tn)
    assert u["missed_abnormal_per_1000"] == 80 and u["flagged_normal_per_1000"] == 40

def test_flag_top_fraction_is_capacity_limited():
    s = np.array([.9, .1, .8, .2, .7, .3, .6, .4])
    f = flag_top_fraction(s, 0.25)
    assert f.sum() == 2 and f[0] and f[2]

def test_cluster_bootstrap_resamples_groups():
    groups = {i: float(i) for i in range(50)}
    lo, hi = cluster_bootstrap_ci(groups, lambda v: float(np.mean(v)), rounds=500)
    assert lo < 24.5 < hi
