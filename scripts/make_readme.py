"""Fills the results tables in README.md from results/*.json so the README can never drift from the data."""
import json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
S = json.loads((root / "results/leakage_summary.json").read_text())
P = json.loads((root / "results/probes.json").read_text())
R = json.loads((root / "results/reference.json").read_text())

def ci(g):
    lo, hi = g["ci95"]; return f"{g['mean']:+.3f} ({lo:+.3f} to {hi:+.3f}), {g['seeds_positive']}/{g['n_seeds']}"

rows = ["| Model | Random recording split | Split by person | Inflation per recording (95% CI, seeds >0) | Inflation per person (95% CI, seeds >0) | Cost gap (95% CI) |", "|---|---|---|---|---|---|"]
for m, e in S.items():
    rows.append(f"| {m} | {e['A_recording']['auroc_recording']:.3f} | {e['C_person']['auroc_recording']:.3f} | {ci(e['gap_auroc_recording'])} | {ci(e['gap_auroc_person'])} | "
                f"{e['gap_cost']['mean']:+.0f} ({e['gap_cost']['ci95'][0]:+.0f} to {e['gap_cost']['ci95'][1]:+.0f}) |")
leak = "\n".join(rows)
cost = "\n".join(["| Policy | Cost per person |", "|---|---|",
    f"| Refer everyone | {R['cost_flag_all']:,.0f} |", f"| Our four models (top 25%, person split) | {min(e['C_person']['cost'] for e in S.values()):,.0f} to {max(e['C_person']['cost'] for e in S.values()):,.0f} |",
    f"| Refer a random 25% | {R['cost_random_25pct']:,.0f} |", f"| Refer no one | {R['cost_flag_none']:,.0f} |"])
pa = P["audio_to_attribute"]
probe1 = "\n".join(["| Attribute | AUROC from audio alone (person-grouped 5-fold) |", "|---|---|"] + [f"| {k.replace('_',' ')} | {v['auroc']:.3f} |" for k, v in pa.items()])
m = P["metadata_vs_audio"]
def r(l, o): return f"| {l} | {o['auroc_person']:.3f} ({o['person_auroc_ci95'][0]:.3f} to {o['person_auroc_ci95'][1]:.3f}) |"
probe2 = "\n".join(["| Predictor, target | Per-person AUROC (95% CI, resampling people) |", "|---|---|",
    r("Metadata only, murmur", m["murmur"]["metadata_only"]), r("Audio only, murmur", m["murmur"]["audio_only"]), r("Audio + metadata, murmur", m["murmur"]["audio_plus_metadata"]),
    r("Metadata only, outcome", m["outcome"]["metadata_only"]), r("Audio only, outcome", m["outcome"]["audio_only"]), r("Audio + metadata, outcome", m["outcome"]["audio_plus_metadata"])])
t = (root / "README.template.md").read_text()
for k, v in {"{{LEAK}}": leak, "{{COST}}": cost, "{{PROBE1}}": probe1, "{{PROBE2}}": probe2}.items():
    t = t.replace(k, v)
(root / "README.md").write_text(t)
print("README.md written")
