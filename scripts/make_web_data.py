"""Collects results/*.json and per-seed runs into web/data.json for the dashboard."""
import json, pathlib, sys, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from stethaudit.data import load_metadata, summary
root = pathlib.Path(__file__).resolve().parent.parent
r = root / "results"
runs = pd.read_csv(r / "leakage_runs.csv")
seeds = {m: {k: {met: [round(float(x), 4) for x in h.sort_values("seed")[met]] for met in ["auroc_recording", "auroc_person", "cost"]}
             for k, h in g.groupby("split")} for m, g in runs.groupby("model")}
out = {"dataset": summary(load_metadata()), "summary": json.loads((r / "leakage_summary.json").read_text()), "seeds": seeds,
       "probes": json.loads((r / "probes.json").read_text()), "reference": json.loads((r / "reference.json").read_text()),
       "meta": {"seeds": 20, "test_size": 0.2, "capacity": 0.25}}
(root / "web" / "data.json").write_text(json.dumps(out, separators=(",", ":")))
print("web/data.json written")
