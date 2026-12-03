"""Writes stethaudit/circor_links.json (patient -> person) and web/scene.json (seed-0 splits for the 3D view)."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from stethaudit.data import load_metadata
from stethaudit.dataset import build
from stethaudit.splits import make_split, KINDS
root = pathlib.Path(__file__).resolve().parent.parent
meta, df, prim, _ = build()
p2p = {int(a): int(b) for a, b in zip(meta["Patient ID"], meta["person"])}
(root / "stethaudit" / "circor_links.json").write_text(json.dumps({"note": "Patient ID -> person (IDs linked via 'Additional ID', union-find). Derived from the public CirCor training_data.csv (ODC-By 1.0).", "patient_to_person": p2p}, separators=(",", ":")))
pids, persons = prim["pid"].to_numpy(), prim["person"].to_numpy()
order = {p: i for i, p in enumerate(sorted(set(persons)))}
sides = {k: [0] * len(prim) for k in KINDS}
for k in KINDS:
    tr, te = make_split(k, prim["murmur_y"], pids, persons, seed=0)
    for i in te: sides[k][i] = 1
rows = [[int(pids[i]), order[persons[i]], sides["A_recording"][i], sides["B_patient_id"][i], sides["C_person"][i]] for i in range(len(prim))]
linked = sorted({order[persons[i]] for i in range(len(prim)) if int((meta["person"] == persons[i]).sum()) > 1})
(root / "web" / "scene.json").write_text(json.dumps({"seed": 0, "cols": ["patient_id", "person", "A_test", "B_test", "C_test"], "rows": rows, "linked_persons": linked, "n_persons": len(order)}, separators=(",", ":")))
print(len(rows), "recordings,", len(order), "persons,", len(linked), "linked")
