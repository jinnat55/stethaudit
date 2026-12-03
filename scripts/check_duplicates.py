"""Looks for exact duplicate WAV files (MD5) and near-duplicates across different people (feature space).
Writes results/duplicates.json. Needs the dataset (scripts/download_data.sh)."""
import glob, hashlib, json, pathlib, sys
import numpy as np
root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from sklearn.neighbors import NearestNeighbors
from stethaudit.config import DATA_DIR
from stethaudit.dataset import build
_, df, _, fc = build()
groups = {}
for f in sorted(glob.glob(f"{DATA_DIR}/training_data/*.wav")):
    groups.setdefault(hashlib.md5(open(f, "rb").read()).hexdigest(), []).append(pathlib.Path(f).name)
exact = [v for v in groups.values() if len(v) > 1]
X = df[fc].to_numpy(float); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
dist, idx = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
person = df["person"].to_numpy(); cross = person != person[idx[:, 1]]
out = {"files": sum(len(v) for v in groups.values()), "exact_duplicate_groups": len(exact),
       "median_nearest_neighbour_distance": round(float(np.median(dist[:, 1])), 3),
       "near_duplicates_lt_0.5_across_people": int(((dist[:, 1] < 0.5) & cross).sum()),
       "note": "Standardised feature space; 0.5 is about a tenth of the median nearest-neighbour distance."}
(root / "results" / "duplicates.json").write_text(json.dumps(out, indent=2)); print(out)
