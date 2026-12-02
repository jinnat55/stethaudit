"""CirCor DigiScope loading and *person-level* identity.

The public training set has 942 Patient IDs, but 70 people appear under two IDs (two collection
campaigns, linked by the 'Additional ID' column). Grouping on Patient ID alone therefore still leaks;
we merge linked IDs with union-find into a `person` key.
"""
from __future__ import annotations
import pandas as pd
from .config import DATA_DIR


def _person_ids(meta: pd.DataFrame) -> pd.Series:
    parent = {int(p): int(p) for p in meta["Patient ID"]}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pid, extra in zip(meta["Patient ID"], meta["Additional ID"]):
        if pd.notna(extra) and int(extra) in parent:
            parent[find(int(extra))] = find(int(pid))
    return meta["Patient ID"].map(lambda p: find(int(p)))


def load_metadata(data_dir=DATA_DIR) -> pd.DataFrame:
    meta = pd.read_csv(f"{data_dir}/training_data.csv")
    meta["person"] = _person_ids(meta)
    return meta


def list_recordings(data_dir=DATA_DIR) -> pd.DataFrame:
    rows = []
    for wav in sorted((data_dir / "training_data").glob("*.wav")):
        pid, site = wav.stem.split("_")[:2]
        rows.append({"pid": int(pid), "site": site, "path": str(wav)})
    return pd.DataFrame(rows)


def summary(meta: pd.DataFrame) -> dict:
    return {
        "patient_ids": int(meta["Patient ID"].nunique()),
        "persons": int(meta["person"].nunique()),
        "linked_persons": int(meta["Patient ID"].nunique() - meta["person"].nunique()),
        "murmur": meta["Murmur"].value_counts().to_dict(),
        "outcome": meta["Outcome"].value_counts().to_dict(),
        "campaign": meta["Campaign"].value_counts().to_dict(),
        "pregnant": int(meta["Pregnancy status"].sum()),
        "age_missing": int(meta["Age"].isna().sum()),
    }
