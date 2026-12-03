"""Audit your own train/test split of CirCor DigiScope for patient and person leakage.

Input: a CSV with a patient-id column and a split column (train/test, any casing; several rows per
patient are fine). Output: how many Patient IDs and how many *people* appear on both sides, and how
many leaks are hidden because one person was recorded under two IDs.

    python -m stethaudit.audit_split my_split.csv --id patient_id --split split --json report.json

Patient IDs that are not in the public CirCor training set are treated as their own person and
counted in `unknown_ids`; the person check is only as good as that link table.
"""
from __future__ import annotations
import argparse, json, pathlib
import pandas as pd

LINKS = json.loads((pathlib.Path(__file__).parent / "circor_links.json").read_text())
_TO_PERSON = {int(k): int(v) for k, v in LINKS["patient_to_person"].items()}
_TRAIN, _TEST = {"train", "training", "tr", "0"}, {"test", "testing", "te", "val", "valid", "validation", "1"}


def audit(df: pd.DataFrame, id_col: str = "patient_id", split_col: str = "split") -> dict:
    side = df[split_col].astype(str).str.strip().str.lower()
    d = pd.DataFrame({"pid": pd.to_numeric(df[id_col], errors="coerce"), "side": side}).dropna()
    d["pid"] = d["pid"].astype(int)
    d["side"] = d["side"].map(lambda s: "train" if s in _TRAIN else "test" if s in _TEST else None)
    d = d.dropna()
    d["person"] = d["pid"].map(lambda p: _TO_PERSON.get(p, p))
    both_ids = set(d[d.side == "train"].pid) & set(d[d.side == "test"].pid)
    both_people = set(d[d.side == "train"].person) & set(d[d.side == "test"].person)
    hidden = {p for p in both_people if not any(_TO_PERSON.get(i, i) == p and i in both_ids for i in d[d.person == p].pid.unique())}
    test = d[d.side == "test"]
    return {
        "rows": int(len(d)), "patient_ids": int(d.pid.nunique()), "persons": int(d.person.nunique()),
        "patient_ids_on_both_sides": len(both_ids), "persons_on_both_sides": len(both_people),
        "hidden_person_leaks": len(hidden),
        "test_rows_from_leaking_persons": int(test.person.isin(both_people).sum()),
        "test_rows": int(len(test)),
        "unknown_ids": int((~d.pid.isin(_TO_PERSON)).sum() and d[~d.pid.isin(_TO_PERSON)].pid.nunique()),
        "clean": len(both_people) == 0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv"); ap.add_argument("--id", default="patient_id"); ap.add_argument("--split", default="split")
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args(argv)
    r = audit(pd.read_csv(a.csv), a.id, a.split)
    print(json.dumps(r, indent=2))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(r, indent=2))
    return 0 if r["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
