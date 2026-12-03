import pandas as pd
from stethaudit.audit_split import audit, _TO_PERSON

def _linked_pair():
    inv = {}
    for pid, person in _TO_PERSON.items():
        inv.setdefault(person, []).append(pid)
    return next(v[:2] for v in inv.values() if len(v) > 1)

def test_clean_split():
    r = audit(pd.DataFrame({"patient_id": [1, 1, 2], "split": ["train", "train", "test"]}))
    assert r["patient_ids_on_both_sides"] == 0 and r["clean"]

def test_patient_overlap_detected():
    r = audit(pd.DataFrame({"patient_id": [2530, 2530], "split": ["train", "test"]}))
    assert r["patient_ids_on_both_sides"] == 1 and not r["clean"]

def test_hidden_person_leak_across_linked_ids():
    a, b = _linked_pair()
    r = audit(pd.DataFrame({"patient_id": [a, b], "split": ["train", "test"]}))
    assert r["patient_ids_on_both_sides"] == 0 and r["persons_on_both_sides"] == 1 and r["hidden_person_leaks"] == 1
