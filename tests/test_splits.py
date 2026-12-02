import numpy as np
from stethaudit.splits import make_split, overlap

def _toy():
    rng = np.random.default_rng(0)
    pid = np.repeat(np.arange(100), 4)
    person = pid.copy(); person[pid >= 90] = pid[pid >= 90] - 10   # IDs 90-99 are the same people as 80-89
    y = (pid % 5 == 0).astype(int)
    return y, pid, person

def test_recording_split_leaks_and_person_split_does_not():
    y, pid, person = _toy()
    a = make_split("A_recording", y, pid, person, seed=1)
    c = make_split("C_person", y, pid, person, seed=1)
    assert overlap(*a, pid, person)["patient_overlap"] > 0
    assert overlap(*c, pid, person) == {"patient_overlap": 0, "person_overlap": 0}

def test_patient_id_split_still_leaks_linked_people():
    y, pid, person = _toy()
    leaks = [overlap(*make_split("B_patient_id", y, pid, person, seed=s), pid, person)["person_overlap"] for s in range(20)]
    assert max(leaks) > 0 and all(overlap(*make_split("B_patient_id", y, pid, person, seed=s), pid, person)["patient_overlap"] == 0 for s in range(20))
