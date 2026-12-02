"""The three splits whose disagreement *is* the audit.

A_recording  : random recordings           -> the same person can sit in train and test (leaky)
B_patient_id : grouped by Patient ID       -> still leaks 70 linked people across campaigns
C_person     : grouped by merged person    -> the honest split
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

KINDS = ("A_recording", "B_patient_id", "C_person")


def make_split(kind: str, y, pid, person, seed: int, test_size: float = 0.2):
    y = np.asarray(y)
    if kind == "A_recording":
        return next(StratifiedShuffleSplit(1, test_size=test_size, random_state=seed).split(np.zeros(len(y)), y))
    groups = np.asarray(pid if kind == "B_patient_id" else person)
    return next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(np.zeros(len(y)), y, groups))


def overlap(train_idx, test_idx, pid, person) -> dict:
    pid, person = np.asarray(pid), np.asarray(person)
    return {
        "patient_overlap": int(len(set(pid[train_idx]) & set(pid[test_idx]))),
        "person_overlap": int(len(set(person[train_idx]) & set(person[test_idx]))),
    }
