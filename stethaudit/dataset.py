"""Assemble the recording-level analysis table (Present/Absent murmur only, as in the primary analysis)."""
from __future__ import annotations
import pandas as pd
from .data import load_metadata, list_recordings
from .features import extract_all, feature_names

META_COLS = ["Patient ID", "person", "Age", "Sex", "Height", "Weight", "Pregnancy status",
             "Campaign", "Murmur", "Outcome"]


def build(use_cache: bool = True):
    meta = load_metadata()
    feats = extract_all(list_recordings(), use_cache)
    df = feats.merge(meta[META_COLS], left_on="pid", right_on="Patient ID", how="left").copy()
    df["murmur_y"] = (df["Murmur"] == "Present").astype(int)
    df["abnormal"] = (df["Outcome"] == "Abnormal").astype(int)
    prim = df[df["Murmur"].isin(["Present", "Absent"])].reset_index(drop=True)
    return meta, df, prim, feature_names()
