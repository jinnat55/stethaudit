"""Hand-crafted + pooled log-mel features. CPU-only, ~1 minute for all 3,163 recordings."""
from __future__ import annotations
import numpy as np, pandas as pd, librosa
from .config import CACHE_DIR, SAMPLE_RATE

BANDS = [(20, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1900)]
N_FFT, HOP, N_MELS = 512, 128, 40


def _one(path: str) -> np.ndarray:
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
    logmel = librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=N_MELS))
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=13)
    bands = [np.log(S[int(lo * N_FFT / sr): int(hi * N_FFT / sr) + 1].mean() + 1e-9) for lo, hi in BANDS]
    base = [rms.mean(), rms.std(), zcr.mean(), zcr.std(), cen.mean(), cen.std(), bw.mean(), roll.mean(), len(y) / sr]
    return np.array(base + list(mfcc.mean(1)) + list(mfcc.std(1)) + bands + list(logmel.mean(1)) + list(logmel.std(1)))


def feature_names() -> list[str]:
    base = ["rms_m", "rms_s", "zcr_m", "zcr_s", "cent_m", "cent_s", "bw_m", "roll_m", "dur_s"]
    return (base + [f"mfcc{i}_m" for i in range(13)] + [f"mfcc{i}_s" for i in range(13)]
            + [f"band_{lo}_{hi}" for lo, hi in BANDS] + [f"mel{i}_m" for i in range(N_MELS)] + [f"mel{i}_s" for i in range(N_MELS)])


def extract_all(recs: pd.DataFrame, use_cache: bool = True) -> pd.DataFrame:
    cache = CACHE_DIR / "features.csv"
    if use_cache and cache.exists():
        return pd.read_csv(cache)
    X = np.vstack([_one(p) for p in recs["path"]])
    out = pd.concat([recs[["pid", "site"]].reset_index(drop=True), pd.DataFrame(X, columns=feature_names())], axis=1)
    CACHE_DIR.mkdir(exist_ok=True)
    out.to_csv(cache, index=False)
    return out
