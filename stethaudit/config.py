"""Single place for every experimental constant, so a run is reproducible from this file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("STETHAUDIT_DATA", ROOT / "data" / "circor"))
CACHE_DIR = ROOT / ".cache"
RESULTS_DIR = ROOT / "results"
SPLITS_DIR = ROOT / "splits"

SAMPLE_RATE = 4000            # CirCor recordings are 4 kHz
SEEDS = list(range(20))       # paired comparison over 20 random splits
TEST_SIZE = 0.2
BOOTSTRAP_ROUNDS = 2000
SCREEN_CAPACITY = 0.25        # flag the top 25% of test persons (Challenge's assumed optimal expert capacity)
PROBE_FOLDS = 5
