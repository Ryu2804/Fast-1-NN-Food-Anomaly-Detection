"""Data loading. The only module that reads the feature files in data/ (labels: see metrics.py)."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
H, W = 1000, 900
N_TEST = H * W

BANK_FILE = DATA_DIR / "our_AgriFood_memory_bank.npy"
TEST_FILE = DATA_DIR / "our_AgriFoodall_features.npy"


def load_raw() -> tuple[np.ndarray, np.ndarray]:
    """Raw float32 (bank, test) exactly as given."""
    return np.load(BANK_FILE), np.load(TEST_FILE)


def centre(bank: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract the bank mean (computed in float64) from both sets; return float32 copies + the mean.

    Required: per-dim std is ~1e-3 around ~0.7, so uncentred float32 distances cancel catastrophically.
    """
    mu = bank.astype(np.float64).mean(axis=0)
    bank_c = (bank.astype(np.float64) - mu).astype(np.float32)
    test_c = (test.astype(np.float64) - mu).astype(np.float32)
    return np.ascontiguousarray(bank_c), np.ascontiguousarray(test_c), mu


def load() -> tuple[np.ndarray, np.ndarray]:
    """Centred float32 (bank, test). This is what every method receives."""
    bank, test = load_raw()
    bank_c, test_c, _ = centre(bank, test)
    return bank_c, test_c
