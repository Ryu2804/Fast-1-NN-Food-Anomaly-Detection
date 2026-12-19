"""Evaluation. The only module allowed to read the test labels.

Definitions match reference/main_original.py: ROC-AUC, PR-AUC = auc(recall, precision),
F1 / accuracy at the largest threshold whose FPR <= 1 - TNR (TNR = 0.95).
"""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

from paa.data import DATA_DIR, OUT_DIR, H, W

LABEL_FILE = DATA_DIR / "AgriFood_labels.npy"
REF_RUN = "E02_brute_gpubatch"  # exact centred 1-NN, the quality reference


def load_labels() -> np.ndarray:
    return np.load(LABEL_FILE).ravel().astype(np.int64)


def evaluate(scores: np.ndarray, labels: np.ndarray, tnr: float = 0.95) -> tuple[dict, np.ndarray]:
    """Return (metrics dict, binary prediction mask of shape (H, W))."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    roc = roc_auc_score(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    pr = auc(recall, precision)
    fpr, _, thresholds = roc_curve(labels, scores)
    ok = fpr <= 1.0 - tnr
    idx = int(np.where(ok)[0][-1]) if ok.any() else 0
    thr = thresholds[idx]
    preds = (scores >= thr).astype(np.int64)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    m = {
        "roc_auc": float(roc),
        "pr_auc": float(pr),
        "f1_tnr95": float(f1),
        "acc_tnr95": float(acc),
        "threshold_tnr95": float(thr),
    }
    return m, preds.reshape(H, W)


def compare_to_ref(scores: np.ndarray, rtol: float = 1e-3) -> dict:
    """Agreement with the E02 reference scores.

    recall1_vs_E02 = share of queries whose score equals the exact NN distance (within rtol), i.e. the method
    found a true nearest neighbour. Scores are distances, so no indices are needed. Returns {} if no reference.
    """
    ref_path = OUT_DIR / "scores" / f"{REF_RUN}.npy"
    if not ref_path.exists():
        return {}
    ref = np.load(ref_path).astype(np.float64)
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.shape != ref.shape:
        return {}
    hit = np.abs(s - ref) <= rtol * ref + 1e-7
    return {
        "recall1_vs_E02": float(hit.mean()),
        "max_abs_diff_vs_E02": float(np.abs(s - ref).max()),
        "n_below_exact": int((s < ref * (1 - rtol) - 1e-9).sum()),
    }
