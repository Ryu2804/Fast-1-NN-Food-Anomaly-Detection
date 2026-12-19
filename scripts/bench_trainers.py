"""Dev benchmark: k-means trainers (faiss / Lloyd / e-means) on the memory bank. Time + MSE, not a logged run.

python scripts/bench_trainers.py
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paa.data import OUT_DIR, load  # noqa: E402
from paa.emeans import mse, train  # noqa: E402

CONFIGS = [
    ("faiss", {"niter": 20}),
    ("lloyd", {"niter": 5}),
    ("lloyd", {"niter": 25}),
    ("emeans", {"nepochs": 3}),
    ("emeans", {"nepochs": 5}),
]


def main() -> None:
    bank, _ = load()
    bank_gpu = torch.from_numpy(bank).cuda()
    rows = []
    for k in (1024, 4096):
        for trainer, kwargs in CONFIGS:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            centroids = train(bank, k, trainer, "cuda", seed=0, **kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            loss = mse(bank_gpu, torch.from_numpy(centroids).cuda())
            rows.append({"k": k, "trainer": trainer, **kwargs, "time_s": round(elapsed, 3), "mse": loss})
            print(rows[-1], flush=True)
    out = OUT_DIR / "cache" / "trainers.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
