"""The single entry point for logged experiments (see README.md).

python run.py --method brute --run-id E02_brute_gpubatch --device cuda --param impl=gpu_batch
python run.py --method brute --run-id E00b_brute_numpyloop --device cpu --param impl=numpy_loop --subset 2000
"""

import argparse
import importlib
import json
import os
import platform
import time

import numpy as np

from paa.data import N_TEST, OUT_DIR, load
from paa.metrics import REF_RUN, compare_to_ref, evaluate, load_labels
from paa.timing import timed


def parse_param(s: str) -> tuple[str, object]:
    k, v = s.split("=", 1)
    for cast in (int, float):
        try:
            return k, cast(v)
        except ValueError:
            pass
    return k, {"true": True, "false": False}.get(v.lower(), v)


def env_info(device: str) -> dict:
    import sklearn
    import torch

    info = {
        "cpu_threads": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "python": platform.python_version(),
    }
    if device.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--param", action="append", default=[], help="key=value, repeatable")
    ap.add_argument("--subset", type=int, default=0, help="time only N random queries and extrapolate")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--build-repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="overwrite an existing run id")
    ap.add_argument("--speed-ref", default=REF_RUN, help="run id whose total_s is the speed reference (same GPU)")
    args = ap.parse_args()

    res_path = OUT_DIR / "results" / f"{args.run_id}.json"
    if res_path.exists() and not args.force:
        raise SystemExit(f"{res_path} exists; run ids are never reused (use --force only to redo the same run)")
    params = dict(parse_param(p) for p in args.param)
    params.setdefault("seed", args.seed)
    method = importlib.import_module(f"paa.methods.{args.method}")

    bank, test = load()
    if args.device.startswith("cuda"):
        import torch

        torch.zeros(1, device=args.device)  # init the CUDA context outside every timed region

    index, build_s, build_times = timed(
        lambda: method.build(bank, args.device, **params), args.device, repeats=args.build_repeats
    )

    estimated = args.subset > 0
    X = test
    if estimated:
        rng = np.random.default_rng(args.seed)
        X = test[np.sort(rng.choice(len(test), args.subset, replace=False))]
    warm = X[: min(len(X), 4096)]
    scores, query_s, query_times = timed(
        lambda: method.query(index, X, args.device, **params),
        args.device,
        repeats=args.repeats,
        warmup=lambda: method.query(index, warm, args.device, **params),
    )
    if estimated:
        scale = N_TEST / len(X)
        query_s, query_times = query_s * scale, [t * scale for t in query_times]

    result = {
        "run_id": args.run_id,
        "method": args.method,
        "params": params,
        "device": args.device,
        "seed": args.seed,
        "estimated": estimated,
        "n_queries": int(len(X)),
        "build_s": build_s,
        "query_s": query_s,
        "total_s": build_s + query_s,
        "repeats": query_times,
        "build_repeats": build_times,
    }

    if not estimated:
        scores = np.asarray(scores, dtype=np.float32).ravel()
        assert scores.shape == (N_TEST,) and np.isfinite(scores).all(), "scores must be (900000,) finite"
        metrics, mask = evaluate(scores, load_labels())
        result.update(metrics)
        ref_json = OUT_DIR / "results" / f"{REF_RUN}.json"
        if ref_json.exists() and args.run_id != REF_RUN:
            ref = json.loads(ref_json.read_text())
            for k in ("roc_auc", "pr_auc", "f1_tnr95", "acc_tnr95"):
                result[f"d_{k}_vs_E02"] = result[k] - ref[k]
        spd_json = OUT_DIR / "results" / f"{args.speed_ref}.json"
        if spd_json.exists() and args.run_id != args.speed_ref:
            spd = json.loads(spd_json.read_text())
            if spd.get("env", {}).get("gpu") == env_info(args.device).get("gpu"):  # same hardware only
                result["speed_ref"] = args.speed_ref
                result["speedup"] = spd["total_s"] / result["total_s"]
                result["query_speedup"] = spd["query_s"] / result["query_s"]
        result.update(compare_to_ref(scores))
        (OUT_DIR / "scores").mkdir(parents=True, exist_ok=True)
        np.save(OUT_DIR / "scores" / f"{args.run_id}.npy", scores)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)
        plt.imsave(OUT_DIR / "masks" / f"{args.run_id}.png", mask, cmap="viridis")

    result["env"] = env_info(args.device)
    result["timestamp"] = time.strftime("%Y-%m-%d %H:%M")
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(result, indent=1))

    def f(k: str) -> str:
        v = result.get(k)
        return "-" if v is None else f"{v:.4f}"

    print(
        f"{args.run_id} | build {build_s:.2f}s query {query_s:.2f}s{' (est)' if estimated else ''} | "
        f"ROC {f('roc_auc')} PR {f('pr_auc')} F1 {f('f1_tnr95')} Acc {f('acc_tnr95')} | "
        f"recall1 {f('recall1_vs_E02')} speedup {f('speedup')}"
    )


if __name__ == "__main__":
    main()
