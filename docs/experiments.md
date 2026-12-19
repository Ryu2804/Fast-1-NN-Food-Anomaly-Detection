# Experiments log: fast kNN anomaly detection (PAA, Tugas 1)

Single source of truth for every run. Conventions and folder layout: `../CLAUDE.md`.
Labels used in this file: **evidence** (measured here), **assumption**, **idea** (not yet tested), **decision**.

---

## 1. What the task is

**Source:** `docs/Tugas 1.docx`. Group work, at most 2 people. Deadline **21 Dec 2026, 21:00**.

**Course goal:** use **divide & conquer** and/or **greedy** design to solve a real problem, and do an
**empirical algorithm analysis**.

**Task type (decision):** unsupervised, one-class **anomaly segmentation**, scored per pixel.
- The memory bank `our_AgriFood_memory_bank.npy` has 337,500 × 32 features from normal training data. It has no labels.
- The test set `our_AgriFoodall_features.npy` has 900,000 × 32 features: one feature per pixel of a **1000 × 900 image**, row-major, so `idx = r*900 + c`.
- The labels `AgriFood_labels.npy` are a 1000 × 900 binary mask, where 1 = anomaly. Use them **only for evaluation**.
- The anomaly score is the distance to the nearest neighbour in the memory bank (PatchCore-style).

So the real algorithmic problem is **nearest-neighbour search**: 900k queries against 337.5k points in 32 dimensions.
The grade compares **speed** against the kNN in `main.py` on the **same hardware**. If our method uses the GPU, the baseline must use the GPU too.
Anomaly quality is reported with ROC-AUC, PR-AUC, and F1 / accuracy at TNR = 95%.

**Deliverables:** (1) the solution code, and (2) a report with the design and a comparison against the baseline on both quality and time.

Ideas the lecturer suggested: cluster the bank so each query is compared only with nearby clusters, using Euclidean or Mahalanobis distance, or use hierarchical clustering. Other ideas are allowed.

## 2. Facts about the data and the baseline (evidence)

| Fact | Value | Why it matters |
|---|---|---|
| dtypes | features float32, labels uint8 | — |
| Anomaly rate | 7.12% (64,098 px) | PR-AUC chance level is about 0.07 |
| Row norms | ≈ 4.12 for every row | The points lie on a thin shell |
| **Per-dimension std** | **0.000–0.005**, against a mean of about 0.7 | **All data sits in a tiny ball. The raw float32 formula ‖q‖²+‖m‖²−2q·m cancels catastrophically.** |
| PCA cumulative variance | 4 dims: 97.8%, 8 dims: 98.8%, 16 dims: 99.5% | Intrinsic dimension is very low. Trees and PCA-based pruning should work well. |
| True 1-NN distance (float64, 2k-query sample) | median 7.9e-4, max 4.4e-3 | Typical distance between bank points is about 9e-3 |
| Duplicate rows in bank, NaNs | 0, 0 | — |

**Bug in the baseline (`reference/main_original.py:40`):** `np.linalg.norm(memory_bank - x, axis=0)` takes the norm over the
**337,500 rows**, which gives one value per dimension (32 values), and then takes the minimum over the dimensions.
That is not kNN. The intended code is `axis=1`. The literal code reduces to
`min_j sqrt(Σ_i (m_ij − x_j)²)`, which is close to a per-dimension distance to the bank mean.
I checked the closed form against the literal loop and they match to about 1e-8.
- The baseline also calls `print` on every iteration (900k prints). That inflates its time with I/O.
- **Open question for the lecturer:** should we compare against the literal `main.py` or the corrected `axis=1` kNN? **Proposed decision:** report both. Use the **corrected exact 1-NN** as the quality target, because it is the real kNN.

**Numerical decision:** always **centre the data** (subtract the bank mean) before any distance computation.
Without centring, float32 exact NN gives ROC 0.585. With centring, it gives 0.841 (see the log).

## 3. Protocol, fixed for every run

- **Quality:** use the same functions as `main.py`: `roc_auc_score`, PR-AUC as `auc(recall, precision)`, and F1 / accuracy at the largest threshold with FPR ≤ 5%. Report the delta against **E02 (exact centred 1-NN)**.
- **Speed:** measure wall time of inference only, without `np.load`, the same way `main.py` does. Report **build time** (offline index or coreset on the bank) and **query time** separately, plus the total.
  - Run on the same device as the baseline it is compared with. Do one warm-up run, then report the median of 3 runs. Call `torch.cuda.synchronize()` before reading the clock.
  - Hardware: RTX 4060 Laptop (8 GB), 20 CPU threads, 14 GB RAM. torch 2.12 + CUDA, faiss 1.12, sklearn 1.9.
- **Exactness:** for exact methods, report the maximum absolute difference from E02 scores. For approximate methods, report recall@1 against E02 nearest-neighbour indices.
- **Files:** each run saves `outputs/scores/<run_id>.npy` (900,000 float32 values) and `outputs/results/<run_id>.json` (see `CLAUDE.md`), so any two runs can be compared.
- **Image:** reshape to (1000, 900) for masks. Pixel spatial structure is a valid input for algorithms, because it uses only test features and no labels.

## 4. Experiment log

| id | change | device | build | query time | ROC-AUC | PR-AUC | F1@TNR95 | Acc@TNR95 | notes |
|---|---|---|---|---|---|---|---|---|---|
| E00a | `main.py` literal (axis=0 bug), numpy loop | CPU | — | **~9.25 h (est.)** | 0.7186 | 0.2382 | 0.3241 | 0.9051 | 37 ms/query × 900k from a 50-query timing. Scores come from the verified closed form. Not true kNN. |
| E00b | corrected `axis=1`, numpy loop | CPU | — | **~9.1 h (est.)** | = E02 | = E02 | = E02 | = E02 | 36.6 ms/query. This is the fair CPU baseline. |
| E00c | corrected per-query loop, torch | GPU | — | **~596 s (est.)** | = E02 | = E02 | = E02 | = E02 | 0.66 ms/query from a 2,000-query timing. This is the literal GPU port of the baseline. |
| E01 | batched brute force, raw float32, ‖q‖²+‖m‖²−2qm | GPU | — | 31 s | 0.5852 | 0.5257 | 0.2864 | 0.9386 | **Invalid:** cancellation made 95% of the distances exactly 0. |
| E02 | batched brute force, **centred** float32 | GPU | — | **31.4 s** | **0.8413** | **0.5426** | **0.5221** | 0.9239 | **Quality reference** for exact 1-NN. Chunk of 1024 queries. |
| E03 | batched brute force, standardised (÷ per-dim std) | GPU | — | 31.3 s | 0.8391 | 0.5561 | 0.5240 | 0.9241 | Diagonal-Mahalanobis 1-NN. Roughly a tie with E02. |
| E04 | distance to bank mean only (k=1 cluster) | CPU | — | <1 s | 0.4946 | 0.0680 | 0.0423 | 0.8849 | One global centroid fails, so we need local structure. |

Rows E00a–E04 above came from ad-hoc scripts on the RTX 4060 Laptop, before the harness existed. E00a–E00c were then
re-timed through `run.py` on the same laptop: E00a 23,217 s (est.), E00b 24,131 s (est.), E00c 580 s (est.).
E02 was regenerated through `run.py` as `E02_brute_gpubatch`. It gives the same scores to 0.0 and takes 20.5 s,
because ‖q‖² is now added after the min. Its error against float64 on 5k queries is at most 2.6e-4 relative and 9e-8
absolute, so the recall@1 tolerance is 1e-3·ref + 1e-7. `E02_brute_gpubatch.npy` stays the **quality reference** for
every run on every machine. Scores do not depend on the hardware.

Other local runs on the RTX 4060:
- `faiss_flat` (CPU) on a 20k-query subset: est. 977 s. Not logged as a run.
- DEV Triton fused kernel (runner R1): 3.38 s exact, recall 1.0.
- `cpu_batch` (numpy, mostly single-threaded): killed after more than 10 min and 7.4 GB RAM. Superseded by `faiss_flat`.

### 4b. Runs on the remote GPU: RTX PRO 6000 Blackwell, 96 GB

**Decision (2026-12-16):** the user moved all training and timing to the remote notebook, and local training was
stopped. Every speed comparison below is between runs on this one GPU. The speed reference is
`E10_brute_gpubatch`, and `query speedup` = E10 query_s / run query_s. Build is offline and uses the bank only.
The driver is `scripts/run_plan.py`. It runs one timed run at a time, and its log is `outputs/plan.log` on the
remote. Result jsons are copied to the local `outputs/results/`.

| id | device | build s | query s | query speedup vs E10 | ROC | PR | F1@TNR95 | Acc | recall@1 |
|---|---|---|---|---|---|---|---|---|---|
| E10_brute_gpubatch | cuda | 0.04 | 3.826 | — | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E11_brute_triton | cuda | 0.04 | 0.458 | — | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E12_brute_torchloop | cuda | 0.04 | 85.136 (est.) | — | — | — | — | — | — |
| E13_brute_numpyloop | cuda | 0.00 | 53784 (est.) | — | — | — | — | — | — |
| E13a_brute_numpyloopaxis0 | cuda | 0.00 | 55975 (est.) | — | — | — | — | — | — |
| E2_ivf_emeans_k1024_p1 | cuda | 0.91 | 0.520 | — | 0.8393 | 0.5383 | 0.5189 | 0.9236 | 0.5676 |
| E2_ivf_emeans_k1024_p2 | cuda | 0.90 | 0.552 | — | 0.8404 | 0.5414 | 0.5212 | 0.9238 | 0.7489 |
| E2_ivf_emeans_k1024_p4 | cuda | 0.97 | 0.577 | — | 0.8410 | 0.5424 | 0.5220 | 0.9239 | 0.8978 |
| E2_ivf_emeans_k1024_p8 | cuda | 0.89 | 0.588 | — | 0.8413 | 0.5427 | 0.5222 | 0.9239 | 0.9742 |
| E2_ivf_emeans_k1024_exact | cuda | 0.90 | 15.391 | — | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E2_ivf_emeans_k4096_p1 | cuda | 1.03 | 2.545 | — | 0.8398 | 0.5402 | 0.5209 | 0.9238 | 0.5860 |
| E2_ivf_emeans_k4096_p2 | cuda | 1.02 | 3.216 | — | 0.8405 | 0.5414 | 0.5217 | 0.9239 | 0.7167 |
| E2_ivf_emeans_k4096_p4 | cuda | 1.02 | 3.714 | — | 0.8410 | 0.5426 | 0.5220 | 0.9239 | 0.8396 |
| E2_ivf_emeans_k4096_p8 | cuda | 1.03 | 4.099 | — | 0.8412 | 0.5427 | 0.5220 | 0.9239 | 0.9334 |
| E3_ivftriton_emeans_k256_p1 | cuda | 1.32 | 0.057 | 67.7 | 0.8404 | 0.5398 | 0.5206 | 0.9237 | 0.6717 |
| E3_ivftriton_emeans_k256_p2 | cuda | 1.30 | 0.062 | 61.5 | 0.8413 | 0.5430 | 0.5227 | 0.9240 | 0.8653 |
| E3_ivftriton_emeans_k256_p4 | cuda | 1.31 | 0.081 | 47.0 | 0.8414 | 0.5432 | 0.5228 | 0.9240 | 0.9703 |
| E3_ivftriton_emeans_k256_p8 | cuda | 1.31 | 0.122 | 31.4 | 0.8414 | 0.5429 | 0.5223 | 0.9239 | 0.9964 |
| E3_ivftriton_emeans_k256_p16 | cuda | 1.33 | 0.198 | 19.3 | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 0.9998 |
| E3_ivftriton_emeans_k256_exact | cuda | 1.29 | 0.547 | 7.0 | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E3_ivftriton_emeans_k1024_p1 | cuda | 1.32 | 0.114 | 33.5 | 0.8391 | 0.5365 | 0.5188 | 0.9236 | 0.5241 |
| E3_ivftriton_emeans_k1024_p2 | cuda | 1.30 | 0.120 | 31.9 | 0.8403 | 0.5410 | 0.5212 | 0.9238 | 0.7258 |
| E3_ivftriton_emeans_k1024_p4 | cuda | 1.36 | 0.125 | 30.6 | 0.8411 | 0.5425 | 0.5220 | 0.9239 | 0.8882 |
| E3_ivftriton_emeans_k1024_p8 | cuda | 1.36 | 0.136 | 28.1 | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 0.9721 |
| E3_ivftriton_emeans_k1024_p16 | cuda | 1.34 | 0.162 | 23.6 | 0.8414 | 0.5426 | 0.5220 | 0.9239 | 0.9961 |
| E3_ivftriton_emeans_k1024_exact | cuda | 1.37 | 0.661 | 5.8 | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E3_ivftriton_lloyd_k1024_p4 | cuda | 0.94 | 0.125 | 30.6 | 0.8410 | 0.5425 | 0.5220 | 0.9239 | 0.8813 |
| E3_ivftriton_lloyd_k1024_p8 | cuda | 0.94 | 0.136 | 28.2 | 0.8412 | 0.5423 | 0.5220 | 0.9239 | 0.9679 |
| E3_ivftriton_emeans_k4096_p2 | cuda | 1.65 | 0.270 | 14.2 | 0.8398 | 0.5392 | 0.5201 | 0.9237 | 0.5941 |
| E3_ivftriton_emeans_k4096_p4 | cuda | 1.66 | 0.272 | 14.1 | 0.8408 | 0.5419 | 0.5215 | 0.9238 | 0.7724 |
| E3_ivftriton_emeans_k4096_p8 | cuda | 1.68 | 0.280 | 13.7 | 0.8412 | 0.5427 | 0.5221 | 0.9239 | 0.9056 |
| E3_ivftriton_emeans_k4096_p16 | cuda | 1.66 | 0.293 | 13.1 | 0.8413 | 0.5427 | 0.5220 | 0.9239 | 0.9740 |
| E3_ivftriton_emeans_k4096_exact | cuda | 1.66 | 1.237 | 3.1 | 0.8413 | 0.5426 | 0.5221 | 0.9239 | 1.0000 |
| E3b_ivftriton_emeans_k4096_p1 | cuda | 1.65 | 0.275 | 13.9 | 0.8385 | 0.5346 | 0.5169 | 0.9234 | 0.4105 |

Notes:
- **E13 / E13a are CPU runs.** The notebook helper always passes `--device cuda`, so their json says cuda, but the
  numpy loop never touches the GPU. The sandbox CPU is slow: about 54 ms per query, so about 15 h for all 900k.
- E2 runs were made before `query_speedup` existed. Against E10 they are 6.5× (K=1024, p8) and about 0.9× (K=4096, p8).
- `E2_ivf_emeans_k1024_exact` is valid but slow. `ivf.py` exact mode leaves out ‖q‖² in the centroid distance, which
  makes the triangle-inequality lower bound far looser. It is still exact, but searches far more clusters.
  `E2_ivf_emeans_k4096_exact` was **aborted** after more than 15 min. Fixed in `ivf_triton.py`.
- `E3_ivftriton_emeans_k4096_p1` **failed**. e-means left an empty cluster, so a query whose only probed cluster was
  empty kept +inf. It was fixed with a brute-force fallback for those queries and re-run as `E3b_…`.
- The `torch` trainer means Lloyd with niter=25.

**Findings:**
1. **Fused Triton brute force (E11) is 8.4× faster than batched torch (E10) and gives identical scores.** It is the
   strongest exact baseline.
2. **IVF with a fused kernel (E3) beats every baseline on query time at ROC parity.** `E3_ivftriton_emeans_k256_p4`
   takes 0.081 s against 3.83 s for E10 (47×), 0.458 s for E11 (5.7×) and about 85 s for the GPU port of `main.py`
   (E12, about 1,050×). Its ROC is 0.8414 against 0.8413 for E02, and recall@1 is 0.970. With nprobe 8 it takes
   0.122 s and recall is 0.9964.
3. **Smaller K is faster here.** The probe matmul (Q·K·d) and the per-tile launch cost dominate, not the in-cluster
   scan. K=4096 is about 2× slower than K=1024 at any nprobe.
4. **The PyTorch IVF (E2) is overhead-bound.** It runs a Python loop over clusters with per-cluster kernels. It has
   the same quality as E3 and is no faster than E11. The fused kernel is what turns D&C into wall-clock gain.
5. **Exact IVF (radius triangle bound) never beats E11.** It takes 0.55–1.24 s against 0.46 s. The max-radius bound
   is too loose next to NN distances of about 1e-3.
6. **e-means against Lloyd as the partition** (K=1024, same nprobe): e-means has slightly higher recall (0.9721 against
   0.9679 at p8) and a lower k-means MSE (7.16e-7 against 7.38e-7). The build is slower inside `ivf.build`: 1.36 s
   against 0.94 s, cold and not warmed up. The standalone trainer benchmark gives 0.44 s against 0.60 s, warmed up.
7. **Total time (build + query)** is dominated by the 1.3 s offline build, so the total speedup is only about 2.8×.
   Report query time and build time separately. The build is done once per memory bank.

## 5. Candidate directions (brainstorm; I1, I2, I5-trainer and I9 now tested, see 4b)

Each line gives the paradigm, the idea, its **prediction**, and its main **risk**. Speed-ups are compared with E02 on the GPU, or with E00b on the CPU.

| # | Paradigm | Idea | Prediction | Main risk / falsifier |
|---|---|---|---|---|
| I1 | D&C | **IVF / k-means partition** of the bank into K cells. Each query probes the `nprobe` nearest centroids (greedy choice). | K≈1–4k, nprobe 1–8 gives 10–100× fewer distance computations | Recall drops at cell borders. Watch ΔROC as a function of nprobe. |
| I2 | D&C, exact | **IVF plus triangle-inequality pruning**: skip a cell when ‖q−c‖ − r_c > best distance so far | Exact results, still about 10× fewer comparisons | The bound is loose in 32-D, which means few cells get pruned. Doing it in PCA space helps. |
| I3 | D&C | **KD-tree or ball tree** in 4–8 PCA dims, then rerank the top candidates in 32-D | Very fast on CPU, because intrinsic dimension is ≈ 4 | The PCA residual (about 2% of variance) changes which neighbour is nearest. Measure recall@1. |
| I4 | D&C | **Hierarchical k-means tree** (recursive splitting, greedy descent with backtracking). This is the lecturer's 2nd suggestion. | O(log N) per query | Greedy descent misses neighbours across a split. Fix with a small beam. |
| I5 | Greedy | **Greedy k-center coreset** (PatchCore) that shrinks the bank to 1–10% | 10–100× faster with any search method, and stacks with I1–I4 | Rare normal patterns get dropped, so the false-positive rate goes up. |
| I6 | D&C on the image | **Quadtree or coarse-to-fine scoring**: score a coarse pixel grid, then refine only blocks near the threshold or with high variance | Skips 50–80% of the queries | Thin, edge-like anomalies (see `reference/mask_original.png`) are lost at coarse levels. Check F1 against block size. |
| I7 | Greedy, spatial | **Warm start from the neighbouring pixel's NN**: neighbouring pixels have similar features, so use the left/top pixel's best distance as an initial bound for I2 | Much tighter bounds and more pruning | Pixel features may not be smooth. Check the correlation between neighbouring pixels. |
| I8 | Model | **Per-cluster Gaussian (Mahalanobis) score** with no NN at all. This is the lecturer's 1st suggestion. | O(K·d²) per query, very fast | Loses the fine detail that kNN keeps. E04 shows that one Gaussian fails. |
| I9 | Engineering | float16 or TF32 matmul, larger chunks, a fused min (faiss GPU `IndexFlatL2`) | 3–10× over E02 | Precision again, so always centre first. This is not D&C or greedy, so it only counts as a stronger baseline. |
| I10 | Engineering | Product quantisation (faiss IVFPQ) | Very fast and small | Quantisation error is comparable to NN distances of about 1e-3, which can destroy the ranking. |

**Criteria for choosing what goes in the report:**
1. Speed-up on the same device.
2. ΔROC and ΔPR against E02, ideally ≤ 0.005.
3. Fits the D&C or greedy story, because that is what gets graded.
4. Has an exactness guarantee or a measured recall.
5. Simple enough to explain and analyse, with complexity against measured time.

**Adversarial notes:**
- A pure GPU brute force (I9) may beat a clever tree on wall time. That is fine, but the report must show the D&C method has a better **growth rate**. Do a scaling study: time against bank size N and query count Q, and plot it on log-log axes.
- The anomaly labels look spatially structured. Spatial smoothing of the score map could raise ROC, but that changes the detector and is a quality idea, not a speed idea. Log it separately if we try it.
- The F1 threshold is chosen using test labels, as `main.py` does. Keep that protocol for comparability, and note it in the report.

## 6. Next steps (proposed)

1. Fix the evaluation harness (`eval.py`) and make E02 the exact reference, with its NN indices saved.
2. Measure how smooth pixel features are, to decide whether I6 and I7 are worth trying.
3. Run I1 (IVF sweep over K and nprobe) on CPU and GPU, and I3 (PCA plus KD-tree).
4. Run I5 (coreset) stacked on the best of the above.
5. Do a scaling study (N, Q) for the report.

### 4c. Submission notebook `report/PAA_Tugas1.ipynb` (2026-12-16)

The notebook is self-contained, with every algorithm defined inline. It was generated by `scripts/build_ipynb.py`
and executed end to end on the remote RTX PRO 6000 with nbclient, using ipykernel installed in `/tmp/nbdeps` so the
project environment was not modified. It ran in about 5 minutes with no errors. Every timing is a warm-up followed by
the median of 3.

| method | query s | ×main.py GPU | ×Triton BF | ROC | PR | F1 | recall@1 |
|---|---|---|---|---|---|---|---|
| main.py axis=0, CPU (est. from 1k queries) | 38,340 | — | — | 0.7186 | 0.2382 | 0.3241 | — |
| main.py axis=1, CPU (est. from 1k queries) | 37,208 | — | — | = exact | | | |
| main.py loop on GPU (full 900k) | 83.38 | 1.0 | 0.01 | 0.8413 | 0.5426 | 0.5221 | 1.0 |
| brute force batch GPU | 3.790 | 22 | 0.12 | 0.8413 | 0.5426 | 0.5221 | 1.0 |
| brute force Triton fused | 0.455 | 183 | 1.00 | 0.8413 | 0.5426 | 0.5221 | 1.0 |
| IVF PyTorch K=256 p4 | 0.093 | 899 | 4.91 | 0.8414 | 0.5432 | 0.5228 | 0.9703 |
| **IVF e-means + Triton K=256 p4** (build 0.053 s) | **0.039** | **2,116** | **11.6** | 0.8414 | 0.5432 | 0.5228 | 0.9703 |
| IVF e-means + Triton K=256 p8 | 0.059 | 1,409 | 7.7 | 0.8414 | 0.5429 | 0.5223 | 0.9964 |
| IVF e-means + Triton K=256 exact | 0.224 | 373 | 2.04 | 0.8413 | 0.5426 | 0.5221 | 1.0000 |

Scaling (log-log slopes):
- Against N, with Q = 900k: brute force 0.88, IVF with K=256 0.18, IVF with K∝N 0.05.
- Against Q: brute force 0.80, IVF 0.93.

**Unexplained discrepancy:** in the notebook, the IVF query is about 2× faster than the same configuration through
`run.py`. K=256 p4 takes 0.039 s here against 0.081 s for E3, and the exact mode takes 0.224 s against 0.547 s. The
Triton brute force agrees (0.455 against 0.458), and quality is identical. Differences I know of:
- The notebook builds the IVF fully on the GPU (`members = X[order]`), while `ivf.build` reorders on the CPU.
- The notebook warms up on 50k queries, while `run.py` warms up on 4,096.
- The warm-up runs in the same kernel process.

Not yet investigated. Use the notebook numbers for the report, and treat the `run.py` E3 numbers as conservative.

The fresh build is also faster: 0.05 s in the notebook against 1.3 s in E3. The E3 build was cold, with no warm-up
and `build_repeats` = 1.


### 4d. Local runs used by the notebook and the report (RTX 4060 Laptop)

**Decision:** the notebook and the report use only local RTX 4060 numbers. Section 4b and 4c stay as history.
The main numbers come from the executed notebook `report/PAA_Tugas1.ipynb`. The extra analyses come from
`scripts/report_analysis.py` (same function definitions, loaded from the notebook). These are not `run.py` runs, so
they have no run id. `scripts/make_figures.py` merges both into `report/data/results.json`.

| K | nprobe | build s | query s | recall@1 | ROC | PR | bank rows scanned per query | source |
|---|---|---|---|---|---|---|---|---|
| 32 | 1 | 0.084 | 0.357 | 0.8863 | 0.8416 | 0.5457 | 17,207 | report_analysis |
| 32 | 2 | 0.084 | 0.703 | 0.9889 | 0.8414 | 0.5438 | 35,061 | report_analysis |
| 32 | 4 | 0.084 | 1.262 | 0.9996 | 0.8413 | 0.5426 | 64,364 | report_analysis |
| 32 | 8 | 0.084 | 2.128 | 1.0000 | 0.8413 | 0.5426 | 109,029 | report_analysis |
| 32 | 16 | 0.084 | 3.638 | 1.0000 | 0.8413 | 0.5426 | 188,089 | report_analysis |
| 64 | 1 | 0.085 | 0.186 | 0.8207 | 0.8417 | 0.5506 | 7,829 | report_analysis |
| 64 | 2 | 0.085 | 0.344 | 0.9648 | 0.8416 | 0.5475 | 15,779 | report_analysis |
| 64 | 4 | 0.085 | 0.633 | 0.9972 | 0.8414 | 0.5436 | 30,763 | report_analysis |
| 64 | 8 | 0.085 | 1.170 | 1.0000 | 0.8413 | 0.5426 | 58,649 | report_analysis |
| 64 | 16 | 0.085 | 2.011 | 1.0000 | 0.8413 | 0.5426 | 101,942 | report_analysis |
| 128 | 1 | 0.084 | 0.120 | 0.7471 | 0.8414 | 0.5475 | 3,488 | report_analysis |
| 128 | 2 | 0.084 | 0.194 | 0.9211 | 0.8415 | 0.5470 | 7,071 | report_analysis |
| 128 | 4 | 0.084 | 0.331 | 0.9894 | 0.8414 | 0.5445 | 14,031 | report_analysis |
| 128 | 8 | 0.084 | 0.595 | 0.9987 | 0.8413 | 0.5430 | 27,469 | report_analysis |
| 128 | 16 | 0.084 | 1.093 | 1.0000 | 0.8413 | 0.5426 | 52,697 | report_analysis |
| 256 | 1 | 0.124 | 0.115 | 0.6717 | 0.8404 | 0.5398 | 1,561 | notebook |
| 256 | 2 | 0.124 | 0.154 | 0.8653 | 0.8413 | 0.5430 | 3,172 | notebook |
| 256 | 4 | 0.124 | 0.222 | 0.9703 | 0.8414 | 0.5432 | 6,399 | notebook |
| 256 | 8 | 0.124 | 0.354 | 0.9964 | 0.8414 | 0.5429 | 12,808 | notebook |
| 256 | 16 | 0.124 | 0.608 | 0.9998 | 0.8413 | 0.5426 | 25,214 | notebook |
| 256 | exact | 0.124 | 1.583 | 1.0000 | 0.8413 | 0.5426 | 68,333 | notebook |
| 512 | 1 | 0.243 | 0.198 | 0.5952 | 0.8397 | 0.5365 | 752 | report_analysis |
| 512 | 2 | 0.243 | 0.209 | 0.7999 | 0.8407 | 0.5409 | 1,521 | report_analysis |
| 512 | 4 | 0.243 | 0.244 | 0.9377 | 0.8412 | 0.5422 | 3,087 | report_analysis |
| 512 | 8 | 0.243 | 0.315 | 0.9892 | 0.8413 | 0.5424 | 6,232 | report_analysis |
| 512 | 16 | 0.243 | 0.450 | 0.9990 | 0.8413 | 0.5425 | 12,478 | report_analysis |
| 1024 | 1 | 0.352 | 0.241 | 0.5241 | 0.8391 | 0.5365 | 368 | notebook |
| 1024 | 2 | 0.352 | 0.254 | 0.7258 | 0.8403 | 0.5410 | 745 | notebook |
| 1024 | 4 | 0.352 | 0.274 | 0.8882 | 0.8411 | 0.5425 | 1,516 | notebook |
| 1024 | 8 | 0.352 | 0.314 | 0.9721 | 0.8413 | 0.5426 | 3,075 | notebook |
| 1024 | 16 | 0.352 | 0.393 | 0.9961 | 0.8414 | 0.5426 | 6,202 | notebook |
| 1024 | exact | 0.352 | 1.703 | 1.0000 | 0.8413 | 0.5426 | 45,269 | notebook |
| 4096 | 1 | 1.001 | 0.608 | 0.4105 | 0.8385 | 0.5346 | 97 | notebook |
| 4096 | 2 | 1.001 | 0.615 | 0.5941 | 0.8398 | 0.5392 | 196 | notebook |
| 4096 | 4 | 1.001 | 0.624 | 0.7724 | 0.8408 | 0.5419 | 398 | notebook |
| 4096 | 8 | 1.001 | 0.643 | 0.9056 | 0.8412 | 0.5427 | 810 | notebook |
| 4096 | 16 | 1.001 | 0.680 | 0.9740 | 0.8413 | 0.5427 | 1,649 | notebook |
| 4096 | exact | 1.001 | 3.119 | 1.0000 | 0.8413 | 0.5426 | 30,101 | notebook |

Findings:
- K=256, nprobe=4 is the fastest setting with recall@1 of at least 0.97, and it is an interior optimum (K=32 to 4096 tested).
- It scans 1.90% of the bank, not nprobe/K = 1.56%, because large clusters are probed more often.
- Ten repeats: IVF 0.222 to 0.234 s (median 0.228), Triton brute force 3.384 to 3.390 s. Speedup is 14.8x on medians.
- Diagonal-Mahalanobis 1-NN re-run on centred data: ROC 0.8392, PR 0.5472. E03 logged PR 0.5561 from an ad-hoc script.
  The difference is unexplained. The report uses the re-run.
- The labels contain exactly two connected regions (25,012 and 39,086 px).

| id | change | build s | query s | ROC | PR | F1 | recall@1 |
|---|---|---|---|---|---|---|---|
| E14_ivftriton_emeans_k256_p4_local | chosen config through `run.py` on the RTX 4060, after the repo tidy-up | 0.203 | 0.230 | 0.8414 | 0.5432 | 0.5228 | 0.9703 |

E14 matches the notebook in quality and query time. Its build is slower. A likely cause (not measured) is that `ivf.build` reorders the bank on the CPU.

E16_ivftriton_emeans_k256_exact_local (same index as E14, `mode=exact`): query 1.591 s, recall@1 1.0000, max difference from E02 0.0e+00.
