# PLAN.md — pivot experiments for the cells method (run in this order)

Each pivot: one question, a prediction, a go/no-go. Repeat the counting step R times with fresh data.

## P1 — toy 2-D (CPU, half a day)   `experiments/p1_toy.py` (already written)
- [ ] Run with `--reps 500 --Ns 2000 8000 32000 128000`.
- Predictions: DIP-style coverage -> 0 as N grows; cells balanced ~0.75; undersmoothed -> 0.90;
  margin >= 0.90 but wide; variance ratio ~1; width slope ~ -1/4 (DIP ~ -1/2) on a log-log plot.
- [ ] Known issue to investigate: `choose_M` can pick fewer cells at larger N (noisy held-out score).
  Try more candidates and more held-out data; report the selected M vs N.
- Go if the variance ratio is ~1 (counting gives the right width). No-go otherwise: rethink Step B.

## P2 — intrinsic vs ambient dimension (CPU, 1–2 days)   `experiments/p2_manifold.py`
- [ ] Use `synthetic.Manifold(d_int, d_z)` with d_int in {2, 5, 10}, d_z in {2, 64, 512}.
- Predictions: curves depend on d_int, not d_z; at d_int = 10 undersmoothing barely helps, the margin
  still covers.
- [ ] Optional: local linear correction inside cells (store per-cell class-wise mean positions in the
  cell's top principal directions); check coverage at d_int = 5–10 without the margin's width.

## P3 — semi-synthetic CIFAR-10 (GPU, ~1 week)   `experiments/p3_cifar_semisyn.py`
- [ ] Teacher: strong pretrained CIFAR-10 model; its softmax t(x) = true eta(x); resample all labels.
- [ ] Encoder on the embedding split (ResNet-18 + spectral norm), cells, counts, calibration.
- [ ] Targets: cell-average of t(x) (average t over many images in the cell) and t(x) itself.
- [ ] Baselines: DIP-EDL, PostNet, DAEDL, GEM-FI if code is available, Bootstrap-Distill; NUQ as a
  stored-embedding reference.
- [ ] Companion checks: cells' sd vs bootstrap spread per cell; (cell mean - bootstrap mean) vs true bias.
- [ ] Also: same encoder for all methods; keep the softmax prediction for accuracy, cells for uncertainty.
- Go if coverage of the cell average ~0.90 at undersmoothed M and S ∝ N methods under-cover.

## P4 — out-of-distribution (GPU, 2 days)
- [ ] CIFAR-10 -> SVHN (far), CIFAR-100 (near): fraction beyond far threshold, vacuous outputs,
  AUROC of EU vs DAEDL / DIP-EDL / Bootstrap-Distill. Optional: add a feature-density OOD flag.

## P5 — data budget (GPU, 3 days)
- [ ] Plain split vs cross-fitting vs pretrained (frozen / fine-tuned) encoder: accuracy, coverage,
  width, set size.

## P6 — many classes (GPU, 3 days)
- [ ] Semi-synthetic CIFAR-100; vary cells per class M/K; alpha0 = 1/K; coverage, width, set size.

## P7 — conformal layer (CPU, 1 day, on P3 outputs)
- [ ] Marginal vs per-region thresholds: marginal and worst-region label coverage, set size.
