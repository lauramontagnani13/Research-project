# cells-pivots

Research code for the pivot experiments in `docs/proposal.pdf`; the experiment plan is in `PLAN.md`.

## The project

The goal is an evidential (Dirichlet) classifier whose uncertainty can be checked. It should give
intervals for eta_k(x) = P(Y = k | x) that cover the true value (G1), and conformal label sets (G2).
The evidence for an input is the number of training labels in its cell, not a learned quantity.
No training points or embeddings are kept after training. The model stores only cell centres,
counts and a few scalars.

## The cells method

1. **Splits.** The data are split three ways, and each split has one job: embedding (train the
   encoder f and build the cells), counting, and calibration.
2. **Cells.** k-means centres are fitted on embedding-split vectors only, before any counting label
   is seen.
3. **Counting.** One streaming pass over the counting split sets `counts[j, k] += 1` for each point's
   nearest centre j and label k. The pass also records the mean radius of each cell and a far-away
   distance threshold. The counting data are then deleted.
4. **Predict.** The nearest centre j gives `alpha = alpha0 + counts[j]`. Inputs beyond the far
   threshold get the prior alone.
5. **Bias.** Coarse cells bias the estimate. It is controlled by undersmoothing (more cells) or by a
   margin `B = L_hat * (||z - c_j|| + r_j)`.
6. **Conformal.** The score is `1 - U_y`, with one threshold per region and a separate far region.
   Regions are a k-means clustering of the centres.

The code is in `src/cellsdir/`: `cells.py` holds the model, `choose_M` and `sqrt_rule_M`,
`conformal.py` holds the region conformal layer, and `synthetic.py` holds the toy tasks.

## Install and test

```bash
pip install -e .            # method: numpy / scipy / scikit-learn
pip install -e ".[deep]"    # encoders and baselines: torch, torchvision, probly
pytest -q
```

## Experiments

Each experiment takes `--seed`, writes `results/<pivot>.json` and `results/figs/<pivot>.pdf`, and
prints a summary table. A short note on every run goes in `results/LOG.md`.

```bash
# P1, toy 2-D task with known eta; M chosen by choose_M
python experiments/p1_toy.py --reps 500 --Ns 2000 8000 32000 128000 --seed 0

# P1 with the fixed rule M = round(m_scale * sqrt(N)); writes results/p1_toy_sqrt_m<m_scale>.json
python experiments/p1_toy.py --reps 500 --Ns 2000 8000 32000 128000 --seed 0 --M_rule sqrt --m_scale 1
```

## Results so far

### Summary (P1, as of 2026-12-08)

P1 (toy 2-D task, known eta, 500 reps, nominal 0.90, N = 2,000–128,000) is finished. Choose the number
of cells by the fixed rule M = round(m_scale · sqrt(N)), not by the data-driven `choose_M`.

| Undersmoothed cells (3 × M) | coverage of eta(x) | worst point | width at N = 2k / 8k / 32k / 128k | width slope |
|---|---|---|---|---|
| `choose_M` | 0.60–0.88 | 0.06–0.79 | 0.17 / 0.23 / 0.17 / 0.12 | −0.10 |
| m_scale = 1 (**default**) | 0.888–0.892 | 0.74–0.81 | 0.34 / 0.24 / 0.18 / 0.13 | −0.23 |
| m_scale = 2 (conservative) | 0.899–0.904 | 0.83–0.85 | 0.41 / 0.34 / 0.26 / 0.19 | −0.19 |

- **What held.** The Dirichlet sd is honest: the variance ratio is 0.94–1.01 in every run, and 0.99–1.00
  at the largest N. Undersmoothed cells cover eta(x) at or within about 1 SE of nominal (worst region
  0.87–0.90), while the DIP-style baseline covers 0.04–0.14. Widths shrink at about N^(−1/4), the
  theoretical rate for cells in 2-D (DIP-style shrinks at N^(−1/2) but does not cover). The model stays
  small: 10,741 floats at N = 128,000 for the largest setting.
- **What contradicts the proposal.**
  - `choose_M` is unreliable. At N = 2000 it chose 10 cells and coverage fell to 0.60.
  - Coverage does not rise towards nominal as N grows. With M ∝ sqrt(N), it stays flat at a level set by
    m_scale (0.83 / 0.89 / 0.90 for m_scale = 0.5 / 1 / 2).
  - The Lipschitz margin always covers (1.00), but it is 1.4–2.4× wider than undersmoothing.
- **Decision.** Go to P2 with m_scale = 1 as the default and m_scale = 2 as the conservative option.
  m_scale = 2 buys the last ~0.01 of coverage and better worst points for 1.2–1.5× wider intervals.
  No tuning was done.

### P1: toy 2-D, M chosen by `choose_M`

Settings: 500 reps, nominal level 0.90, seed 0. The table gives coverage of the true eta(x) at 100
query points. The Monte-Carlo SE is about 0.015 for the undersmoothed coverage. "Undersmoothed" uses
3 × M cells.

| N | M (balanced / undersmoothed) | DIP-style | Balanced | Undersmoothed (worst point) | Margin (width) |
|---|---|---|---|---|---|
| 2,000 | 10 / 30 | 0.08 | 0.25 | 0.60 (0.06) | 1.00 (0.97) |
| 8,000 | 80 / 240 | 0.10 | 0.73 | 0.88 (0.71) | 1.00 (0.57) |
| 32,000 | 160 / 480 | 0.08 | 0.75 | 0.88 (0.79) | 1.00 (0.43) |
| 128,000 | 320 / 960 | 0.05 | 0.76 | 0.88 (0.75) | 1.00 (0.31) |

- **The variance check passes.** The variance ratio is 0.98–1.01 for both cell sizes at every N.
- **Undersmoothing works but falls slightly short.** It reaches 0.88, about 1.3 SE below the nominal
  0.90, and its worst query point drops to about 0.75.
- **The margin over-covers.** Its coverage is 1.00, with intervals 2.5–5× wider than undersmoothed.
- **The DIP-style baseline fails at every N.**
- **`choose_M` is the weak point.** It picked M = 10 at N = 2000, which is far too coarse, and its
  choice changes from run to run. This also flattens the width slope to −0.10; over N ≥ 8000 the
  slope is −0.24, against −0.52 for DIP-style.
- **Decision:** go on P1. Look into how M is chosen before P2.

### P1: fixed rule M = round(m_scale · sqrt(N))

This uses the same seed and data as the `choose_M` run. The table gives undersmoothed coverage, with
the worst query point in brackets. The SE is about 0.015.

| N | `choose_M` (M) | m_scale = 0.5 (M) | m_scale = 1 (M) | m_scale = 2 (M) |
|---|---|---|---|---|
| 2,000 | 0.60 (0.06), M = 10 | 0.83 (0.45), M = 22 | 0.89 (0.74), M = 45 | 0.90 (0.83), M = 89 |
| 8,000 | 0.88 (0.71), M = 80 | 0.82 (0.41), M = 45 | 0.89 (0.80), M = 89 | 0.90 (0.85), M = 179 |
| 32,000 | 0.88 (0.79), M = 160 | 0.84 (0.52), M = 89 | 0.89 (0.81), M = 179 | 0.90 (0.84), M = 358 |
| 128,000 | 0.88 (0.75), M = 320 | 0.82 (0.43), M = 179 | 0.89 (0.77), M = 358 | 0.90 (0.84), M = 716 |
| undersmoothed width slope | −0.10 | −0.24 | −0.23 | −0.19 |

- **The variance check passes for every M rule.** The variance ratio is 0.94–1.01.
- **m_scale = 1 is the best rule so far.** Coverage is 0.888–0.892 at every N, within 1 SE of 0.90, and
  it fixes the N = 2000 failure of `choose_M`. It is also deterministic, and the width shrinks at
  the theoretical rate of about −1/4.
- **m_scale = 0.5 is too coarse.** Coverage stays at about 0.83 at every N.
- **Coverage stays flat in N for any m_scale.** With M ∝ sqrt(N) in 2-D, bias and sd shrink at the same
  rate, so m_scale sets how far below nominal coverage sits.
- **The margin stays at 1.00 but is wide.** With m_scale = 1 its width falls from 0.73 to 0.30.
- **m_scale = 2 reaches nominal coverage at a cost.** Coverage is 0.90, with worst points 0.83–0.85, but
  intervals are 1.2–1.5× wider than with m_scale = 1 (0.19 vs 0.13 at N = 128,000). At N = 2000
  the undersmoothed variance ratio drops to 0.94, with about 10 points per cell.
- **Decision:** use M = round(sqrt(N)) (m_scale = 1) as the default for P2, with m_scale = 2 as the conservative
  option.
