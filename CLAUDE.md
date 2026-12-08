# CLAUDE.md — cells method, pivot experiments

## Project
Research code for `docs/proposal.pdf`. An evidential (Dirichlet) classifier whose evidence is the number
of training labels in the input's cell. Goal: intervals for eta_k(x) = P(Y=k | x) that cover the truth
(G1), and conformal label sets (G2). **No training points or embeddings are stored after training.**

## The method (do not change without asking)
1. Splits: embedding (train encoder f, build cells) / counting / calibration. Each split has one job.
2. Cells: k-means centres on embedding-split vectors only, BEFORE any counting label is seen.
3. Counting: one streaming pass; counts[j, k] += 1 for each point's nearest centre j and label k.
   Also kept: mean radius per cell, far-away distance threshold. Then the counting data are deleted.
4. Predict: nearest centre j -> alpha = alpha0 + counts[j] (prior only if beyond far threshold).
5. Bias (Step C): undersmoothing (more cells) or margin B = L_hat * (||z - c_j|| + r_j).
6. Conformal: score 1 - U_y, one threshold per region (regions = k-means on the centres) + a far region.
Code: `src/cellsdir/cells.py`, `src/cellsdir/conformal.py`; toy tasks in `src/cellsdir/synthetic.py`.

## Commands
- install: `pip install -e .` (deep-learning extras: `pip install -e ".[deep]"`)
- tests:   `pytest -q` (must pass before and after every change)
- P1:      `python experiments/p1_toy.py --reps 200`

## Rules
1. Never keep training/calibration points or embeddings inside a model object. Stream them.
2. Cells are built from the embedding split only. Regions are built from the centres only.
3. Every experiment: argparse with `--seed`; writes `results/<pivot>.json` and `results/figs/<pivot>.pdf`;
   prints a summary table.
4. Always report: coverage of the true eta (avg and worst region), interval width, variance ratio
   (empirical sd of the cell mean across repetitions / reported sd; should be ~1), memory in floats.
   Monte-Carlo standard error of a coverage c over R reps: sqrt(c(1-c)/R).
5. Baselines from probly (https://pwhofman.github.io/probly/) when available; read its README first.
   Do not reimplement EDL, PostNet, DDU, ensembles, conformal methods it already provides.
6. Keep three targets separate: cell-average eta (what cells estimate), eta(x) (includes bias and
   embedding error), label coverage (conformal).
7. Add a test for each new function. Keep numpy/sklearn for the method; torch only for encoders.
8. After every run append 3–5 lines to `results/LOG.md`: command, key numbers, decision. If a result
   contradicts the proposal, say so plainly. Do not tune until it looks good.
9. After each pivot, update the "Results so far" section of README.md: key numbers, what held or
   contradicted the proposal, and the decision.
