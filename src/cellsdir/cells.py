"""Cells method.

Training:  centres from k-means on EMBEDDING-split vectors (fixed before any counting label is seen);
           one streaming pass over the COUNTING split fills a table counts[M, K]; then the points are deleted.
Kept:      centres (M x d_z), counts (M x K), per-cell radius r_j, a far-away distance threshold.
Predict:   nearest centre -> counts -> alpha = alpha0 + counts -> mean, intervals, AU, EU.
Optional bias margin (Step C): B = L_hat * (||z - c_j|| + r_j) added to both ends of the interval.
"""
from __future__ import annotations
from typing import Iterable, Sequence, Tuple
import numpy as np
from scipy.stats import beta as beta_dist
from sklearn.cluster import MiniBatchKMeans


class CellsDirichlet:
    def __init__(self, n_classes: int, alpha0: float = 1.0, level: float = 0.90, far_quantile: float = 0.99):
        self.K, self.alpha0, self.level, self.far_quantile = n_classes, alpha0, level, far_quantile
        self.centres = None
        self.counts = None

    # ---------------- training ----------------
    def fit_centres(self, Z_embed: np.ndarray, M: int, seed: int = 0) -> "CellsDirichlet":
        """k-means on embedding-split vectors only (never on counting labels)."""
        km = MiniBatchKMeans(n_clusters=M, random_state=seed, n_init=3, batch_size=4096).fit(Z_embed)
        self.centres = km.cluster_centers_.astype(np.float64)
        self.counts = np.zeros((M, self.K), dtype=np.int64)
        self._rsum = np.zeros(M); self._dist_sample = []
        return self

    def nearest(self, Z: np.ndarray):
        d2 = (Z ** 2).sum(1)[:, None] - 2 * Z @ self.centres.T + (self.centres ** 2).sum(1)[None, :]
        j = np.argmin(d2, axis=1)
        return j, np.sqrt(np.maximum(d2[np.arange(len(Z)), j], 0.0))

    def count_stream(self, batches: Iterable[Tuple[np.ndarray, np.ndarray]], rng=None) -> "CellsDirichlet":
        """One pass over the counting split. Keeps counts, per-cell mean radius, and a small random
        sample of nearest-centre distances (scalars only) to set the far-away threshold."""
        rng = rng or np.random.default_rng(0)
        for Z, y in batches:
            j, dist = self.nearest(Z)
            np.add.at(self.counts, (j, y.astype(int)), 1)
            np.add.at(self._rsum, j, dist)
            if len(self._dist_sample) < 20000:
                self._dist_sample.extend(rng.choice(dist, size=min(len(dist), 500), replace=False).tolist())
        n = self.counts.sum(1)
        self.radius = np.where(n > 0, self._rsum / np.maximum(n, 1), 0.0)
        self.far_threshold = float(np.quantile(self._dist_sample, self.far_quantile))
        del self._rsum, self._dist_sample
        return self

    # ---------------- prediction ----------------
    def predict(self, Z: np.ndarray, L_hat: float | None = None) -> dict:
        j, dist = self.nearest(Z)
        far = dist > self.far_threshold
        c = np.where(far[:, None], 0, self.counts[j])
        alpha = self.alpha0 + c
        S = alpha.sum(1, keepdims=True); m = alpha / S
        q = (1 - self.level) / 2
        lo = beta_dist.ppf(q, alpha, S - alpha); hi = beta_dist.ppf(1 - q, alpha, S - alpha)
        B = np.zeros(len(Z))
        if L_hat is not None:
            B = np.where(far, 0.0, L_hat * (dist + self.radius[j]))
            lo = np.clip(lo - B[:, None], 0, 1); hi = np.clip(hi + B[:, None], 0, 1)
        AU = (S[:, 0] / (S[:, 0] + 1)) * (m * (1 - m)).sum(1)
        EU = (m * (1 - m)).sum(1) / (S[:, 0] + 1) + self.K * B ** 2
        return dict(cell=j, dist=dist, far=far, alpha=alpha, mean=m, lower=lo, upper=hi,
                    AU=AU, EU=EU, margin=B, n_in_cell=c.sum(1))

    def memory_floats(self) -> int:
        return int(self.centres.size + self.counts.size + len(self.radius) + 1)


def choose_M(Z_embed: np.ndarray, count_batches_factory, candidates: Sequence[int], n_classes: int,
             holdout_frac: float = 0.2, undersmooth: float = 2.0, seed: int = 0) -> Tuple[int, dict]:
    """Pick M: build centres for each candidate, count on (1-holdout) of the counting stream, score the
    held-out labels by log-likelihood of the cell Dirichlet mean, then multiply the best M by `undersmooth`.
    `count_batches_factory()` must return a fresh iterator over (Z, y) batches of the counting split."""
    rng = np.random.default_rng(seed)
    models = {M: CellsDirichlet(n_classes).fit_centres(Z_embed, M, seed) for M in candidates}
    ll = {M: 0.0 for M in candidates}
    held = []
    for Z, y in count_batches_factory():
        mask = rng.uniform(size=len(y)) < holdout_frac
        for M, mdl in models.items():
            j, _ = mdl.nearest(Z[~mask]); np.add.at(mdl.counts, (j, y[~mask]), 1)
        held.append((Z[mask], y[mask]))
    for Zh, yh in held:
        for M, mdl in models.items():
            j, _ = mdl.nearest(Zh)
            a = mdl.alpha0 + mdl.counts[j]
            ll[M] += np.log(a[np.arange(len(yh)), yh] / a.sum(1)).sum()
    best = max(ll, key=ll.get)
    return int(round(best * undersmooth)), ll


def sqrt_rule_M(N: int, m_scale: float) -> int:
    """Number of cells by the fixed rule M = round(m_scale * sqrt(N)), at least 2 (alternative to choose_M).
    m_scale is a fixed constant (cells per sqrt(N)), not a bias-to-noise ratio."""
    if N < 1 or m_scale <= 0:
        raise ValueError("need N >= 1 and m_scale > 0")
    return max(2, int(round(m_scale * np.sqrt(N))))
