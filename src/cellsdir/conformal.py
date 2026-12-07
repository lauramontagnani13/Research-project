"""Split conformal label sets with one threshold per region (regions = groups of cells, fixed before
calibration: k-means on the cell centres) plus one 'far' region. Score s(x, y) = 1 - U_y(x)."""
from __future__ import annotations
import numpy as np
from sklearn.cluster import KMeans


def _rank_quantile(scores: np.ndarray, a: float) -> float:
    n = len(scores); k = int(np.ceil((n + 1) * (1 - a)))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


class RegionConformal:
    def __init__(self, a: float = 0.1, n_regions: int = 25, seed: int = 0):
        self.a, self.R, self.seed = a, n_regions, seed

    def fit_regions(self, centres: np.ndarray) -> "RegionConformal":
        R = min(self.R, len(centres))
        self.cell_to_region = KMeans(n_clusters=R, random_state=self.seed, n_init=5).fit(centres).labels_
        self.far_region = R
        return self

    def region_of(self, out: dict) -> np.ndarray:
        return np.where(out["far"], self.far_region, self.cell_to_region[out["cell"]])

    def calibrate(self, out_cal: dict, y_cal: np.ndarray) -> "RegionConformal":
        s = 1 - out_cal["upper"][np.arange(len(y_cal)), y_cal]
        reg = self.region_of(out_cal)
        self.q_marginal = _rank_quantile(s, self.a)
        self.q = {r: _rank_quantile(s[reg == r], self.a) for r in np.unique(reg)}
        return self  # only thresholds are kept; delete the calibration data afterwards

    def sets(self, out: dict, per_region: bool = True) -> np.ndarray:
        if per_region:
            q = np.array([self.q.get(r, np.inf) for r in self.region_of(out)])
        else:
            q = np.full(len(out["cell"]), self.q_marginal)
        return (1 - out["upper"]) <= q[:, None]
