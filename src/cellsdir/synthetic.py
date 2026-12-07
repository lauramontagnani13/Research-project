"""Tasks with known eta. All return (Z, y, eta) with eta of shape (n, K)."""
import numpy as np


def toy2d(n, rng):
    """P1: Z uniform on [0,1]^2, K = 2, smooth eta."""
    Z = rng.uniform(0, 1, (n, 2))
    p1 = 0.5 + 0.4 * np.sin(2 * np.pi * Z[:, 0]) * np.cos(np.pi * (Z[:, 1] - 0.5))
    eta = np.stack([1 - p1, p1], 1)
    return Z, (rng.uniform(size=n) < p1).astype(int), eta


class Manifold:
    """P2: latent u in [0,1]^{d_int}, eta defined on u, embedded smoothly into R^{d_z}."""
    def __init__(self, d_int, d_z, seed=0):
        r = np.random.default_rng(seed)
        self.d_int, self.d_z = d_int, d_z
        self.W1 = r.normal(0, 1, (d_int, 32)); self.b1 = r.uniform(0, 2 * np.pi, 32)
        self.W2 = r.normal(0, 1, (32, d_z)) / np.sqrt(32)

    def sample(self, n, rng):
        U = rng.uniform(0, 1, (n, self.d_int))
        Z = np.cos(U @ self.W1 + self.b1) @ self.W2
        p1 = 0.5 + 0.4 * np.sin(2 * np.pi * U[:, 0]) * np.cos(np.pi * (U[:, 1 % self.d_int] - 0.5))
        return Z, (rng.uniform(size=n) < p1).astype(int), np.stack([1 - p1, p1], 1)


def batches(Z, y, size=4096):
    for s in range(0, len(y), size):
        yield Z[s:s + size], y[s:s + size]
