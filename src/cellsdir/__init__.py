"""Rate-matched local Dirichlet from cell counts (no stored training points)."""
from .cells import CellsDirichlet, choose_M
from .conformal import RegionConformal
__all__ = ["CellsDirichlet", "choose_M", "RegionConformal"]
