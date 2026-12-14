"""Statistical drift and concept-drift detectors.

Data drift (covariate shift)     : PSI, KL divergence, Jensen-Shannon, KS, Chi-square
Prediction drift                 : PSI on the score distribution
Concept drift (P(y|x) changes)   : ADWIN-style adaptive windowing + Page-Hinkley
Performance drift                : rolling AUC / Brier with a control chart
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# distribution distances
# --------------------------------------------------------------------------- #
def _bin_edges(ref: np.ndarray, bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, qs))
    if len(edges) < 3:                       # near-constant feature
        edges = np.array([ref.min() - 1e-9, ref.max() + 1e-9])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _hist(x: np.ndarray, edges: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    counts, _ = np.histogram(x, bins=edges)
    p = counts / max(1, counts.sum())
    return np.clip(p, eps, None) / np.clip(p, eps, None).sum()


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 watch, >0.25 alarm."""
    e = _bin_edges(ref, bins)
    p, q = _hist(ref, e), _hist(cur, e)
    return float(np.sum((q - p) * np.log(q / p)))


def kl_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    e = _bin_edges(ref, bins)
    p, q = _hist(ref, e), _hist(cur, e)
    return float(np.sum(q * np.log(q / p)))


def jensen_shannon(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    e = _bin_edges(ref, bins)
    p, q = _hist(ref, e), _hist(cur, e)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def ks_test(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    s = stats.ks_2samp(ref, cur)
    return float(s.statistic), float(s.pvalue)


def chi2_test(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> tuple[float, float]:
    e = _bin_edges(ref, bins)
    o, _ = np.histogram(cur, bins=e)
    x, _ = np.histogram(ref, bins=e)
    expected = x / max(1, x.sum()) * max(1, o.sum())
    mask = expected > 5
    if mask.sum() < 2:
        return 0.0, 1.0
    s, p = stats.chisquare(o[mask], expected[mask])
    return float(s), float(p)


# --------------------------------------------------------------------------- #
@dataclass
class FeatureDrift:
    feature: str
    psi: float
    kl: float
    js: float
    ks_stat: float
    ks_p: float
    chi2_p: float

    @property
    def severity(self) -> str:
        # PSI bands are the primary signal; the KS p-value is only a
        # tie-breaker, and its threshold is tightened because at n>1000 a
        # p<0.05 test flags sampling noise as drift several times a month.
        if self.psi >= 0.25 or self.ks_p < 1e-6:
            return "ALARM"
        if self.psi >= 0.10 or self.ks_p < 1e-3:
            return "WATCH"
        return "stable"


def feature_drift_report(ref: np.ndarray, cur: np.ndarray,
                         names: list[str]) -> list[FeatureDrift]:
    out = []
    for i, n in enumerate(names):
        r, c = ref[:, i], cur[:, i]
        ks_s, ks_p = ks_test(r, c)
        _, chi_p = chi2_test(r, c)
        out.append(FeatureDrift(n, psi(r, c), kl_divergence(r, c),
                                jensen_shannon(r, c), ks_s, ks_p, chi_p))
    return sorted(out, key=lambda d: -d.psi)


# --------------------------------------------------------------------------- #
# concept drift on a streaming error signal
# --------------------------------------------------------------------------- #
class ADWIN:
    """Adaptive windowing: keeps a window of the error stream and cuts it
    whenever two sub-windows have significantly different means. Detects
    concept drift without a fixed window size."""

    def __init__(self, delta: float = 0.002, min_sub: int = 30,
                 max_window: int = 1000, check_every: int = 25):
        self.delta = delta
        self.min_sub = min_sub
        self.max_window = max_window      # bound memory and per-update cost
        self.check_every = check_every    # amortise the cut search
        self.window: list[float] = []
        self.drift_points: list[int] = []
        self.t = 0

    def update(self, value: float) -> bool:
        self.t += 1
        self.window.append(value)
        if len(self.window) > self.max_window:
            self.window = self.window[-self.max_window:]
        n = len(self.window)
        if n < 2 * self.min_sub or self.t % self.check_every:
            return False
        w = np.asarray(self.window)
        var = float(w.var()) + 1e-12
        for cut in range(self.min_sub, n - self.min_sub + 1, 5):
            n0, n1 = cut, n - cut
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps = np.sqrt(2.0 / m * var * np.log(2.0 / self.delta)) \
                + 2.0 / (3.0 * m) * np.log(2.0 / self.delta)
            if abs(w[:cut].mean() - w[cut:].mean()) > eps:
                self.window = self.window[cut:]      # drop the stale regime
                self.drift_points.append(self.t)
                return True
        return False


class PageHinkley:
    """Sequential change-point test on the mean of an error stream."""

    def __init__(self, delta: float = 0.005, threshold: float = 12.0):
        self.delta, self.threshold = delta, threshold
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.min_cum = 0.0

    def update(self, value: float) -> bool:
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.cum += value - self.mean - self.delta
        self.min_cum = min(self.min_cum, self.cum)
        if self.cum - self.min_cum > self.threshold:
            self.reset()
            return True
        return False
