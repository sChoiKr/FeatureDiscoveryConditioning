"""Synthetic data of Experiments 1-3 (and 5).

x = s * (sum of the K active features + noise), s fixed so that E|x|^2 = d.
The first features are the targets (the configuration under study), the others are random lines and planes.
Every sample has exactly K active features; coefficients are standard Gaussian.
"""
from dataclasses import dataclass

import numpy as np


def theta_of_kappa(kappa):
    """kappa = 1 / sqrt(1 - cos theta)."""
    return float(np.arccos(1.0 - 1.0 / kappa ** 2))


def targets(config, kappa, d, rng):
    """Orthonormal frames (dim, d) of the configuration."""
    e = np.linalg.qr(rng.standard_normal((d, 4)))[0].T
    th = theta_of_kappa(kappa)
    c, s = np.cos(th), np.sin(th)
    if config == "plane_line":                      # Experiment 1: plane P, line L
        return [e[:2], (c * e[0] + s * e[2])[None]]
    if config == "three_lines":                     # Experiment 2: L3 projects onto the diagonal of L1, L2
        return [e[0:1], e[1:2], (c * (e[0] + e[1]) / np.sqrt(2) + s * e[2])[None]]
    if config == "two_planes":                      # Experiment 3: P1 = <e1, e2>, P2 = <e3, rho>
        return [e[:2], np.stack([e[2], c * e[0] + s * e[3]])]
    raise ValueError(config)


@dataclass
class Setup:
    config: str
    kappa: float
    d: int = 64
    n_lines: int = 32
    n_planes: int = 32
    k: int = 5
    noise: float = 0.01


def make_features(st, rng):
    T = targets(st.config, st.kappa, st.d, rng)
    feats = list(T)
    for dim in [1] * st.n_lines + [2] * st.n_planes:
        feats.append(np.linalg.qr(rng.standard_normal((st.d, dim)))[0].T)
    return feats, len(T)


def active_sets(st, F, nt, n, rng, q):
    """Active sets with controlled co-activation of the configuration (training data of the co-activation check).

    q is the probability that the configuration's features are active *together*, given that any of them is active.
    A point contains the configuration with probability c; then all nt features are active with probability q, and
    otherwise exactly one of them, chosen uniformly.  c is set so that every feature keeps the marginal frequency k/F
    of the paper's data:  c * (q + (1 - q) / nt) = k / F.  The remaining slots are filled uniformly with background
    features, so every point has exactly k active features.  q = 0: never together; q = 1: always together."""
    p = st.k / F
    c = p / (q + (1 - q) / nt)
    assert c <= 1 and st.k >= nt
    has = rng.random(n) < c
    together = has & (rng.random(n) < q)
    single = has & ~together
    active = np.zeros((n, F), bool)
    active[together, :nt] = True
    active[np.nonzero(single)[0], rng.integers(0, nt, single.sum())] = True
    fill = st.k - active[:, :nt].sum(1)                                   # background slots per point
    order = np.argsort(rng.random((n, F - nt)), axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(F - nt)[None].repeat(n, 0), axis=1)
    active[:, nt:] = rank < fill[:, None]
    return active


def coactivation(active, nt):
    """Share of the points containing a configuration feature in which all of them are active (the q of the data)."""
    a = active[:, :nt]
    return float(a.all(1).sum() / max(a.any(1).sum(), 1))


def sample(st, feats, nt, n, rng, q=None):
    """x, all active features, target contributions, scale.  q = None: the paper's data (uniform active sets)."""
    F = len(feats)
    if q is None:
        u = rng.random((n, F))
        rng.random(n)                       # unused draw; keeps the random sequence of the runs in the paper
        active = np.zeros((n, F), bool)
        np.put_along_axis(active, np.argsort(u, axis=1)[:, : st.k], True, axis=1)
    else:
        active = active_sets(st, F, nt, n, rng, q)
    x = st.noise * rng.standard_normal((n, st.d))
    contrib = []
    for f, U in enumerate(feats):
        m = (rng.standard_normal((n, len(U))) * active[:, f:f + 1]) @ U
        x += m
        if f < nt:
            contrib.append(m)
    scale = np.sqrt(st.d / (st.k * np.mean([len(U) for U in feats]) + st.d * st.noise ** 2))
    return (x * scale).astype(np.float32), active, [(m * scale).astype(np.float32) for m in contrib], float(scale)
