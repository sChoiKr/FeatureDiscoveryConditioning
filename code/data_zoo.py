"""Data of Experiment 4: 162 shapes of dimension 1-3 placed in R^128; every point is the sum of 10 of them plus noise.
In the hard version 4 groups of 6 shapes nearly share a line.

The order of the calls to the random number generator determines the data; do not reorder."""
from dataclasses import dataclass

import numpy as np

D, L0, NOISE = 128, 10, 0.01
SHIFT = 0.01                       # standard deviation of the entries of the shift of every shape
THETA = 0.01                       # angle to the common line in the hard version
N_TRAIN, N_VAL, N_TEST = 25_000, 5_000, 5_000
TAU = 2 * np.pi


def angle(n):
    return np.random.uniform(0, TAU, n)


def segment(n):
    return np.random.uniform(0, 1, n)[:, None]


def circle(n):
    t = angle(n)
    return np.stack([np.cos(t), np.sin(t)], -1)


def sphere(n):
    phi = np.arccos(np.random.uniform(-1, 1, n))
    t = angle(n)
    return np.stack([np.sin(phi) * np.cos(t), np.sin(phi) * np.sin(t), np.cos(phi)], -1)


def torus(n):
    t, s = angle(n), angle(n)
    return np.stack([(2 + 0.5 * np.cos(s)) * np.cos(t), (2 + 0.5 * np.cos(s)) * np.sin(t), 0.5 * np.sin(s)], -1)


def mobius(n):
    phi = angle(n)
    t = np.random.uniform(-0.25, 0.25, n)
    r = 1 + t * np.cos(phi / 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), t * np.sin(phi / 2)], -1)


def swiss_roll(n):
    a, b = 1.5 * np.pi, 3.0 * np.pi
    t = np.sqrt(np.random.uniform(0, 1, n) * (b ** 2 - a ** 2) + a ** 2)
    h = np.random.uniform(0, 3.0, n)
    return np.stack([t * np.cos(t), h, t * np.sin(t)], -1)


def helix(n):
    t = np.random.uniform(0, 3 * TAU, n)
    return np.stack([np.cos(t), np.sin(t), 0.3 * t], -1)


def disc(n):
    r = np.sqrt(np.random.uniform(0, 1, n))
    t = angle(n)
    return np.stack([r * np.cos(t), r * np.sin(t)], -1)


def astroid(n):
    t = angle(n)
    return np.stack([np.cos(t) ** 3, np.sin(t) ** 3], -1)


def elliptope(n):
    """Boundary of the elliptope of 3 x 3 correlation matrices, uniform in the two angles."""
    t = np.random.uniform(0, TAU, (n, 2))
    return np.stack([np.cos(t[:, 0]), np.cos(t[:, 1]), np.cos(t[:, 0] - t[:, 1])], -1)


DIM = {segment: 1, circle: 2, disc: 2, astroid: 2, sphere: 3, torus: 3, mobius: 3, swiss_roll: 3, helix: 3, elliptope: 3}


def shapes():
    """45 curved shapes, 105 segments, 6 astroids, 6 elliptopes."""
    kinds = [circle, sphere, torus, mobius, swiss_roll, helix, disc]
    curved = [kinds[i % len(kinds)] for i in np.random.default_rng(0).permutation(45)]
    return curved + [segment] * 105 + [astroid] * 6 + [elliptope] * 6


@dataclass
class Zoo:
    x_train: np.ndarray            # all points are scaled such that E|x|^2 = D on the training data
    x_val: np.ndarray
    x_test: np.ndarray
    contrib: np.ndarray            # (test points, shapes, D): contribution of every shape, without the factor sqrt(D)
    masks: np.ndarray              # (test points, shapes): which shapes are active
    frames: list                   # the linear map of every shape, (dim, D)
    groups: list                   # the 4 x 6 shapes that nearly share a line (in the easy version they do not)


def make_zoo(hard, seed):
    kinds = shapes()
    np.random.seed(42 + seed)
    frames, centres, scales, shifts = [], [], [], []
    for f in kinds:
        z = f(50_000)
        centre = z.mean(0)
        centres.append(centre)
        scales.append(1.0 / np.sqrt(((z - centre) ** 2).sum(1).mean()))
        frames.append(np.linalg.qr(np.random.randn(D, DIM[f]))[0].T.astype(np.float32))
        shifts.append((np.random.randn(D) * SHIFT).astype(np.float32))

    curved = [i for i, f in enumerate(kinds) if f is not segment]
    segments = [i for i, f in enumerate(kinds) if f is segment]
    groups = [curved[5 * j:5 * j + 5] + [segments[j]] for j in range(4)]
    if hard:                       # frame of a member: (cos th e0 + sin th u, its other directions), all orthonormal
        n = sum(1 + sum(DIM[kinds[i]] for i in g) for g in groups)
        q = np.linalg.qr(np.random.RandomState(2000 + seed).standard_normal((D, n)))[0].T
        o = 0
        for g in groups:
            e0 = q[o]
            o += 1
            for i in g:
                k = DIM[kinds[i]]
                first = np.cos(THETA) * e0 + np.sin(THETA) * q[o]
                frames[i] = np.concatenate([first[None], q[o + 1:o + k]]).astype(np.float32)
                o += k

    def sample(n):
        priorities = np.random.random((n, len(kinds)))
        chosen = np.argsort(priorities, axis=1)[:, :L0]
        masks = np.zeros((n, len(kinds)), bool)
        np.put_along_axis(masks, chosen, True, axis=1)
        contrib = np.zeros((n, len(kinds), D), np.float32)
        x = np.zeros((n, D), np.float32)
        for i, f in enumerate(kinds):
            on = np.nonzero(masks[:, i])[0]
            if len(on):
                z = (f(len(on)) - centres[i]) * scales[i]
                c = (z @ frames[i] + shifts[i]).astype(np.float32)
                contrib[on, i] = c
                x[on] += c
        x += (np.random.randn(n, D) * NOISE).astype(np.float32)
        return x, contrib, masks

    np.random.seed(100 * seed)
    x = sample(N_TRAIN + N_VAL)[0]
    np.random.seed(100 * seed + 1)
    xt, contrib, masks = sample(N_TEST)
    norm = float(np.sqrt((x ** 2).sum(-1).mean()))
    s = float(np.sqrt(D))
    train = (x / norm).astype(np.float32)
    test = (xt / norm).astype(np.float32)
    return Zoo(train[:N_TRAIN] * s, train[N_TRAIN:] * s, (test * np.sqrt(D)).astype(np.float32),
               contrib / norm, masks, frames, groups)
