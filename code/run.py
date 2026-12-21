"""One training run.  usage: python run.py JSON-job OUTFILE
job: exp = synth | zoo, method (vanilla, grassmannian, group_lasso, sae, sasa), lr, seed, and
  synth (Experiments 1-3, 5): config (plane_line, three_lines, two_planes), kappa, blocks (128), init ("truth", optional)
  zoo   (Experiment 4)      : hard (0/1)
An SAE is evaluated twice: as it is, and with its directions clustered afterwards ("sae+cluster")."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import methods as M
import scoring as S
from data_synth import Setup, make_features, sample
from data_zoo import make_zoo

D = 64
N_TRAIN, N_VAL, N_TEST = 200_000, 20_000, 20_000
EPOCHS = {"synth": 60, "zoo": 300}
ZOO_BLOCKS = 300


def truth_init(features, x, active):
    """Vanilla BSF started at the truth: block f = true feature f, encoder = least squares on its coefficients."""
    coeffs = [[[], []] for _ in features]
    for i in np.random.default_rng(1).choice(len(x), 20_000, replace=False):
        on = np.nonzero(active[i])[0]
        c = np.linalg.lstsq(np.concatenate([features[f] for f in on], 0).T, x[i], rcond=None)[0]
        o = 0
        for f in on:
            coeffs[f][0].append(c[o:o + len(features[f])])
            coeffs[f][1].append(i)
            o += len(features[f])

    def init(m):
        with torch.no_grad():
            for f, U in enumerate(features):
                co, rows = np.array(coeffs[f][0], np.float64), np.array(coeffs[f][1])
                X = x[rows]
                W = np.linalg.solve(X.T @ X + 1e-3 * len(X) * np.eye(x.shape[1]), X.T @ co)      # (d, dim)
                for j in range(2):
                    g = 2 * f + j
                    if j < len(U):
                        m.W_dec[g] = torch.from_numpy(U[j]).float()
                        m.W_enc[:, g] = torch.from_numpy(W[:, j]).float()
                    else:
                        m.W_enc[:, g] = 0
                    m.b_enc[g] = 0
    return init


def candidates(model, method, n_clusters, seed):
    """The trained model, and for the SAE also its clustered directions."""
    yield method, model
    if method == "sae":
        yield "sae+cluster", dict(model, units=M.cluster_units(model["atoms"], n_clusters, seed))


def val_error(model, x):
    return float(((model["recon"](x) - x) ** 2).sum(1).mean())


def run_synth(job):
    st = Setup(job["config"], job["kappa"], d=D)
    rng = np.random.default_rng(job["seed"])
    features, nt = make_features(st, rng)           # the first nt features are the configuration under study
    x_train, active_train, _, _ = sample(st, features, nt, N_TRAIN, rng)
    x_val = sample(st, features, nt, N_VAL, rng)[0]
    test = sample(st, features, nt, N_TEST, rng)
    torch.manual_seed(job["seed"])
    init = truth_init(features, x_train, active_train) if job.get("init") == "truth" else None
    blocks = job.get("blocks", 128)
    model = M.fit(job["method"], x_train, blocks, st.k, job["lr"], EPOCHS["synth"], init)
    x, active, contrib, _ = test
    res = dict(job, val=val_error(model, x_val), oracle=S.oracle(features, nt, test))
    for name, m in candidates(model, job["method"], blocks, job["seed"]):
        res[name] = S.analyse(m, x, active[:, :nt], features[:nt], contrib, D)
    return res


def run_zoo(job):
    data = make_zoo(bool(job["hard"]), job["seed"])
    torch.manual_seed(job["seed"])
    model = M.fit(job["method"], data.x_train, ZOO_BLOCKS, 10, job["lr"], EPOCHS["zoo"])
    d = data.x_train.shape[1]
    frames = [np.linalg.qr(np.asarray(U, float).T)[0].T for U in data.frames]
    res = dict(job, val=val_error(model, data.x_val))
    for name, m in candidates(model, job["method"], ZOO_BLOCKS, job["seed"]):
        rows = []
        for group in data.groups:
            contrib = [(data.contrib[:, i] * np.sqrt(d)).astype(np.float32) for i in group]
            common = None
            if job["hard"]:
                U = [np.asarray(data.frames[i], float) for i in group]
                e0 = np.sum([u[0] for u in U], 0)
                common = (e0 / np.linalg.norm(e0), [r for u in U for r in u[1:]])
            rows.append(S.analyse(m, data.x_test, data.masks[:, group], [frames[i] for i in group], contrib, d, common))
        res[name] = rows
    return res


if __name__ == "__main__":
    torch.set_num_threads(2)
    job, out = json.loads(sys.argv[1]), Path(sys.argv[2])
    res = run_zoo(job) if job["exp"] == "zoo" else run_synth(job)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(out)
