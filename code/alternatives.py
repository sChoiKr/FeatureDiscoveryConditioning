"""Consistent featurizers on the true and on better-conditioned arrangements, with the real background (plane and line).

usage: python alternatives.py JSON-job OUTFILE        job: kappa, seed, q (None = paper's data)

This is the example after Theorem 2 (Appendix A.3), with the isotropic noise replaced by the background of
Experiment 1.  Every featurizer is linear, A_j = U_j^T W_j, with decoder rows U_j fixed and the encoder W_j the exact
minimiser of the reconstruction loss on the 200,000 training points.  The support of every featurizer is a fixed
function of the true active set (so it depends on the data only through the signal p, as the theorem assumes).

  true, consistent    recovered arrangement (P, L), consistent on V = P + L             (model A of the consistency runs)
  true, free          recovered arrangement (P, L), encoder unconstrained               (model B)
  tilted, t           recovered arrangement (P, L_phi), L_phi in P + L with condition number kappa_C = kappa^t,
                      consistent on V; the block of L_phi fires where L is active
  merged              the block of P fires where P or L is active, the block of L never; encoder unconstrained
The background blocks are true blocks with unconstrained encoders in every featurizer.
Reports loss = FE + NT + correction as in Theorem 2, kappa_C, pi_k and gamma on the featurizer's own blocks and
support, the lower bound, and R^2 of the contributions of P and L."""
import json
import sys
from pathlib import Path

import numpy as np

import scoring as S
from consistency import N_TRAIN, N_VAL, sample_parts
from data_synth import Setup, make_features

D = 64
TILTS = (0.8, 0.6, 0.4, 0.2, 0.0)


def pair_cov(X, act):
    """C[j, k] = sum over points where blocks j and k both fire of x x^T."""
    G = act.shape[1]
    C = np.zeros((G, G, D, D))
    for j in range(G):
        Xj, Aj = X[act[:, j]], act[act[:, j]]
        for k in range(j, G):
            sel = Aj[:, k]
            if sel.any():
                C[j, k] = Xj[sel].T @ Xj[sel]
                C[k, j] = C[j, k]
    return C


def solve(U, blk, C, rK=0):
    """Exact least-squares encoder rows for decoder rows U (R, d); consistent on the first rK rows if rK > 0."""
    R = U.shape[0]
    H = ((U @ U.T)[:, :, None, None] * C[blk][:, blk]).transpose(0, 2, 1, 3).reshape(R * D, R * D)
    b = np.stack([C[blk[r], blk[r]] @ U[r] for r in range(R)]).reshape(-1)
    ridge = 1e-9 * np.trace(H) / len(H)
    if rK == 0:
        return np.linalg.solve(H + ridge * np.eye(len(H)), b).reshape(R, D)
    M = U[:rK]
    Dual = np.linalg.solve(M @ M.T, M)                                  # rows in V with Dual M^T = I
    Q = np.linalg.svd(np.eye(D) - M.T @ np.linalg.solve(M @ M.T, M))[0][:, : D - rK]   # basis of V^perp
    k = rK * D
    Tk = np.kron(np.eye(rK), Q)                                         # (rK d, rK (d - rK))
    c = Dual.reshape(-1)
    bp = b - H[:, :k] @ c
    Hkk, Hko, Hoo = H[:k, :k], H[:k, k:], H[k:, k:]
    top = np.hstack([Tk.T @ Hkk @ Tk, Tk.T @ Hko])
    bot = np.hstack([Hko.T @ Tk, Hoo])
    Hr = np.vstack([top, bot])
    del H, Hkk, Hko, Hoo, top, bot
    z = np.linalg.solve(Hr + ridge * np.eye(len(Hr)), np.concatenate([Tk.T @ bp[:k], bp[k:]]))
    nK = rK * (D - rK)
    W = np.concatenate([c + Tk @ z[:nK], z[nK:]]).reshape(R, D)
    return W


def evaluate(U, W, blk, G, val, mask, nt, K_blocks):
    """Theorem 2's split, pi_k, gamma and R^2 for a featurizer with fixed support mask (n, G)."""
    x, p = val["x"].astype(np.float64), (val["pK"] + val["pT"]).astype(np.float64)
    e = x - p                                                           # sigma * xi
    oh = np.eye(G)[blk]                                                 # (R, G)
    rows = mask.astype(np.float64) @ oh.T                               # (n, R)

    def AS(v):
        return ((v @ W.T) * rows) @ U

    rp, re = p - AS(p), e - AS(e)
    loss = float(((x - AS(x)) ** 2).sum(1).mean())
    FE = float((rp ** 2).sum(1).mean())
    tr = np.zeros(G)
    np.add.at(tr, blk, (U * W).sum(1))
    gram = oh.T @ ((U @ U.T) * (W @ W.T)) @ oh
    m = mask.astype(np.float64)
    fro = D - 2 * m @ tr + np.einsum("ng,gh,nh->n", m, gram, m)
    NT = val["sigma"] ** 2 * float(fro.mean())
    corr = 2 * float((rp * re).sum(1).mean())
    # recovered blocks: images of A_j; pi_k and gamma on the featurizer's own support and blocks
    img = []
    for j in range(G):
        A = U[blk == j].T @ W[blk == j]
        s, Uu = np.linalg.svd(A)[1], np.linalg.svd(A)[0]
        r = int((s > 1e-6 * max(s[0], 1e-30)).sum())
        img.append(Uu[:, :r])
    onK = mask[:, K_blocks]
    single = onK.sum(1) == 1
    pis = [float((single & onK[:, i]).mean()) for i in range(len(K_blocks))]
    out = dict(loss=loss, FE=FE, NT=NT, corr=corr, pi=pis, b=len(K_blocks))
    if len(K_blocks) >= 2 and min(pis) > 0:
        Uc = np.concatenate([img[j] for j in K_blocks], 1)
        kappa_C = float(1 / np.linalg.svd(Uc, compute_uv=False)[-1])
        V = np.linalg.qr(Uc)[0]
        g = 1.0
        for i in np.nonzero(single)[0][:1000]:
            T = [f for f in np.nonzero(mask[i])[0] if f not in K_blocks and img[f].shape[1]]
            Qt = np.linalg.qr(np.concatenate([img[f] for f in T], 1))[0]
            g = min(g, np.linalg.svd(V - Qt @ (Qt.T @ V), compute_uv=False)[-1])
        out.update(kappa_C=kappa_C, gamma=float(g), bound=float(g ** 2 * val["sigma"] ** 2 * min(pis) * kappa_C ** 2))
    # R^2 of the true contributions of P and L from the block that serves them, where they are alone
    act = val["active"]
    alone = act[:, :nt].sum(1) == 1
    for i, name in enumerate(("P", "L")):
        sel = act[:, i] & alone
        j = int(np.argmax(mask[sel].mean(0)[:nt]))                       # block of the configuration serving it
        r = blk == j
        est = ((x[sel] @ W[r].T) * mask[sel][:, j:j + 1]) @ U[r]
        out[f"r2_{name}"] = S.r2(val["contrib"][i][sel], est)
    return out


def run(job):
    st = Setup("plane_line", job["kappa"], d=D)
    rng = np.random.default_rng(job["seed"])
    feats, nt = make_features(st, rng)
    q = job.get("q")
    tr = sample_parts(st, feats, nt, N_TRAIN, rng, q)
    val = sample_parts(st, feats, nt, N_VAL, rng, q)
    G = len(feats)
    X = tr["x"].astype(np.float64)
    U0 = np.concatenate(feats, 0).astype(np.float64)
    blk = np.concatenate([[j] * len(f) for j, f in enumerate(feats)])
    rK = 3
    res = dict(job, sigma=val["sigma"], kappa_true=float(1 / np.linalg.svd(np.concatenate(feats[:nt], 0),
                                                                          compute_uv=False)[-1]), variants={})
    C = pair_cov(X, tr["active"])
    res["variants"]["true, consistent"] = evaluate(U0, solve(U0, blk, C, rK), blk, G, val, val["active"], nt, [0, 1])
    res["variants"]["true, free"] = evaluate(U0, solve(U0, blk, C), blk, G, val, val["active"], nt, [0, 1])
    # tilted: L_phi = cos(phi) u + sin(phi) w with u the unit projection of L onto P and w its unit normal part
    Pb, l = feats[0], feats[1][0]
    proj = Pb.T @ (Pb @ l)
    u = proj / np.linalg.norm(proj)
    w = (l - proj) / np.linalg.norm(l - proj)
    for t in TILTS if job["kappa"] > 1 else ():
        kc = job["kappa"] ** t
        cphi = 1 - 1 / kc ** 2
        lphi = cphi * u + np.sqrt(max(1 - cphi ** 2, 0)) * w
        U = U0.copy()
        U[2] = lphi
        res["variants"][f"tilted, kappa_C = kappa^{t:g}"] = dict(
            evaluate(U, solve(U, blk, C, rK), blk, G, val, val["active"], nt, [0, 1]), t=t, kappa_C_target=kc)
    del C
    def merge(a):
        a = a.copy()
        a[:, 0] |= a[:, 1]
        a[:, 1] = False
        return a
    Cm = pair_cov(X, merge(tr["active"]))
    res["variants"]["merged"] = evaluate(U0, solve(U0, blk, Cm), blk, G, val, merge(val["active"]), nt, [0])
    return res


if __name__ == "__main__":
    job, out = json.loads(sys.argv[1]), Path(sys.argv[2])
    res = run(job)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=float))
    tmp.rename(out)
