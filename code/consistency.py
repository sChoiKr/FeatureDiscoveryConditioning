"""Consistency versus reconstruction, and TopK versus threshold selection, with the decoder frozen at the truth.

usage: python consistency.py JSON-job OUTFILE
job: config (plane_line), kappa, seed, q (None = paper's data), gate (oracle | topk | threshold),
     encoder (free | consistent), solver (exact for the oracle gate, else sgd), epochs (60), lr (0.003)

The featurizer has one block per true feature (66 blocks for the plane and line), with the decoder frozen at the true
orthonormal bases.  Only the encoder is trained.  The encoder is linear without bias, so that every block is a linear map
A_j = U_j^T W_j, as in the theorem of Appendix "Condition and the reconstruction loss".  No input noise is added
during training.

  gate = oracle     the true active blocks of every point
  gate = topk       the 5 blocks of largest code norm (Vanilla BSF)
  gate = threshold  a learned threshold per block on the code norm, straight-through, mean L0 held at 5 by dual ascent
                    (the gate of the Group Lasso BSF, taken from its code)
  encoder = consistent   W_P = D_P + Z_P N, W_L = D_L + Z_L N with D the dual basis of [U_P; U_L] and N the projection
                         onto the orthogonal complement of V = P + L.  Then A_j U_i^T = delta_ij U_i^T for i, j in {P, L}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import methods as M
import scoring as S
from data_synth import Setup, active_sets, make_features

D, K_ACTIVE = 64, 5
N_TRAIN, N_VAL, N_TEST = 200_000, 20_000, 20_000
BATCH = 2048


def sample_parts(st, feats, nt, n, rng, q=None):
    """As data_synth.sample (same random sequence), but also returns the parts of x:
    configuration contribution pK, background contribution pT, and the noise level in the scaled units."""
    F = len(feats)
    if q is None:
        u = rng.random((n, F))
        rng.random(n)
        active = np.zeros((n, F), bool)
        np.put_along_axis(active, np.argsort(u, axis=1)[:, : st.k], True, axis=1)
    else:
        active = active_sets(st, F, nt, n, rng, q)
    noise = st.noise * rng.standard_normal((n, st.d))
    contrib, pT = [], np.zeros((n, st.d))
    for f, U in enumerate(feats):
        m = (rng.standard_normal((n, len(U))) * active[:, f:f + 1]) @ U
        if f < nt:
            contrib.append(m)
        else:
            pT += m
    scale = np.sqrt(st.d / (st.k * np.mean([len(U) for U in feats]) + st.d * st.noise ** 2))
    pK = np.sum(contrib, 0)
    f32 = lambda a: (a * scale).astype(np.float32)                                         # noqa: E731
    x = f32(noise + pK + pT)
    return dict(x=x, active=active, contrib=[f32(c) for c in contrib], pK=f32(pK), pT=f32(pT),
                sigma=float(st.noise * scale))


class Frozen(torch.nn.Module):
    """Decoder rows Udec (R, d) frozen; encoder rows W (R, d); row r belongs to block blk[r]."""

    def __init__(self, feats, nt, gate, encoder):
        super().__init__()
        U = np.concatenate(feats, 0)
        self.blk = torch.as_tensor(np.concatenate([[j] * len(f) for j, f in enumerate(feats)]))
        self.G = len(feats)
        self.register_buffer("Udec", torch.as_tensor(U, dtype=torch.float32))
        self.register_buffer("onehot", torch.nn.functional.one_hot(self.blk, self.G).float())     # (R, G)
        self.gate_kind, self.encoder_kind = gate, encoder
        self.rK = int(sum(len(f) for f in feats[:nt]))                                          # rows of P and L
        self.W = torch.nn.Parameter(torch.as_tensor(U, dtype=torch.float32).clone())           # tied (projection) init
        if encoder == "consistent":
            Mk = U[: self.rK]                                                                   # (3, d)
            Dual = np.linalg.solve(Mk @ Mk.T, Mk)                                               # Dual @ Mk.T = I
            N = np.eye(U.shape[1]) - Mk.T @ np.linalg.solve(Mk @ Mk.T, Mk)
            self.register_buffer("Dual", torch.as_tensor(Dual, dtype=torch.float32))
            self.register_buffer("N", torch.as_tensor(N, dtype=torch.float32))
            self.Z = torch.nn.Parameter(torch.zeros(self.rK, U.shape[1]))
        if gate == "threshold":
            gf = M.load_goodfire()
            self.gl = gf["group_lasso"].GroupLassoBSF(d=U.shape[1], n_groups=self.G, group_size=2, target_l0=K_ACTIVE)
            for p in ("W_dec", "W_enc", "b_enc"):                                               # only the gate is used
                delattr(self.gl, p)

    def enc(self):
        if self.encoder_kind == "consistent":
            return torch.cat([self.Dual + self.Z @ self.N, self.W[self.rK:]], 0)
        return self.W

    def forward(self, x, support=None):
        """Reconstruction, block mask (n, G), and the gate's penalty (threshold gate only)."""
        codes = x @ self.enc().t()                                                              # (n, R)
        gn = (codes ** 2 @ self.onehot).clamp_min(1e-12).sqrt()                                 # (n, G)
        penalty = 0.0
        if self.gate_kind == "oracle":
            mask = support.float()
        elif self.gate_kind == "topk":
            mask = torch.zeros_like(gn).scatter_(1, gn.topk(K_ACTIVE, dim=1).indices, 1.0)
        else:
            mask = self.gl.gate(gn)
            if self.training:
                l0 = float(mask.detach().sum(1).mean())
                penalty = float(self.gl.log_lambda.exp()) * mask.sum(1).mean()
                self.gl.dual_step(l0)
        rows = mask @ self.onehot.t()                                                           # (n, R)
        return (codes * rows) @ self.Udec, mask, penalty


@torch.no_grad()
def solve_exact(model, data):
    """Exact minimiser of the reconstruction loss on the training data for the oracle gate.

    With the true active blocks given, the loss is a convex quadratic in the encoder rows w_r:
    sum_s (u_r . u_s) E[m_r m_s x x^T] w_s = E[m_r (u_r . x) x].  For the consistent encoder, w_r = D_r + Q z_r for the
    rows of P and L, with Q an orthonormal basis of the orthogonal complement of V, and the system is solved in z."""
    X = data["x"].astype(np.float64)
    act = data["active"]
    U = model.Udec.double().numpy()
    blk = model.blk.numpy()
    R, d, G = U.shape[0], X.shape[1], model.G
    C = np.zeros((G, G, d, d))
    for j in range(G):
        Xj, Aj = X[act[:, j]], act[act[:, j]]
        for k in range(j, G):
            sel = Aj[:, k]
            if sel.any():
                C[j, k] = Xj[sel].T @ Xj[sel]
                C[k, j] = C[j, k]
    H = ((U @ U.T)[:, :, None, None] * C[blk][:, blk]).transpose(0, 2, 1, 3).reshape(R * d, R * d)
    del C
    b = np.zeros((R, d))
    for r in range(R):
        Xr = X[act[:, blk[r]]]
        b[r] = Xr.T @ (Xr @ U[r])
    b = b.reshape(-1)
    if model.encoder_kind == "free":
        w = np.linalg.solve(H + 1e-9 * np.trace(H) / len(H) * np.eye(len(H)), b).reshape(R, d)
        model.W.copy_(torch.as_tensor(w, dtype=torch.float32))
        return
    rK = model.rK
    Dual = model.Dual.double().numpy()
    Q = np.linalg.svd(model.N.double().numpy())[0][:, : d - rK]                                # basis of V^perp
    c = np.zeros((R, d))
    c[:rK] = Dual
    cols = [Q] * rK + [np.eye(d)] * (R - rK)
    T = np.zeros((R * d, sum(m.shape[1] for m in cols)))
    o = 0
    for r, m in enumerate(cols):
        T[r * d:(r + 1) * d, o:o + m.shape[1]] = m
        o += m.shape[1]
    Hr = T.T @ H @ T
    br = T.T @ (b - H @ c.reshape(-1))
    z = np.linalg.solve(Hr + 1e-9 * np.trace(Hr) / len(Hr) * np.eye(len(Hr)), br)
    w = (c.reshape(-1) + T @ z).reshape(R, d)
    model.Z.copy_(torch.as_tensor(w[:rK] - Dual, dtype=torch.float32))                        # rows lie in V^perp
    model.W[rK:] = torch.as_tensor(w[rK:], dtype=torch.float32)


def train(model, data, epochs, lr, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(data["x"])
    sup = torch.as_tensor(data["active"])
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = epochs * (len(x) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=25, final_div_factor=1e4)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x) - BATCH + 1, BATCH):
            idx = perm[i:i + BATCH]
            xh, _, pen = model(x[idx], sup[idx])
            loss = ((x[idx] - xh) ** 2).sum(1).mean() + pen
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()


@torch.no_grad()
def maps(model):
    """A_j = U_j^T W_j for every block, as (G, d, d) only for the configuration, plus the Gram table for ||A_S||_F^2."""
    W = model.enc().double()
    U = model.Udec.double()
    blk = model.blk.numpy()
    G = model.G
    # tr(A_j) = sum over rows r of j of <U_r, W_r>;  <A_j, A_k>_F = sum_{r in j, s in k} <U_r, U_s> <W_r, W_s>
    tr = np.zeros(G)
    np.add.at(tr, blk, (U * W).sum(1).numpy())
    Grow = ((U @ U.t()) * (W @ W.t())).numpy()                                                 # (R, R)
    oh = model.onehot.double().numpy()
    gram = oh.T @ Grow @ oh                                                                     # (G, G)
    return tr, gram


@torch.no_grad()
def theorem2(model, data, nt, seed=12345):
    """The split of Theorem 2 (Appendix A.3): loss = FE + NT + correction, with the background part of the signal.

    FE = E||(I - A_S) p||^2 with p the whole signal, NT = sigma^2 E||I - A_S||_F^2, and the correction
    2 E<(I - A_S) p, (I - A_S) sigma xi>, which vanishes if the support S is independent of the noise given p.
    Also: the share of points whose support changes when the noise is drawn again (S depends on xi), and pi_k on the
    featurizer's own support (probability that block k is the only block of the configuration that fires)."""
    x = torch.as_tensor(data["x"]).double()
    p = torch.as_tensor(data["pK"] + data["pT"]).double()
    e = x - p                                                                                   # sigma * xi
    sup = torch.as_tensor(data["active"])
    xh, mask, _ = model(x.float(), sup)
    rows = mask.double() @ model.onehot.double().t()
    W, U = model.enc().double(), model.Udec.double()

    def AS(v):
        return ((v @ W.t()) * rows) @ U

    rp, re = p - AS(p), e - AS(e)
    tr, gram = maps(model)
    m = mask.double().numpy()
    fro = D - 2 * m @ tr + np.einsum("ng,gh,nh->n", m, gram, m)
    e2 = torch.as_tensor(np.random.default_rng(seed).standard_normal(tuple(x.shape)) * data["sigma"])
    _, mask2, _ = model((p + e2).float(), sup)
    onK = m[:, :nt] > 0
    single = onK.sum(1) == 1
    return dict(loss=float(((x - xh.double()) ** 2).sum(1).mean()), FE=float((rp ** 2).sum(1).mean()),
                NT=data["sigma"] ** 2 * float(fro.mean()), corr=2 * float((rp * re).sum(1).mean()),
                support_changes=float((mask2 != mask).any(1).float().mean()),
                pi_own=[float((single & onK[:, k]).mean()) for k in range(nt)])


@torch.no_grad()
def decomposition(model, data):
    """Loss = FE + NT1 + NT2 + cross, with A_S taken at the gate's own support on every point."""
    x = torch.as_tensor(data["x"])
    xh, mask, _ = model(x, torch.as_tensor(data["active"]))
    mask = mask.double()
    rows = (mask @ model.onehot.double().t())                                                  # (n, R)
    W, U = model.enc().double(), model.Udec.double()

    def apply(v):                                                                               # A_S v per point
        v = torch.as_tensor(v).double()
        return ((v @ W.t()) * rows) @ U

    pK, pT = data["pK"], data["pT"]
    FE = float(((torch.as_tensor(pK).double() - apply(pK)) ** 2).sum(1).mean())
    NT1 = float(((torch.as_tensor(pT).double() - apply(pT)) ** 2).sum(1).mean())
    tr, gram = maps(model)
    m = mask.numpy()
    fro = D - 2 * m @ tr + np.einsum("ng,gh,nh->n", m, gram, m)                                 # ||I - A_S||_F^2
    NT2 = data["sigma"] ** 2 * float(fro.mean())
    loss = float(((x.double() - xh.double()) ** 2).sum(1).mean())
    return dict(loss=loss, FE=FE, NT1=NT1, NT2=NT2, cross=loss - FE - NT1 - NT2,
                l0=float(m.sum(1).mean()))


@torch.no_grad()
def consistency(model, feats, nt):
    """E_cons = sum_{i,j in K} ||A_j U_i^T - delta_ij U_i^T||_F^2, split into i = j and i != j."""
    W, Udec = model.enc().double().numpy(), model.Udec.double().numpy()
    blk = model.blk.numpy()
    diag = off = 0.0
    for j in range(nt):
        Aj = Udec[blk == j].T @ W[blk == j]                                                     # (d, d)
        for i in range(nt):
            Ui = feats[i].T                                                                     # (d, dim_i)
            e = float(((Aj @ Ui - (Ui if i == j else 0)) ** 2).sum())
            if i == j:
                diag += e
            else:
                off += e
    return dict(cons=diag + off, cons_diag=diag, cons_off=off)


@torch.no_grad()
def contribution_r2(model, data, nt):
    """R^2 of every feature of the configuration from its own block, where it is active alone and where together."""
    x = torch.as_tensor(data["x"])
    act = data["active"]
    _, mask, _ = model(x, torch.as_tensor(act))
    codes = x @ model.enc().t()
    out = {}
    onK = act[:, :nt].sum(1)
    for j in range(nt):
        r = (model.blk == j)
        est = ((codes[:, r] * mask[:, j:j + 1]) @ model.Udec[r]).numpy()
        for name, sel in (("alone", act[:, j] & (onK == 1)), ("together", act[:, j] & (onK == nt))):
            out[f"r2_{j}_{name}"] = S.r2(data["contrib"][j][sel], est[sel]) if sel.sum() > 1 else None
    return out


@torch.no_grad()
def firing(model, data, nt):
    """How often each block of the configuration fires on points where only one of the features is active."""
    x = torch.as_tensor(data["x"])
    act = data["active"]
    _, mask, _ = model(x, torch.as_tensor(act))
    mask = mask.numpy() > 0
    onK = act[:, :nt].sum(1)
    return {f"fire_{j}_on_{i}alone": float(mask[act[:, i] & (onK == 1), j].mean()) for j in range(nt) for i in range(nt)}


@torch.no_grad()
def as_candidates(model, data):
    """The model in the format of scoring.analyse: 2 code dimensions per block."""
    G = model.G
    blk = model.blk.numpy()
    slot = np.zeros(len(blk), int)
    for j in range(G):
        slot[blk == j] = 2 * j + np.arange((blk == j).sum())
    atoms = np.zeros((2 * G, D), np.float32)
    atoms[slot] = model.Udec.numpy()
    x_ref, act = data["x"], data["active"]

    def codes(y):
        assert y is x_ref
        yt = torch.as_tensor(y)
        with torch.no_grad():
            _, mask, _ = model(yt, torch.as_tensor(act))
            c = (yt @ model.enc().t()) * (mask @ model.onehot.t())
        out = np.zeros((len(y), 2 * G), np.float32)
        out[:, slot] = c.numpy()
        return out
    return dict(atoms=atoms, codes=codes, recon=None, units=np.repeat(np.arange(G), 2))


def gamma_bound(feats, nt, data, sigma, n=2000):
    """gamma^2 sigma^2 min_k pi_k kappa^2 of the theorem for the true arrangement (C = B), gamma over sampled T."""
    act = data["active"]
    onK = act[:, :nt].sum(1)
    pis = [float((act[:, k] & (onK == 1)).mean()) for k in range(nt)]
    V = np.linalg.qr(np.concatenate(feats[:nt], 0).T)[0]                                       # (d, dim V)
    g = 1.0
    for i in np.nonzero(onK == 1)[0][:n]:
        T = [f for f in np.nonzero(act[i])[0] if f >= nt]
        Q = np.linalg.qr(np.concatenate([feats[f] for f in T], 0).T)[0]
        g = min(g, np.linalg.svd(V - Q @ (Q.T @ V), compute_uv=False)[-1])
    kappa = 1 / np.linalg.svd(np.concatenate(feats[:nt], 0), compute_uv=False)[-1]
    return dict(gamma=float(g), min_pi=min(pis), kappa_true=float(kappa),
                bound=float(g ** 2 * sigma ** 2 * min(pis) * kappa ** 2))


def run(job):
    st = Setup(job.get("config", "plane_line"), job["kappa"], d=D)
    rng = np.random.default_rng(job["seed"])
    feats, nt = make_features(st, rng)
    q = job.get("q")
    train_d = sample_parts(st, feats, nt, N_TRAIN, rng, q)
    val = sample_parts(st, feats, nt, N_VAL, rng, q)                       # training distribution: decomposition
    test = sample_parts(st, feats, nt, N_TEST, rng)                         # paper's distribution: R^2, scoring
    model = Frozen(feats, nt, job["gate"], job["encoder"])
    res = dict(job, before=dict(**decomposition(model, val), **consistency(model, feats, nt),
                                **contribution_r2(model, test, nt)))
    if job.get("solver", "exact" if job["gate"] == "oracle" else "sgd") == "exact":
        solve_exact(model, train_d)
    else:
        train(model, train_d, job.get("epochs", 60), job.get("lr", 0.003), job["seed"])
    res["after"] = dict(**decomposition(model, val), **consistency(model, feats, nt),
                        **contribution_r2(model, test, nt), **firing(model, test, nt))
    res["after"]["thm2"] = theorem2(model, val, nt)
    res["after_paper_data"] = decomposition(model, test)
    res["scoring"] = S.analyse(as_candidates(model, test), test["x"], test["active"][:, :nt], feats[:nt],
                               test["contrib"], D)
    res["theorem"] = gamma_bound(feats, nt, val, val["sigma"])
    return res


if __name__ == "__main__":
    torch.set_num_threads(2)
    job, out = json.loads(sys.argv[1]), Path(sys.argv[2])
    res = run(job)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=float))
    tmp.rename(out)
