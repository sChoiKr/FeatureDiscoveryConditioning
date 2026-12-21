"""The feature discovery methods. Each returns a fitted model as
    atoms (L, d), a function codes(x) -> (n, L), a function recon(x) -> (n, d), and unit labels (L,)
where a *unit* is what the method proposes as one feature (a block, a latent, or a cluster of latents).

 vanilla, grassmannian, group_lasso : official block-sparse featurizers (Fel et al.), blocks of dimension 2
 sae          : the official Vanilla featurizer with blocks of dimension 1, i.e. a TopK SAE with signed codes
 sae (clustered afterwards) : spectral clustering of the SAE directions (Engels et al.)
 sasa         : authors' group gate and nuclear-norm penalty (Dalili and Mahdavi); training loop as in their synthetic
                script (Adam, constant learning rate, decoder rows normalised, no auxiliary loss)
"""
import contextlib
import dataclasses
import importlib
import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parents[1]
BSF_DIR = ROOT / "third_party" / "goodfire_bsf"                                      # unmodified, commit 219f121


def load_goodfire():
    """einops is not installed: provide the five reshapes the code uses."""
    def rearrange(x, pattern, **k):
        if pattern == "(g s) d -> g s d":
            return x.reshape(k["g"], k["s"], x.shape[-1])
        if pattern == "g s d -> (g s) d":
            return x.reshape(-1, x.shape[-1])
        if pattern == "n g s -> n (g s)":
            return x.reshape(x.shape[0], -1)
        if pattern == "n (g s) -> n g s":
            return x.reshape(x.shape[0], k["g"], k["s"])
        if pattern == "g d s -> (g s) d":
            return x.permute(0, 2, 1).reshape(-1, x.shape[1])
        raise ValueError(pattern)
    sys.modules["einops"] = types.ModuleType("einops")
    sys.modules["einops"].rearrange = rearrange
    pkg = types.ModuleType("gfbsf")
    pkg.__path__ = [str(BSF_DIR)]
    sys.modules["gfbsf"] = pkg
    return {n: importlib.import_module("gfbsf." + n) for n in ("vanilla", "grassmannian", "group_lasso", "train")}


def load_sasa():
    """sae_lens is not installed: the base classes are stubbed, only the authors' functions are used."""
    class Base:
        def __class_getitem__(cls, item):
            return cls

    @dataclasses.dataclass
    class Cfg:
        pass
    stub = types.ModuleType("sae_lens.saes.sae")
    stub.SAE = stub.TrainingSAE = Base
    stub.SAEConfig = stub.TrainingSAEConfig = Cfg
    stub.TrainStepInput = stub.TrainStepOutput = Base
    for name in ("sae_lens", "sae_lens.saes"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["sae_lens.saes.sae"] = stub
    spec = importlib.util.spec_from_file_location("sasa_model", ROOT / "third_party" / "sasa" / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sasa_model"] = mod
    spec.loader.exec_module(mod)
    return mod


BATCH = 2048


def fit_goodfire(kind, x, blocks, size, l0, lr, epochs, init=None):
    gf = load_goodfire()
    d = x.shape[1]
    if kind in ("vanilla", "sae"):
        m = gf["vanilla"].VanillaBSF(d=d, n_groups=blocks, group_size=size, l0=l0)
    elif kind == "grassmannian":
        m = gf["grassmannian"].GrassmannianBSF(d=d, n_groups=blocks, group_size=size, l0=l0)
    else:
        m = gf["group_lasso"].GroupLassoBSF(d=d, n_groups=blocks, group_size=size, target_l0=l0)
    if init is not None:
        init(m)
    with contextlib.redirect_stdout(io.StringIO()):
        gf["train"].train(m, x, epochs=epochs, lr=lr, device="cpu", log_every=10 ** 9)
    m.eval()
    with torch.no_grad():
        atoms = m.decoder_atoms().detach().numpy().copy()

    def codes(y):
        with torch.no_grad():
            return m.encode(torch.from_numpy(y)).reshape(len(y), -1).numpy()

    def recon(y):
        with torch.no_grad():
            return m(torch.from_numpy(y))[0].numpy()
    return dict(atoms=atoms, codes=codes, recon=recon, units=np.repeat(np.arange(blocks), size))


def fit_sasa(x, blocks, size, l0, lr, epochs, nuclear=0.5):
    sm = load_sasa()
    x = torch.as_tensor(x, dtype=torch.float32)
    n, d = x.shape
    W = torch.randn(blocks * size, d)
    W /= W.norm(dim=1, keepdim=True)
    Wd = W.clone().requires_grad_()
    We = W.t().clone().requires_grad_()
    be = torch.zeros(blocks * size, requires_grad=True)
    bd = torch.zeros(d, requires_grad=True)

    def encode(y):
        g = ((y - bd) @ We + be).view(-1, blocks, size)
        return (g * sm.topk_group_mask(g.norm(dim=-1), l0).unsqueeze(-1)).reshape(len(y), -1)

    opt = torch.optim.Adam([Wd, We, be, bd], lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n - BATCH + 1, BATCH):
            xb = x[perm[i:i + BATCH]]
            with torch.no_grad():
                Wd /= Wd.norm(dim=1, keepdim=True).clamp(min=1e-8)
            mse = ((encode(xb) @ Wd + bd - xb) ** 2).sum(1).mean()
            enc_rows = We.view(d, blocks, size).permute(1, 2, 0)
            nuc = sm.composition_nuclear_norm(enc_rows, Wd.view(blocks, size, d)).mean()
            opt.zero_grad()
            (mse + nuclear * nuc).backward()
            opt.step()

    with torch.no_grad():
        Wd /= Wd.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def codes(y):
        with torch.no_grad():
            return encode(torch.from_numpy(y)).numpy()

    def recon(y):
        with torch.no_grad():
            return (encode(torch.from_numpy(y)) @ Wd + bd).numpy()
    return dict(atoms=Wd.detach().numpy().copy(), codes=codes, recon=recon, units=np.repeat(np.arange(blocks), size))


def fit(method, x, blocks, l0, lr, epochs, init=None):
    """Blocks of dimension 2.  The SAE gets the same number of directions and of active code dimensions."""
    if method == "sae":
        return fit_goodfire("sae", x, blocks * 2, 1, l0 * 2, lr, epochs)
    if method == "sasa":
        return fit_sasa(x, blocks, 2, l0, lr, epochs)
    return fit_goodfire(method, x, blocks, 2, l0, lr, epochs, init=init)


def cluster_units(atoms, n_clusters, seed=0):
    """Spectral clustering of the dictionary directions with angular similarity (Engels et al.), using |cos| because
    the codes are signed."""
    A = atoms / np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-12)
    S = 1 - np.arccos(np.clip(np.abs(A @ A.T), 0, 1)) / (np.pi / 2)          # 0 orthogonal, 1 parallel
    np.fill_diagonal(S, 0)
    deg = np.maximum(S.sum(1), 1e-12)
    L = np.eye(len(S)) - S / np.sqrt(np.outer(deg, deg))
    vec = np.linalg.eigh(L)[1][:, :n_clusters]
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    return kmeans2(vec, n_clusters, minit="++", seed=seed, iter=100)[1]
