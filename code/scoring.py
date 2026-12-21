"""Evaluation (the only place where the true features are used).

A *candidate* is what a method proposes as one feature: a block, an SAE direction, or a cluster of directions.
  matched   the candidate with the best R^2 for a feature, on the points where the feature is active
  reacts    it fires at least 25 percentage points more often when the feature is the only active one of the
            configuration than when none of them is
  contains  it holds at least 90 % of the feature's space
  shared    it reacts to two or more features
  merged    (falsely) a shared candidate is the matched candidate of two of the features it reacts to
  split     (falsely) a shared candidate is matched to at most one feature, or a feature is contained in no single
            reacting candidate but in several together (not counted if the candidates are too small for the feature)
  correct   no shared candidate, no divided feature, every feature contained in its matched candidate
  kappa     condition number of the recovered arrangement: every candidate that is the matched candidate of a feature
            or reacts to one, each counted once and taken as a whole.  The space of a candidate is the span of its
            outputs (directions with singular value below 0.1 of the largest are not counted as used)
"""
import numpy as np


def r2(true, est):
    true = np.asarray(true, dtype=np.float64)
    est = np.asarray(est, dtype=np.float64)

    if len(true) <2:
        return np.nan

    ss_tot = (
        (true-true.mean(0))**2
    ).sum()

    if ss_tot <= 0:
        return np.nan

    ss_res = (
        (true - est) **2
    ).sum()

    return float(1 - ss_res/ ss_tot)


def kappa_of(frames, d, rank_tol=1e-12):
    """Absolute condition number of the addition map:
    1 / sigma_min of the stacked orthonormal bases 
    (each (dim, d)); with a singular-value floor of 1e-12.
    """

    frames = [
        np.asarray(U, dtype=np.float64) 
        for U in frames 
        if len(U) > 0
    ]
    #No recovered nonzero subspace.
    if not frames:
        return None
        
    M = np.concatenate(frames, axis=0)

    if len(M) > d:
        return float("inf")

    sigma_min=np.linalg.svd(
        M, compute_uv=False
    )[-1]

    if sigma_min <= rank_tol:
        return float("inf")
        
    return float(1.0 / sigma_min)

def reported_kappa(kappa, cap=1e6):
    if kappa is None:
        return None
    return min(kappa, cap)

def span_of(rows, tol=1e-6):
    """Orthonormal basis of the numerical row span."""
    rows = np.asarray(rows, dtype=np.float64)

    if rows.shape[0] == 0:
        return np.empty((0, rows.shape[1]))
        
    _, s, Vt = np.linalg.svd(
        rows, 
        full_matrices=False
    )

    if len(s)== 0 or s[0] == 0:
        return np.empty((0, rows.shape[1]))

    return Vt[s > tol * s[0]]
    


def used_span(out, tol=0.1):
    """Effective span of centered decoded outputs."""
    Y = np.asarray(out, dtype=np.float64)

    if Y.shape[0] < 2:
        return np.empty((0, Y.shape[1]))

    return span_of(
        Y - Y.mean(0),
        tol=tol
    )
    #candidates without output variation to be rank 0

def unit_tables(model):
    """The code dimensions of every candidate."""
    members = [np.nonzero(model["units"] == u)[0] for u in range(int(model["units"].max()) + 1)]
    return [m for m in members if len(m)]


def matched(model, members, Z, on, contrib):
    """Best single candidate for a feature: (index, R^2) on the samples where the feature is active."""
    Za = Z[on]
    best, score = -1, -np.inf
    target = contrib[on]
    for u, m in enumerate(members):
        z = Za[:, m]
        if not np.any(z):
            continue
        s = r2(target, z @ model["atoms"][m])
        if np.isfinite(s) and s > score:
            best, score = u, s
    return best, score


def share(span, B):
    """Part of the space B that lies in span."""
    return float(((span @ B.T) ** 2).sum() / len(B))


def analyse(model, x, active, features, contrib, d, common=None):
    """Apply the definitions above to one configuration.

    x         test points
    active    (points, features of the configuration): which of them are active
    features  orthonormal bases of the features, each (dim, d)
    contrib   contribution of every feature to the test points, each (points, d)
    common    (e0, other directions) if the features nearly share the line e0
    """
    nf = len(features)
    Z = model["codes"](x)
    members = unit_tables(model)
    A = model["atoms"]
    fire = np.stack([np.any(Z[:, m] != 0, axis=1) for m in members], 1)
    n_on = active.sum(1)
    if not np.any(n_on == 0):
        raise ValueError(
            "No background-only evaluation samples."
        )
    for i in range(nf):
        if not np.any(active[:, i] & (n_on == 1)):
            raise ValueError(
                f"No isolated evaluation samples "
                f"for target feature {i}."
            )
    none = fire[n_on == 0].mean(0)
    rate = np.stack([fire[active[:, i] & (n_on == 1)].mean(0) for i in range(nf)], 1)       # (candidates, features)
    reacts = (rate - none[:, None]) > 0.25
    best = [matched(model, members, Z, active[:, i], contrib[i]) for i in range(nf)]
    match = [u for u, _ in best] 
    #SeEun: Each ground-truth feature is matched independently to its best candidate. Consequently, the following result is possible: match = [0, 0] Independent matching itself is appropriate because we want to detect merging. We should not force one-to-one matching at this stage, since doing so could conceal the very recovery failures we want to investigate.
    valid_matches = {u for u in match if u >=0}
    units = sorted(set(np.nonzero(reacts.any(1))[0].tolist()) | valid_matches)
    spans = {u: used_span(Z[fire[:, u]][:, members[u]] @ A[members[u]]) for u in units}
    #SeEun: Compute the full decoder subspaces
    #independently of effective output usage.
    decoder_spans = {
        u: span_of(A[members[u]], tol=1e-6)
        for u in units
    }
    shared = [u for u in units if reacts[u].sum() >= 2]
    merged_units = [u for u in shared if sum(match[i] == u and reacts[u, i] for i in range(nf)) >= 2]
    valid_best = [u for u in match if u >= 0]
    matching_collision = (
        len(set(valid_best)) < len(valid_best)
    )
    #SeEun: The problem is that identical matching does not necessarily trigger merging. The candidate must also pass the activation-contrast threshold for both features. An always-active candidate could therefore escape merging detection because its activation contrast is zero.
    size = max(len(m) for m in members)
    too_small = [size < len(B) for B in features]
    divided, contains = [], []
    for i, B in enumerate(features):
        R = [u for u in units if reacts[u, i]]
        union = share(span_of(np.concatenate([spans[u] for u in R]), 1e-3), B) if R else 0.0
        if not too_small[i] and len(R) >= 2 and max(share(spans[u], B) for u in R) < 0.9 and union >= 0.9:
            divided.append(i)
        if too_small[i]:
            contains.append(union >= 0.9)
        elif match[i] >= 0:
            contains.append(
                share(spans[match[i]], B) >= 0.9
            )
        else:
            contains.append(False)
    # Candidate sets assigned to each true feature.
    assigned = []

    for i in range(nf):
        if too_small[i]:
            assigned.append({
                u for u in units if reacts[u, i]
            })
        elif match[i] >= 0:
            assigned.append({match[i]})
        else:
            assigned.append(set())

    # Every feature must have an assigned representation.
    valid_assignment = all(
        len(group) > 0
        for group in assigned
    )

    # Different true features must not rely on
    # the same candidate.
    disjoint_assignment = all(
        assigned[i].isdisjoint(assigned[j])
        for i in range(nf)
        for j in range(i + 1, nf)
    )
    assignment_collision = not disjoint_assignment
    
    # Assigned candidates must react to their features.
    selective_assignment = all(
        reacts[u, i]
        for i, group in enumerate(assigned)
        for u in group
    )

    correct_geometry = bool(
        valid_assignment
        and disjoint_assignment
        and selective_assignment
        and not shared
        and not divided
        and all(contains)
    )

    assigned_r2 =[]

    for i, group in enumerate(assigned):
        on = active[:, i]
        if not group or not np.any(on):
            assigned_r2.append(None)
            continue 

        indices = np.concatenate([
            members[u] for u in sorted(group)
        ])

        reconstructed = (
            Z[on][:, indices] @ A[indices]
        )
        score = r2(contrib[i][on], reconstructed)
        
        assigned_r2.append(
            float(score) if np.isfinite(score) else None        
        )

    kappa_used = kappa_of(
        [spans[u] for u in units],
        d
    )

    kappa_decoder = kappa_of(
        [decoder_spans[u] for u in units],
        d
    )

    decoder_dims = [
        len(decoder_spans[u]) for u in units
    ]

    used_dims = [
        len(spans[u]) for u in units
    ]

    
    out = dict(
        #Existing operational failure categories.
        merged=bool(merged_units),
        split=bool(divided or [u for u in shared if u not in merged_units]),
        #Revised structural recovery criterion.
        correct=correct_geometry,
        #Additional assignment diagnostics.
        assignment_collision=assignment_collision,
        matching_collision=matching_collision,
        valid_assignment=valid_assignment,
        selective_assignment=selective_assignment,
        #Preserve the original field for compatibility.
        kappa=reported_kappa(kappa_used),
        #Distinguish decoder and effective geometry.
        kappa_used=reported_kappa(kappa_used),
        kappa_decoder=reported_kappa(kappa_decoder),
        kappa_true=kappa_of(features, d),


        #Distinguish singularity from numerical capping.
        used_singular=(
            kappa_used is not None
            and np.isinf(kappa_used).item()
        ),
        decoder_singular=(
            kappa_decoder is not None
            and np.isinf(kappa_decoder).item()
        ),
        #Dimensions of the recovered subspaces.
        n_candidates=len(units),
        selected_candidates=[int(u) for u in units],
        decoder_dims=decoder_dims,
        used_dims=used_dims,
        total_decoder_dim=sum(decoder_dims),
        total_used_dim=sum(used_dims),
        total_true_dim=sum(len(B) for B in features),

        #Preserve single-candidate R^2.
        r2=[float(s) if np.isfinite(s) else None
            for _, s in best
        ],
        #Contribution recofery of assigned groups.
        assigned_r2=assigned_r2,
        #Matching information.
        matched=[int(u) for u in match],
        
        assigned=[
            sorted(int(u) for u in group) 
            for group in assigned
        ],
                
        reacting=int(reacts.any(1).sum()),
        #Further evaluation diagnostics.
        contains=[bool(c) for c in contains],
        divided=[int(i) for i in divided],
        shared=[int(u) for u in shared]
    ) 
               
    
    #SeEun: This is where the incorrect classification ultimately occurs.The code does not check whether the matched candidates are distinct, whether they react to their corresponding features
    if common is not None:          # shared candidates that hold the common line and none of the other directions
        e0, own = common
        out["line"] = int(sum(
            ((spans[u] @ e0) ** 2).sum() > 0.9
            and max(
                ((spans[u] @ o) ** 2).sum() 
                for o in own
            ) < 0.1 
            for u in shared
        ))
    return out


def oracle(features, nt, test, n=2000):
    """R^2 of the first nt features by least squares with the true spaces and the true active sets."""
    x, active, contrib, _ = test
    est = [np.zeros((n, x.shape[1])) for _ in range(nt)]
    for i in range(n):
        S = np.nonzero(active[i])[0]
        M = np.concatenate([features[f] for f in S], 0)
        co = np.linalg.lstsq(M.T, x[i], rcond=None)[0]
        o = 0
        for f in S:
            dim = len(features[f])
            if f < nt:
                est[f][i] = co[o:o + dim] @ M[o:o + dim]
            o += dim
    return [r2(contrib[t][:n][active[:n, t]], est[t][active[:n, t]]) for t in range(nt)]
