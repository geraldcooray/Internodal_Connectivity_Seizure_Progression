"""Discrete seizure propagation model ("Estimation of Internodal Connectivity from
Seizure Progression", Sections 2-3).

Each of N sEEG channels occupies one of three states at every sampling step,
    0 = alpha (baseline), 1 = beta (seizure), 2 = gamma (postictal).
Channels update synchronously and independently given the previous configuration,
with a softmax over local fields built from a directed Potts coupling W[i, j, s, r]
(drive of channel i towards state s when channel j is in state r) and a bias theta[i, s].

Array conventions
    W      : (N, N, 3, 3)  W[i, j, s, r]
    theta  : (N, 3)        theta[i, s]
    config : (N,) int      state index per channel
    seq    : (n_steps + 1, N) int  sequence of configurations
"""

import numpy as np

ALPHA, BETA, GAMMA = 0, 1, 2
STATE_NAMES = ("$\\sigma_b$", "$\\sigma_s$", "$\\sigma_p$")   # baseline, seizure, postictal
Q = 3


def one_hot(configs):
    """configs (..., N) int -> (..., N, Q) float."""
    return np.eye(Q)[configs]


def local_fields(W, theta, configs):
    """Eq. (4): h[..., i, s] = theta[i, s] + sum_{j, r} W[i, j, s, r] delta(s_j, r)."""
    X = one_hot(configs)
    return theta + np.einsum("ijsr,...jr->...is", W, X)


def softmax(h, T=1.0):
    """Eq. (5)/(12): Gamma_s(h) over the last axis."""
    z = h / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def transition_probs(W, theta, config, T=1.0):
    """P(s_i^n = s | s^{n-1} = config), shape (N, Q)."""
    return softmax(local_fields(W, theta, config), T)


def simulate(W, theta, s0, n_steps, T=1.0, rng=None):
    """Run the Markov chain of Eq. (6) from configuration s0."""
    rng = np.random.default_rng(rng)
    N = len(s0)
    seq = np.empty((n_steps + 1, N), dtype=int)
    seq[0] = s0
    for n in range(1, n_steps + 1):
        P = transition_probs(W, theta, seq[n - 1], T)
        u = rng.random((N, 1))
        seq[n] = (u > np.cumsum(P, axis=1)).sum(axis=1)
    return seq


def _leave_baseline(W, theta, T, rng):
    """Exact jump out of the all-baseline configuration.

    While every channel is at alpha the transition probabilities are constant, so the number
    of further all-alpha steps is geometric, and the configuration reached is drawn from the
    one-step law conditioned on not being all alpha. Returns (n_stay, next configuration).
    """
    N = W.shape[0]
    P = transition_probs(W, theta, np.full(N, ALPHA), T)
    p_leave = 1.0 - np.prod(P[:, ALPHA])
    n_stay = rng.geometric(p_leave) - 1
    C = np.cumsum(P, axis=1)
    batch = int(min(10**6, max(64, 4 / p_leave)))
    while True:
        S = (rng.random((batch, N, 1)) > C[None]).sum(axis=2)
        hit = np.flatnonzero((S != ALPHA).any(axis=1))
        if len(hit):
            return n_stay, S[hit[0]]


def simulate_until_onset(W, theta, n_after, T=1.0, n_before=None, max_steps=10**6, rng=None):
    """Start at baseline (all alpha), run until the first channel enters beta, then n_after more steps.

    Stretches at baseline are skipped exactly (_leave_baseline), so rare spontaneous onsets
    are cheap to simulate. n_before limits how much of the pre-ictal baseline is kept
    (None keeps all of it). Returns the sequence and the index of the onset step within it.
    """
    rng = np.random.default_rng(rng)
    N = W.shape[0]
    s = np.full(N, ALPHA)
    pre = [s[None]]
    steps = 0
    while steps < max_steps:
        if (s == ALPHA).all():
            n_stay, s = _leave_baseline(W, theta, T, rng)
            pre.append(np.full((n_stay, N), ALPHA))
            steps += n_stay + 1
        else:
            P = transition_probs(W, theta, s, T)
            s = (rng.random((N, 1)) > np.cumsum(P, axis=1)).sum(axis=1)
            steps += 1
        pre.append(s[None])
        if (s == BETA).any():
            break
    else:
        raise RuntimeError(f"no seizure onset within {max_steps} steps")
    pre = np.vstack(pre)
    if n_before is not None:
        pre = pre[-(n_before + 1):]
    post = simulate(W, theta, s, n_after, T, rng)
    return np.vstack([pre, post[1:]]), len(pre) - 1


def simulate_one_seizure(W, theta, T=1.0, n_before=None, max_steps=10**6, rng=None):
    """Start at baseline, run until onset, then until every channel is back at alpha.

    The recording contains exactly one seizure (the network returns to baseline before
    any new onset). Returns the sequence and the index of the onset step within it.
    """
    rng = np.random.default_rng(rng)
    seq, k = simulate_until_onset(W, theta, 0, T, n_before, max_steps, rng)
    s = seq[-1]
    post = []
    for _ in range(max_steps):
        P = transition_probs(W, theta, s, T)
        s = (rng.random((len(s), 1)) > np.cumsum(P, axis=1)).sum(axis=1)
        post.append(s)
        if (s == ALPHA).all():
            break
    else:
        raise RuntimeError(f"seizure did not end within {max_steps} steps")
    return np.vstack([seq, np.array(post)]), k


def project_gauge(W, theta, preserve_dynamics=True):
    """Impose the gauge of Eq. (9).

    Centring each block over s is a pure shift (7) and never changes the dynamics.
    Centring over r removes d^s_ij (8); with preserve_dynamics=True that part is moved
    into theta so the dynamics are unchanged (use this to canonicalise a hand-built model).
    With preserve_dynamics=False it is simply discarded, which is the projection Pi of
    Eq. (20) acting on gradient iterates.
    """
    W = W - W.mean(axis=2, keepdims=True)
    theta = theta.copy()
    if preserve_dynamics:
        theta = theta + W.mean(axis=3).sum(axis=1)
    W = W - W.mean(axis=3, keepdims=True)
    theta = theta - theta.mean(axis=1, keepdims=True)
    return W, theta


def reference_gauge(W, theta):
    """Re-express (W, theta) in the baseline reference gauge (Eq. 9) without changing the dynamics.

        W_ij^{s alpha} = 0  for i != j    (a channel at baseline exerts no drive on others)
        W_ij^{alpha r} = 0  for all i, j  (fields are measured relative to alpha)
        theta_i^s      = 0                (the bias is absorbed into W_ii^{s alpha})

    W_ii is then the log-odds transition matrix of channel i with the rest of the network
    at baseline: P(s_i^n = s | s_i^{n-1} = r, others alpha) = softmax_s(W_ii^{sr} / T),
    so W_ii^{beta alpha} is the log-odds (times T) of spontaneous onset and W_ii^{alpha alpha} = 0.
    Off-diagonal blocks vanish for channels with no influence on each other.
    Returns theta as an array of zeros so the result can be passed to the model functions.
    """
    N = W.shape[0]
    idx = np.arange(N)
    W = W.copy()
    # Eq. (8): move the source-baseline column of every off-diagonal block into the
    # diagonal block of the target channel, and absorb the bias there as well.
    base = W[:, :, :, ALPHA].copy()
    base[idx, idx] = 0.0
    W = W - base[..., None]
    W[idx, idx] += (base.sum(axis=1) + theta)[:, :, None]
    # Eq. (7): subtract the target-alpha row from every block.
    W = W - W[:, :, ALPHA, :][:, :, None, :]
    return W, np.zeros_like(theta)


def project_reference(W, theta):
    """Projection Pi onto the reference gauge (Eq. 9): zero the off-diagonal source-alpha
    columns, the target-alpha rows and the bias."""
    N = W.shape[0]
    idx = np.arange(N)
    W = W.copy()
    diag_alpha = W[idx, idx, :, ALPHA].copy()
    W[:, :, :, ALPHA] = 0.0
    W[idx, idx, :, ALPHA] = diag_alpha
    W[:, :, ALPHA, :] = 0.0
    return W, np.zeros_like(theta)


def onset_probability(W, theta, T=1.0):
    """P(s_i^n = beta | s^{n-1} = all baseline): gauge-invariant spontaneous onset probability."""
    return transition_probs(W, theta, np.full(W.shape[0], ALPHA), T)[:, BETA]


# ---------------------------------------------------------------------------
# Estimation (Section 2)
# ---------------------------------------------------------------------------

def transition_statistics(sequences):
    """Collapse transitions onto observed input configurations, Eqs. (10)-(11).

    Returns
        configs : (K, N) the distinct input configurations in Omega'
        counts  : (K,)   n_s
        y       : (K, N, Q) empirical targets y_i^{s'}(s)
    """
    prev = np.concatenate([s[:-1] for s in sequences])
    nxt = np.concatenate([s[1:] for s in sequences])
    configs, inv, counts = np.unique(prev, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    y = np.zeros((len(configs), prev.shape[1], Q))
    np.add.at(y, inv, one_hot(nxt))
    y /= counts[:, None, None]
    return configs, counts, y


def entropy_floor(counts, y):
    """Data-only term of Eq. (16): sum_s n_s sum_i H(y_i(s))."""
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(y > 0, y * np.log(y), 0.0).sum(axis=-1)
    return (counts[:, None] * H).sum()


def group_norm(W):
    """R(W) = sum_{i != j} ||W_ij||_F."""
    norms = np.sqrt((W ** 2).sum(axis=(2, 3)))
    np.fill_diagonal(norms, 0.0)
    return norms.sum()


def loss_and_grad(W, theta, configs, counts, y, T=1.0):
    """Cross-entropy of Eq. (14) (without the regulariser) and its gradient, Eq. (19)."""
    h = local_fields(W, theta, configs)
    G = softmax(h, T)
    loss = -(counts[:, None, None] * y * np.log(G + 1e-300)).sum()
    phi = y - G                                           # Eq. (13)
    wphi = counts[:, None, None] * phi
    X = one_hot(configs)
    gW = -np.einsum("kis,kjr->ijsr", wphi, X) / T
    gtheta = -wphi.sum(axis=0) / T
    return loss, gW, gtheta


def prox_group(W, tau):
    """Proximal step for tau * R(W): block soft-thresholding of off-diagonal blocks."""
    norms = np.sqrt((W ** 2).sum(axis=(2, 3), keepdims=True))
    scale = np.maximum(0.0, 1.0 - tau / np.maximum(norms, 1e-12))
    idx = np.arange(W.shape[0])
    scale[idx, idx] = 1.0
    return W * scale


def free_mask(N, gauge="reference"):
    """Boolean masks of the free entries of W and theta in the reference gauge (Eq. 9)."""
    mW, mt = project_reference(np.ones((N, N, Q, Q)), np.ones((N, Q)))
    return mW.astype(bool), mt.astype(bool)


def _fit_target(i, X, counts, y_i, mask_i, T, ridge, n_iter, M, mu=0.0):
    """L-BFGS for the couplings into channel i: a weighted 3-class logistic regression.

    ridge is a scalar or a vector with one prior precision per free parameter, and mu the
    corresponding prior mean(s): the penalty is (1/2) sum ridge * (x - mu)^2.

    X       : (K, N*Q) one-hot input configurations
    y_i     : (K, Q) empirical targets of channel i
    mask_i  : (Q, N*Q) free entries of W[i] (rows s, columns (j, r)) in the reference gauge
    Returns W[i] as (Q, N*Q).
    """
    from scipy.optimize import minimize
    w = counts[:, None]

    def objective(x):
        Wi = np.zeros(mask_i.shape)
        Wi[mask_i] = x
        h = X @ Wi.T / T                                   # (K, Q) fields, Eq. (4)
        h = h - h.max(axis=1, keepdims=True)
        logG = h - np.log(np.exp(h).sum(axis=1, keepdims=True))
        loss = -(w * y_i * logG).sum() + 0.5 * (ridge * (x - mu) ** 2).sum()
        phi = y_i - np.exp(logG)                           # residual, Eq. (13)
        g = -((w * phi).T @ X) / T                         # Eq. (19), rows s, columns (j, r)
        return loss / M, (g[mask_i] + ridge * (x - mu)) / M

    x0 = np.broadcast_to(mu, (mask_i.sum(),)).astype(float)       # start at the prior mean
    res = minimize(objective, x0, jac=True, method="L-BFGS-B",
                   options={"maxiter": n_iter, "gtol": 1e-8, "ftol": 1e-14})
    Wi = np.zeros(mask_i.shape)
    Wi[mask_i] = res.x
    return Wi, res.fun, res.nit, res.success


def _fit_target_prox(i, X, counts, y_i, mask_i, T, ridge, n_iter, M, mu, lam, groups, tol=1e-6):
    """Group-sparse fit of the couplings into channel i by FISTA with backtracking.

    Minimises [ -log-likelihood + (1/2) sum ridge (x - mu)^2 + lam sum_j ||x_{G_j}|| ] / M,
    where the groups G_j are the free entries of the off-diagonal blocks W_ij (j != i).
    The proximal step is block soft-thresholding, so whole blocks become exactly zero.
    Stops when the proximal step ||x_{k+1} - x_k|| falls below tol * max(1, ||x_k||).
    Returns W[i] as (Q, N*Q), the objective, the number of iterations and convergence.
    """
    w = counts[:, None]

    def smooth(x):
        Wi = np.zeros(mask_i.shape)
        Wi[mask_i] = x
        h = X @ Wi.T / T
        h = h - h.max(axis=1, keepdims=True)
        logG = h - np.log(np.exp(h).sum(axis=1, keepdims=True))
        f = -(w * y_i * logG).sum() + 0.5 * (ridge * (x - mu) ** 2).sum()
        g = -((w * (y_i - np.exp(logG))).T @ X) / T
        return f / M, (g[mask_i] + ridge * (x - mu)) / M

    def penalty(x):
        return lam / M * sum(np.linalg.norm(x[g]) for g in groups)

    def prox(v, step):
        v = v.copy()
        tau = step * lam / M
        for g in groups:
            nrm = np.linalg.norm(v[g])
            v[g] = 0.0 if nrm <= tau else v[g] * (1 - tau / nrm)
        return v

    x = np.broadcast_to(mu, (mask_i.sum(),)).astype(float).copy()
    z, t, L = x.copy(), 1.0, 1.0
    F_old = smooth(x)[0] + penalty(x)
    converged = False
    for it in range(1, n_iter + 1):
        fz, gz = smooth(z)
        while True:                                        # backtracking on the Lipschitz constant
            x_new = prox(z - gz / L, 1.0 / L)
            d = x_new - z
            if smooth(x_new)[0] <= fz + gz @ d + 0.5 * L * (d @ d) + 1e-15:
                break
            L *= 2.0
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = x_new + (t - 1) / t_new * (x_new - x)
        F_new = smooth(x_new)[0] + penalty(x_new)
        if F_new > F_old:                                  # adaptive restart of the momentum
            z, t_new = x_new.copy(), 1.0
        step = np.linalg.norm(x_new - x)
        x, t = x_new, t_new
        L *= 0.9                                           # allow the step to grow again
        F_old = F_new
        if it > 1 and step <= tol * max(1.0, np.linalg.norm(x)):
            converged = True
            break
    Wi = np.zeros(mask_i.shape)
    Wi[mask_i] = x
    return Wi, F_old, it, converged


def silent_channels(sequences):
    """Boolean mask of channels that stay at baseline (alpha) in every recording."""
    return (np.concatenate(sequences) == ALPHA).all(axis=0)


def fit_per_channel(sequences, T=1.0, ridge=0.0, n_iter=20000, n_jobs=1, ridge_diag=None,
                    rest_prior_mean=0.0, lam=0.0, support=None, verbose=False):
    """Exact inversion split by target channel.

    By Eq. (2) the log-likelihood is a sum over target channels i of terms that depend only
    on the incoming blocks W_i. = (W_i1, ..., W_iN); the gauge (9) and the ridge prior
    separate in the same way. The joint problem is therefore N independent multinomial
    logistic regressions, solved here in parallel (n_jobs > 1 uses joblib processes).
    ridge applies to the off-diagonal couplings; ridge_diag (default: ridge) to the diagonal
    blocks W_ii, which carry each channel's own excitability and persistence.
    rest_prior_mean is the prior mean of the resting entries W_ii^{beta alpha} and
    W_ii^{gamma alpha} (log-odds of leaving baseline with the network at rest); all other
    entries have prior mean 0.
    lam > 0 adds the group-sparse penalty lam * sum_{j != i} ||W_ij||_F (on the total loss)
    and solves each target problem by FISTA (_fit_target_prox) instead of L-BFGS.
    support (N x N bool) restricts the free off-diagonal blocks: W_ij with support[i, j] False
    is fixed at 0 (used to refit on a selected set of edges).
    Returns W, theta (zeros) and a history dict, as fit().
    """
    configs, counts, y = transition_statistics(sequences)
    M = counts.sum()
    K, N = configs.shape
    X = one_hot(configs).reshape(K, N * Q)
    mW, _ = free_mask(N)
    if support is not None:
        keep = np.asarray(support, bool) | np.eye(N, dtype=bool)
        mW = mW & keep[:, :, None, None]
    masks = [mW[i].transpose(1, 0, 2).reshape(Q, N * Q) for i in range(N)]  # (s, j*Q + r)
    ridge_diag = ridge if ridge_diag is None else ridge_diag
    col_channel = np.repeat(np.arange(N), Q)[None, :].repeat(Q, axis=0)      # (Q, N*Q): source j
    ridges = [np.where(col_channel == i, ridge_diag, ridge)[masks[i]] for i in range(N)]
    mus = []
    for i in range(N):
        rest = np.zeros((Q, N * Q), bool)
        rest[:, i * Q + ALPHA] = True                     # W_ii^{s alpha}, s = beta, gamma (alpha row is fixed)
        mus.append(np.where(rest, rest_prior_mean, 0.0)[masks[i]])
    args = [(i, X, counts, y[:, i], masks[i], T, ridges[i], n_iter, M, mus[i]) for i in range(N)]
    solver = _fit_target
    if lam > 0:
        solver = _fit_target_prox
        groups = []
        for i in range(N):
            pos = -np.ones((Q, N * Q), int)
            pos[masks[i]] = np.arange(masks[i].sum())
            groups.append([pos[:, j * Q:(j + 1) * Q][masks[i][:, j * Q:(j + 1) * Q]]
                           for j in range(N) if j != i])
        args = [a + (lam, groups[i]) for i, a in enumerate(args)]
    if n_jobs == 1:
        out = [solver(*a) for a in args]
    else:
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=n_jobs)(delayed(solver)(*a) for a in args)
    W = np.zeros((N, N, Q, Q))
    for i, (Wi, _, _, _) in enumerate(out):
        W[i] = Wi.reshape(Q, N, Q).transpose(1, 0, 2)
    loss = sum(o[1] for o in out)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(y > 0, y * np.log(y), 0.0).sum(axis=-1)          # (K, N)
    floor_i = (counts[:, None] * H).sum(axis=0) / M
    if verbose:
        print(f"per-channel lbfgs: iterations {min(o[2] for o in out)}-{max(o[2] for o in out)}, "
              f"loss/M {loss:.5f}, all converged: {all(o[3] for o in out)}")
    return W, np.zeros((N, Q)), {"loss": np.array([loss]), "floor": entropy_floor(counts, y) / M,
                                 "M": M, "K": K, "converged": all(o[3] for o in out),
                                 "loss_i": np.array([o[1] for o in out]), "floor_i": floor_i,
                                 "nit_i": np.array([o[2] for o in out])}


def fit(sequences, T=1.0, lam=0.0, ridge=0.0, method="gd", lr=0.5, n_iter=5000, tol=1e-9,
        gauge="reference", n_jobs=1, drop_silent=False, ridge_diag=None, rest_prior_mean=0.0,
        support=None, verbose=False):
    """Fit W (and theta) to observed sequences by minimising Eq. (14).

    drop_silent=True removes channels that stay at alpha throughout before fitting. The
    remaining blocks are unchanged (exactly, in the reference gauge); the silent channels'
    outgoing blocks are returned as 0 and their incoming blocks W_k. as NaN (not estimated).
    hist["silent"] lists the removed channels.

    method="gd": projected (proximal) gradient descent, Eq. (20). gauge="reference"
        optimises only the free parameters of Eq. (9); gauge="centred" uses double-centring.
    method="lbfgs": L-BFGS in the reference gauge, split exactly into one problem per target
        channel (fit_per_channel; lam must be 0, n_jobs sets parallel processes).
    method="lbfgs_joint": the same optimum by a single L-BFGS over all of W (slower).
    method="prox": per target channel as "lbfgs", with the group-sparse penalty
        lam * sum_{i != j} ||W_ij||_F on the total loss, solved by FISTA. ridge then
        applies to the couplings in addition (use 0 for a pure group-sparse prior).

    The loss is divided by M internally so that lr is insensitive to recording length;
    lam is the group-sparse regulariser weight on that per-transition scale.
    ridge adds (ridge / 2) * ||W||_F^2 to the total (not per-transition) loss, i.e. a
    Gaussian prior with standard deviation 1 / sqrt(ridge) that does not grow with M.
    ridge_diag (lbfgs only; default: ridge) sets a separate prior precision for the
    diagonal blocks W_ii, and rest_prior_mean (lbfgs only) the prior mean of the resting
    entries W_ii^{s alpha}.
    Returns W, theta and a history dict with the per-transition loss and entropy floor.
    """
    if drop_silent:
        # A channel that never leaves alpha exerts no drive in the reference gauge
        # (W_ik^{s alpha} = 0), and its own target problem is independent of the others
        # (Eq. 25), so removing it leaves every other block of W unchanged.
        silent = silent_channels(sequences)
        if silent.any():
            active = np.flatnonzero(~silent)
            W_a, th_a, hist = fit([s[:, active] for s in sequences], T=T, lam=lam, ridge=ridge,
                                  method=method, lr=lr, n_iter=n_iter, tol=tol, gauge=gauge,
                                  n_jobs=n_jobs, drop_silent=False, ridge_diag=ridge_diag,
                                  rest_prior_mean=rest_prior_mean,
                                  support=None if support is None else np.asarray(support)[np.ix_(active, active)],
                                  verbose=verbose)
            N = len(silent)
            W = np.zeros((N, N, Q, Q))
            W[np.ix_(active, active)] = W_a
            W[silent] = np.nan                   # incoming blocks of silent channels: not estimated
            theta = np.zeros((N, Q))
            theta[active] = th_a
            hist["silent"] = np.flatnonzero(silent)
            if verbose:
                print(f"removed {silent.sum()} silent channel(s): {hist['silent']}")
            return W, theta, hist

    if method in ("lbfgs", "prox"):
        if gauge != "reference":
            raise ValueError(f"{method} works in the reference gauge only")
        if method == "lbfgs" and lam > 0:
            raise ValueError("use method='prox' for the group-sparse penalty")
        W, theta, hist = fit_per_channel(sequences, T, ridge, n_iter, n_jobs, ridge_diag,
                                         rest_prior_mean, lam if method == "prox" else 0.0,
                                         support, verbose)
        hist["silent"] = np.array([], int)
        return W, theta, hist

    configs, counts, y = transition_statistics(sequences)
    M = counts.sum()
    N = configs.shape[1]
    W = np.zeros((N, N, Q, Q))
    theta = np.zeros((N, Q))
    floor = entropy_floor(counts, y) / M
    losses = []

    if method == "lbfgs_joint":
        from scipy.optimize import minimize
        if lam > 0 or gauge != "reference":
            raise ValueError("lbfgs supports only lam=0 in the reference gauge")
        mW, mt = free_mask(N)

        def objective(x):
            W = np.zeros((N, N, Q, Q))
            W[mW] = x
            loss, gW, _ = loss_and_grad(W, theta, configs, counts, y, T)
            loss = loss + 0.5 * ridge * (x ** 2).sum()
            g = gW[mW] + ridge * x
            losses.append(loss / M)
            return loss / M, g / M

        res = minimize(objective, np.zeros(mW.sum()), jac=True, method="L-BFGS-B",
                       options={"maxiter": n_iter, "gtol": 1e-8, "ftol": 1e-14})
        W[mW] = res.x
        if verbose:
            print(f"lbfgs: {res.nit} iterations, loss/M {res.fun:.5f}, floor {floor:.5f}, {res.message}")
        return W, theta, {"loss": np.array(losses), "floor": floor, "M": M, "K": len(counts),
                          "converged": res.success}

    for t in range(n_iter):
        loss, gW, gtheta = loss_and_grad(W, theta, configs, counts, y, T)
        losses.append((loss + 0.5 * ridge * (W ** 2).sum()) / M + lam * group_norm(W))
        W = W - lr * (gW + ridge * W) / M
        theta = theta - lr * gtheta / M
        if lam > 0:
            W = prox_group(W, lr * lam)
        if gauge == "reference":
            W, theta = project_reference(W, theta)
        else:
            W, theta = project_gauge(W, theta, preserve_dynamics=False)
        if t > 0 and abs(losses[-2] - losses[-1]) < tol:
            break
        if verbose and t % 500 == 0:
            print(f"iter {t:5d}  loss/M {losses[-1]:.5f}  floor {floor:.5f}")
    return W, theta, {"loss": np.array(losses), "floor": floor, "M": M, "K": len(counts)}


def fit_relaxed(sequences, select, refit_ridge=1e-3, T=1.0, ridge_diag=0.01, rest_prior_mean=-10.0,
                n_iter=20000, drop_silent=True, n_jobs=1):
    """Two-step estimate: select the edges, then refit only those with a very weak prior.

    select = ("group", lam): edges kept by the group-sparse fit with penalty lam;
    select = ("ridge", (ridge, threshold)): edges with ||W_ij||_F > threshold in a ridge fit.
    The refit leaves the selected couplings almost unshrunk, so that recruitment is explained
    by the couplings rather than by the recruited channel's own excitability.
    Returns W, theta and the history of the refit, with hist["support"] the selected edges.
    """
    kind, par = select
    common = dict(T=T, ridge_diag=ridge_diag, rest_prior_mean=rest_prior_mean, n_iter=n_iter,
                  drop_silent=drop_silent, n_jobs=n_jobs)
    if kind == "group":
        W1, _, _ = fit(sequences, method="prox", lam=par, ridge=0.0, **common)
        S = np.sqrt((np.nan_to_num(W1) ** 2).sum(axis=(2, 3)))
        support = S > 0
    elif kind == "ridge":
        r, thr = par
        W1, _, _ = fit(sequences, method="lbfgs", ridge=r, **common)
        S = np.sqrt((np.nan_to_num(W1) ** 2).sum(axis=(2, 3)))
        support = S > thr
    else:
        raise ValueError(kind)
    np.fill_diagonal(support, False)
    W, theta, hist = fit(sequences, method="lbfgs", ridge=refit_ridge, support=support, **common)
    hist["support"] = support
    return W, theta, hist
