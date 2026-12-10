"""Variational Bayesian estimation of the couplings W of the seizure propagation model.

Every free coupling of the reference gauge has a Gaussian prior
    p0(W_ij^{sr}) = N(mu0, lambda0^2),
and the posterior is approximated by a Gaussian q, fitted by minimising the variational
free energy
    F = - sum_s n_s sum_i sum_s' y_i^{s'}(s) E_q[log Gamma_{s'}(h_i(s))] + KL[q || p0].
Under q the transition probabilities of each channel are logistic-normal, and every
expectation is a two-dimensional Gauss-Hermite sum over the fields towards seizure (sigma_s)
and postictal activity (sigma_p); the baseline field is the reference and is zero.

Two approximations are implemented. Both separate over target channels i, so each row
W_i. is fitted on its own (in parallel through joblib):

  invert_meanfield : factorised (mean-field) posterior, q(W_ij^{sr}) = N(mu, lambda^2) with
                     independent components. The precision has the closed-form fixed point
                         1/lambda^2 = 1/lambda0^2 + sum_s n_s E_q[p (1 - p)] delta(s_j, r) / T^2.
  invert_fullcov   : full-covariance posterior per row, q(w_i) = N(mu_i, Sigma_i), with
                         Sigma_i^{-1} = Lambda0^{-1} + sum_s n_s A_i(s)^T E_q[H_i(s)] A_i(s) / T^2,
                     H the multinomial covariance restricted to (sigma_s, sigma_p).

Both are fitted by the same scheme: a damped update of the (co)variance alternates with an
L-BFGS minimisation of F over the means at fixed (co)variance, and the alternation is
followed by a joint L-BFGS over all parameters (means and log lambda, or means and the
Cholesky factor of Sigma) with the exact gradient of F.

The point estimate under the same Gaussian prior (the lambda -> 0 limit, i.e. the ridge
estimate of seizure_propagation.fit with ridge = 1/lambda0^2) is returned by
invert_meanfield as mu_map.

Array conventions follow seizure_propagation.py: W[i, j, s, r], states 0 = sigma_b
(baseline), 1 = sigma_s (seizure), 2 = sigma_p (postictal).
"""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize

import seizure_propagation as pm
from seizure_propagation import Q


# ---------------------------------------------------------------------------
# Prior and layout
# ---------------------------------------------------------------------------

def prior_arrays(N, mu0_off=0.0, lam0_off=1 / np.sqrt(0.1), mu0_diag=0.0, lam0_diag=1 / np.sqrt(0.01)):
    """Prior mean and sd as (N, N, Q, Q) arrays, zero on entries fixed by the gauge.

    The defaults are the Gaussian prior behind the ridge penalties of the point estimate:
    sd 1/sqrt(0.1) on the couplings W_ij (i != j) and 1/sqrt(0.01) = 10 on the diagonal
    blocks W_ii, both with mean 0.
    """
    mW, _ = pm.free_mask(N)
    diag = np.eye(N, dtype=bool)[:, :, None, None]
    mu0 = np.where(diag, mu0_diag, mu0_off) * mW
    lam0 = np.where(diag, lam0_diag, lam0_off) * mW
    return mu0, lam0


def _row_layout(A_i):
    """(N, Q, Q) block row W[i] -> (Q, N*Q) with rows s and columns j*Q + r."""
    N = A_i.shape[0]
    return A_i.transpose(1, 0, 2).reshape(Q, N * Q)


def _row_unlayout(B, N):
    return B.reshape(Q, N, Q).transpose(1, 0, 2)


# ---------------------------------------------------------------------------
# Logistic-normal expectations
# ---------------------------------------------------------------------------

class GaussHermite2D:
    """Tensor-product Gauss-Hermite rule for x ~ N(m, diag(v)) in R^2."""

    def __init__(self, n_nodes=20):
        xi, w = hermgauss(n_nodes)
        self.xi = np.sqrt(2.0) * xi                       # nodes for a standard normal
        self.w = w / np.sqrt(np.pi)                       # weights sum to 1
        self.w2 = self.w[:, None] * self.w[None, :]      # (G, G)

    def softmax_samples(self, hbar, nu, T):
        """Probabilities and log-probabilities at the quadrature nodes.

        hbar, nu : (K, 2) mean and sd of the sigma_s and sigma_p fields (sigma_b field = 0).
        Returns p, logp of shape (K, G, G, Q).
        """
        hb = hbar[:, 0, None, None] + nu[:, 0, None, None] * self.xi[None, :, None]
        hg = hbar[:, 1, None, None] + nu[:, 1, None, None] * self.xi[None, None, :]
        hb, hg = np.broadcast_arrays(hb, hg)              # (K, G, G)
        z = np.stack([np.zeros_like(hb), hb, hg], axis=-1) / T
        zmax = z.max(axis=-1, keepdims=True)
        logp = z - zmax - np.log(np.exp(z - zmax).sum(axis=-1, keepdims=True))
        return np.exp(logp), logp

    def expect(self, f):
        """E[f] for f evaluated at the nodes, shape (K, G, G, ...) -> (K, ...)."""
        return np.einsum("ab,kab...->k...", self.w2, f)


# ---------------------------------------------------------------------------
# Mean-field (factorised) posterior, one target channel
# ---------------------------------------------------------------------------

def _moments(X, Mu, Lam):
    """Field moments for the sigma_s and sigma_p targets: (K, 2) mean and sd."""
    hbar = X @ Mu[1:].T
    nu = np.sqrt(X @ (Lam[1:] ** 2).T)
    return hbar, nu


def _kl(mu, lam, mu0, lam0):
    """Sum of KL[N(mu, lam^2) || N(mu0, lam0^2)] over the free couplings."""
    return np.sum(np.log(lam0 / lam) + (lam ** 2 + (mu - mu0) ** 2) / (2 * lam0 ** 2) - 0.5)


class MeanFieldTarget:
    """Mean-field variational inversion of the couplings W_i. into one target channel i.

    X      : (K, N*Q) one-hot input configurations
    counts : (K,) n_s
    y_i    : (K, Q) observed transition fractions of channel i
    mask   : (Q, N*Q) free entries of W_i. (rows s, columns j*Q + r) in the reference gauge
    mu0, lam0 : prior mean and sd of the free entries, vectors of length mask.sum()
    """

    def __init__(self, X, counts, y_i, mask, mu0, lam0, T=1.0, gh=None):
        self.X, self.n, self.y, self.mask, self.T = X, counts.astype(float), y_i, mask, T
        self.mu0 = np.broadcast_to(mu0, (mask.sum(),)).astype(float)
        self.lam0 = np.broadcast_to(lam0, (mask.sum(),)).astype(float)
        self.gh = gh or GaussHermite2D()
        self.M = self.n.sum()
        # Number of transitions informing each free entry: sum_s n_s delta(s_j, r).
        self.n_info = np.broadcast_to(self.n @ X, mask.shape)[mask]

    def _full(self, x):
        A = np.zeros(self.mask.shape)
        A[self.mask] = x
        return A

    def expectations(self, mu, lam):
        """E_q[log p^s], E_q[p^s], E_q[p^s (1 - p^s)] per configuration, each (K, Q)."""
        hbar, nu = _moments(self.X, self._full(mu), self._full(lam))
        p, logp = self.gh.softmax_samples(hbar, nu, self.T)
        return self.gh.expect(logp), self.gh.expect(p), self.gh.expect(p * (1 - p))

    def free_energy(self, mu, lam):
        Elogp, _, _ = self.expectations(mu, lam)
        return -(self.n[:, None] * self.y * Elogp).sum() + _kl(mu, lam, self.mu0, self.lam0)

    def _mean_objective(self, mu, lam):
        """F as a function of mu at fixed lambda, and its gradient, both / M."""
        Elogp, Ep, _ = self.expectations(mu, lam)
        f = -(self.n[:, None] * self.y * Elogp).sum() + np.sum((mu - self.mu0) ** 2 / (2 * self.lam0 ** 2))
        phi = self.y - Ep                                  # expected residual
        g = -((self.n[:, None] * phi).T @ self.X) / self.T
        g = g[self.mask] + (mu - self.mu0) / self.lam0 ** 2
        return f / self.M, g / self.M

    def update_mean(self, mu, lam, n_iter=500):
        res = minimize(self._mean_objective, mu, args=(lam,), jac=True, method="L-BFGS-B",
                       options={"maxiter": n_iter, "gtol": 1e-9, "ftol": 1e-15})
        return res.x

    def update_precision(self, mu, lam, n_iter=100, tol=1e-8):
        """Fixed point of the precision update at fixed mu."""
        for _ in range(n_iter):
            _, _, Epq = self.expectations(mu, lam)
            info = ((self.n[:, None] * Epq).T @ self.X)[self.mask] / self.T ** 2
            lam_new = 1.0 / np.sqrt(1.0 / self.lam0 ** 2 + info)
            done = np.max(np.abs(lam_new - lam) / lam) < tol
            lam = lam_new
            if done:
                break
        return lam

    def _sd_objective(self, loglam, mu):
        """F as a function of log lambda at fixed mu, and its exact gradient, both / M.

        The gradient is that of the Gauss-Hermite approximation of F itself: with
        nu_s = sqrt(sum lambda^2 delta) and nodes h_s = hbar_s + nu_s xi_s,
            dF/dnu_s(k) = n_k E_GH[(p_s - y_s) xi_s] / T,   dnu_s / dlambda = lambda delta / nu_s.
        """
        lam = np.exp(loglam)
        hbar, nu = _moments(self.X, self._full(mu), self._full(lam))
        p, logp = self.gh.softmax_samples(hbar, nu, self.T)
        f = -(self.n[:, None] * self.y * self.gh.expect(logp)).sum() + _kl(mu, lam, self.mu0, self.lam0)
        r = p - self.y[:, None, None, :]                            # (K, G, G, Q)
        g_nu = np.stack([self.gh.expect(r[..., 1] * self.gh.xi[None, :, None]),
                         self.gh.expect(r[..., 2] * self.gh.xi[None, None, :])], axis=1)
        g_nu = self.n[:, None] * g_nu / self.T / nu                 # (K, 2): dF/dnu / nu
        G = np.zeros(self.mask.shape)
        G[1:] = g_nu.T @ self.X                                     # sum_k (dF/dnu / nu) delta
        g = G[self.mask] * lam ** 2 - 1.0 + lam ** 2 / self.lam0 ** 2   # d/dlog lambda
        return f / self.M, g / self.M

    def gradient_norms(self, mu, lam):
        """Max |dF/dmu| and max |lambda dF/dlambda| (each / M), zero at a stationary point."""
        g_mu = self._mean_objective(mu, lam)[1]
        g_lam = self._sd_objective(np.log(lam), mu)[1]
        return np.abs(g_mu).max(), np.abs(g_lam).max()

    def damped_precision(self, mu, lam, F_old):
        """Move lambda towards the fixed point of the precision update, in log lambda, halving
        the step until F does not increase. The undamped fixed point can overshoot when
        E_q[p(1-p)] changes quickly with lambda (nearly deterministic transitions)."""
        lam_fp = self.update_precision(mu, lam)
        a = 1.0
        while a > 1e-4:
            lam_new = lam ** (1 - a) * lam_fp ** a
            F_new = self.free_energy(mu, lam_new)
            if F_new <= F_old + 1e-12 * max(1.0, abs(F_old)):
                return lam_new, F_new
            a *= 0.5
        return lam, F_old

    def _joint_objective(self, x):
        """F / M as a function of (mu, log lambda), with its exact gradient."""
        n = self.mask.sum()
        mu, loglam = x[:n], x[n:]
        f, g_lam = self._sd_objective(loglam, mu)
        _, g_mu = self._mean_objective(mu, np.exp(loglam))
        return f, np.concatenate([g_mu, g_lam])

    def run(self, mu_init=None, lam_init=None, max_iter=100, tol=1e-9, gtol=1e-6, n_joint=5000):
        """Minimise F over (mu, lambda) for this target channel.

        1. Alternate the damped precision update and the mean update (L-BFGS on mu) until F
           stops changing.
        2. A joint L-BFGS over (mu, log lambda) with the exact gradient of F, which finishes
           the descent where the damped fixed-point step stalls.
        Converged when both gradients (per transition) are below gtol. Returns mu, lambda,
        the free-energy trace and convergence.
        """
        mu = self.mu0.copy() if mu_init is None else np.asarray(mu_init, float).copy()
        lam = self.lam0.copy() if lam_init is None else np.asarray(lam_init, float).copy()
        F = [self.free_energy(mu, lam)]
        for _ in range(max_iter):
            lam, _ = self.damped_precision(mu, lam, F[-1])
            mu = self.update_mean(mu, lam)
            F.append(self.free_energy(mu, lam))
            if abs(F[-2] - F[-1]) < tol * max(1.0, abs(F[-1])):
                break
        self.n_alternations = len(F) - 1
        res = minimize(self._joint_objective, np.concatenate([mu, np.log(lam)]), jac=True,
                       method="L-BFGS-B", options={"maxiter": n_joint, "gtol": 1e-10, "ftol": 1e-16})
        n = self.mask.sum()
        mu_j, lam_j = res.x[:n], np.exp(res.x[n:])
        if self.free_energy(mu_j, lam_j) <= F[-1]:
            mu, lam = mu_j, lam_j
            F.append(self.free_energy(mu, lam))
        self.final_gradients = self.gradient_norms(mu, lam)
        converged = max(self.final_gradients) < gtol
        return mu, lam, np.array(F), converged


# ---------------------------------------------------------------------------
# Full-covariance posterior, one target channel
# ---------------------------------------------------------------------------

class FullCovTarget:
    """Full-covariance variational inversion of the couplings into one target channel.

    Arguments as MeanFieldTarget. Given input configuration k, the sigma_s and sigma_p
    fields are h = A_k w, with A_k the 2 x d selector of the couplings active in k; under q
    they are jointly Gaussian with mean A_k mu and covariance A_k Sigma A_k^T, and the
    expectations use the Gauss-Hermite rule on rotated nodes h = A_k mu + chol(S_k) xi.
    """

    def __init__(self, X, counts, y_i, mask, mu0, lam0, T=1.0, gh=None):
        self.n, self.y, self.mask, self.T = counts.astype(float), y_i, mask, T
        self.M = self.n.sum()
        rows, cols = np.nonzero(mask)                       # same order as mask indexing
        self.d = len(rows)
        Xc = X[:, cols]
        self.Ab = Xc * (rows == 1)                          # (K, d): sigma_s field selector
        self.Ag = Xc * (rows == 2)                          # (K, d): sigma_p field selector
        self.mu0 = np.broadcast_to(mu0, (self.d,)).astype(float)
        self.lam0 = np.broadcast_to(lam0, (self.d,)).astype(float)
        self.P0 = 1.0 / self.lam0 ** 2                      # prior precision (diagonal)
        self.gh = gh or GaussHermite2D()
        self.tril = np.tril_indices(self.d)
        self.diag_in_tril = np.flatnonzero(self.tril[0] == self.tril[1])

    def _nodes(self, mu, Sigma):
        m1, m2 = self.Ab @ mu, self.Ag @ mu
        S11 = np.einsum("kd,de,ke->k", self.Ab, Sigma, self.Ab)
        S22 = np.einsum("kd,de,ke->k", self.Ag, Sigma, self.Ag)
        S21 = np.einsum("kd,de,ke->k", self.Ag, Sigma, self.Ab)
        c11 = np.sqrt(S11)
        c21 = S21 / c11
        c22 = np.sqrt(np.maximum(S22 - c21 ** 2, 1e-300))
        xa, xb = self.gh.xi[None, :, None], self.gh.xi[None, None, :]
        hb = m1[:, None, None] + c11[:, None, None] * xa
        hg = m2[:, None, None] + c21[:, None, None] * xa + c22[:, None, None] * xb
        hb, hg = np.broadcast_arrays(hb, hg)
        z = np.stack([np.zeros_like(hb), hb, hg], axis=-1) / self.T
        zmax = z.max(axis=-1, keepdims=True)
        logp = z - zmax - np.log(np.exp(z - zmax).sum(axis=-1, keepdims=True))
        return np.exp(logp), logp, (S11, S21, c11, c21, c22)

    def _kl(self, mu, L):
        Sigma = L @ L.T
        dm = mu - self.mu0
        logdet = 2 * np.log(np.abs(np.diag(L))).sum()
        return 0.5 * (np.sum(self.P0 * np.diag(Sigma)) + dm @ (self.P0 * dm) - self.d
                      + np.sum(np.log(self.lam0 ** 2)) - logdet)

    def free_energy(self, mu, L):
        _, logp, _ = self._nodes(mu, L @ L.T)
        return -(self.n[:, None] * self.y * self.gh.expect(logp)).sum() + self._kl(mu, L)

    def _unpack(self, x):
        mu = x[:self.d]
        v = x[self.d:].copy()
        v[self.diag_in_tril] = np.exp(v[self.diag_in_tril])   # positive Cholesky diagonal
        L = np.zeros((self.d, self.d))
        L[self.tril] = v
        return mu, L

    def pack(self, mu, L):
        v = L[self.tril].copy()
        v[self.diag_in_tril] = np.log(v[self.diag_in_tril])
        return np.concatenate([mu, v])

    def objective(self, x):
        """F / M as a function of (mu, Cholesky factor of Sigma), with its exact gradient."""
        mu, L = self._unpack(x)
        Sigma = L @ L.T
        p, logp, (S11, S21, c11, c21, c22) = self._nodes(mu, Sigma)
        f = -(self.n[:, None] * self.y * self.gh.expect(logp)).sum() + self._kl(mu, L)
        y = self.y[:, None, None, :]
        rb = (p[..., 1] - y[..., 1]) / self.T                 # dF/dh_s at the nodes
        rg = (p[..., 2] - y[..., 2]) / self.T                 # dF/dh_p at the nodes
        xa, xb = self.gh.xi[None, :, None], self.gh.xi[None, None, :]
        n = self.n
        g_m1, g_m2 = n * self.gh.expect(rb), n * self.gh.expect(rg)
        g_c11 = n * self.gh.expect(rb * xa)
        g_c21 = n * self.gh.expect(rg * xa)
        g_c22 = n * self.gh.expect(rg * xb)
        # Chain rule through the 2 x 2 Cholesky factor of S_k.
        G11 = g_c11 / (2 * c11) - g_c21 * S21 / (2 * c11 ** 3) + g_c22 * c21 ** 2 / (2 * c22 * c11 ** 2)
        G21 = g_c21 / c11 - g_c22 * c21 / (c11 * c22)
        G22 = g_c22 / (2 * c22)
        g_mu = self.Ab.T @ g_m1 + self.Ag.T @ g_m2 + self.P0 * (mu - self.mu0)
        D = (self.Ab.T @ (G11[:, None] * self.Ab) + self.Ag.T @ (G22[:, None] * self.Ag)
             + self.Ag.T @ (G21[:, None] * self.Ab))         # dF_data/dSigma (Sigma unconstrained)
        gL = (D + D.T) @ L + self.P0[:, None] * L           # data term + tr(P0 Sigma) / 2
        gL[np.diag_indices(self.d)] -= 1.0 / np.diag(L)    # - log|Sigma| / 2
        gv = gL[self.tril]
        gv[self.diag_in_tril] *= np.diag(L)                 # log-parameterised diagonal
        return f / self.M, np.concatenate([g_mu, gv]) / self.M

    def _mean_objective(self, mu, Sigma):
        p, logp, _ = self._nodes(mu, Sigma)
        f = -(self.n[:, None] * self.y * self.gh.expect(logp)).sum() + 0.5 * (mu - self.mu0) @ (self.P0 * (mu - self.mu0))
        Ep = self.gh.expect(p)
        g = (self.Ab.T @ (self.n * (Ep[:, 1] - self.y[:, 1])) + self.Ag.T @ (self.n * (Ep[:, 2] - self.y[:, 2]))) / self.T
        return f / self.M, (g + self.P0 * (mu - self.mu0)) / self.M

    def precision_fixed_point(self, mu, Sigma):
        """Right-hand side of the covariance update, Lambda0^{-1} + sum_k n_k A_k^T E_q[H_k] A_k / T^2."""
        p, _, _ = self._nodes(mu, Sigma)
        Hbb = self.gh.expect(p[..., 1] * (1 - p[..., 1])) * self.n / self.T ** 2
        Hgg = self.gh.expect(p[..., 2] * (1 - p[..., 2])) * self.n / self.T ** 2
        Hbg = -self.gh.expect(p[..., 1] * p[..., 2]) * self.n / self.T ** 2
        C = self.Ab.T @ (Hbg[:, None] * self.Ag)
        return (np.diag(self.P0) + self.Ab.T @ (Hbb[:, None] * self.Ab)
                + self.Ag.T @ (Hgg[:, None] * self.Ag) + C + C.T)

    def run(self, mu_init=None, max_alt=100, tol=1e-9, gtol=1e-6, n_joint=20000):
        mu = self.mu0.copy() if mu_init is None else np.asarray(mu_init, float).copy()
        P = np.diag(self.P0)
        L = np.linalg.cholesky(np.linalg.inv(P))
        F = [self.free_energy(mu, L)]
        for _ in range(max_alt):
            # Damped covariance update: interpolate the precision towards the fixed point.
            P_fp = self.precision_fixed_point(mu, L @ L.T)
            a = 1.0
            while a > 1e-4:
                P_new = (1 - a) * P + a * P_fp
                L_new = np.linalg.cholesky(np.linalg.inv(P_new))
                F_new = self.free_energy(mu, L_new)
                if F_new <= F[-1] + 1e-12 * max(1.0, abs(F[-1])):
                    P, L = P_new, L_new
                    break
                a *= 0.5
            res = minimize(self._mean_objective, mu, args=(L @ L.T,), jac=True, method="L-BFGS-B",
                           options={"maxiter": 500, "gtol": 1e-9, "ftol": 1e-15})
            mu = res.x
            F.append(self.free_energy(mu, L))
            if abs(F[-2] - F[-1]) < tol * max(1.0, abs(F[-1])):
                break
        self.n_alternations = len(F) - 1
        res = minimize(self.objective, self.pack(mu, L), jac=True, method="L-BFGS-B",
                       options={"maxiter": n_joint, "gtol": 1e-10, "ftol": 1e-16})
        mu_j, L_j = self._unpack(res.x)
        if self.free_energy(mu_j, L_j) <= F[-1]:
            mu, L = mu_j, L_j
            F.append(self.free_energy(mu, L))
        g = self.objective(self.pack(mu, L))[1]
        self.final_gradient = np.abs(g).max()
        return mu, L @ L.T, np.array(F), self.final_gradient < gtol


# ---------------------------------------------------------------------------
# Whole network
# ---------------------------------------------------------------------------

def _setup(sequences, prior):
    configs, counts, y = pm.transition_statistics(sequences)
    K, N = configs.shape
    X = pm.one_hot(configs).reshape(K, N * Q)
    mW, _ = pm.free_mask(N)
    mu0, lam0 = prior if prior is not None else prior_arrays(N)
    rows = []
    for i in range(N):
        m = _row_layout(mW[i])
        rows.append((i, y[:, i], m, _row_layout(mu0[i])[m], _row_layout(lam0[i])[m]))
    return X, counts, N, K, mW, mu0, lam0, rows


def _parallel(fn, args, n_jobs):
    if n_jobs == 1:
        return [fn(a) for a in args]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(fn)(a) for a in args)


def _to_blocks(values, mW, N):
    """Per-row free-entry vectors -> (N, N, Q, Q) array, zero on gauge-fixed entries."""
    out = np.zeros((N, N, Q, Q))
    for i, v in enumerate(values):
        m = _row_layout(mW[i])
        B = np.zeros(m.shape)
        B[m] = v
        out[i] = _row_unlayout(B, N)
    return out


def _meanfield_target(args):
    i, X, counts, y_i, mask_i, mu0_i, lam0_i, T, n_nodes, max_iter, tol, init = args
    inv = MeanFieldTarget(X, counts, y_i, mask_i, mu0_i, lam0_i, T, GaussHermite2D(n_nodes))
    # Point estimate under the same Gaussian prior (the lambda -> 0 limit of the scheme).
    Wi, _, _, _ = pm._fit_target(i, X, counts, y_i, mask_i, T, 1.0 / lam0_i ** 2, 20000,
                                 counts.sum(), mu0_i)
    mu_map = Wi[mask_i]
    mu_init = mu_map if init == "map" else mu0_i
    mu, lam, F, conv = inv.run(mu_init, lam0_i, max_iter=max_iter, tol=tol)
    return mu, lam, F, mu_map, inv.n_info, conv, inv.n_alternations


def invert_meanfield(sequences, T=1.0, prior=None, n_nodes=20, max_iter=100, tol=1e-9, init="prior",
                     n_jobs=1):
    """Mean-field variational inversion of W from observed sequences.

    sequences : list of integer arrays (n_steps + 1, N), states 0 = sigma_b, 1 = sigma_s, 2 = sigma_p
    prior     : (mu0, lam0) as (N, N, Q, Q) arrays (default: prior_arrays(N))
    init      : "prior" starts the means at mu0 (as in the paper), "map" at the point estimate;
                the standard deviations always start at the prior.
    Returns a dict with
        mu, lam      : posterior mean and sd, (N, N, Q, Q), zero on gauge-fixed entries
        mu_map       : point estimate (MAP) under the same prior
        n_info       : transitions informing each coupling, sum_s n_s delta(s_j, r)
        F            : free-energy traces, one per target channel
        converged    : per target channel
        alternations : alternations of the (variance, mean) updates per target channel
        mu0, lam0, free, M (transitions), K (distinct input configurations)
    """
    X, counts, N, K, mW, mu0, lam0, rows = _setup(sequences, prior)
    args = [(i, X, counts, y_i, m, mu0_i, lam0_i, T, n_nodes, max_iter, tol, init)
            for i, y_i, m, mu0_i, lam0_i in rows]
    out = _parallel(_meanfield_target, args, n_jobs)
    res = {"mu": _to_blocks([o[0] for o in out], mW, N), "lam": _to_blocks([o[1] for o in out], mW, N),
           "mu_map": _to_blocks([o[3] for o in out], mW, N), "n_info": _to_blocks([o[4] for o in out], mW, N)}
    res.update(F=[o[2] for o in out], converged=np.array([o[5] for o in out]),
               alternations=np.array([o[6] for o in out]), mu0=mu0, lam0=lam0, free=mW,
               M=int(counts.sum()), K=K)
    return res


def _fullcov_target(args):
    i, X, counts, y_i, mask_i, mu0_i, lam0_i, T, n_nodes = args
    inv = FullCovTarget(X, counts, y_i, mask_i, mu0_i, lam0_i, T, GaussHermite2D(n_nodes))
    mu, Sigma, F, conv = inv.run(mu0_i)                  # start from the prior
    return mu, Sigma, F, conv, inv.final_gradient, inv.n_alternations


def invert_fullcov(sequences, T=1.0, prior=None, n_nodes=20, n_jobs=1):
    """Full-covariance variational inversion, started from the prior (mu = mu0, Sigma = Lambda0).

    Returns a dict with
        mu, lam   : posterior mean and marginal sd, (N, N, Q, Q), zero on gauge-fixed entries
        Sigma     : list of the d x d posterior covariances per target channel, in the free-entry
                    order of _row_layout(free[i]) (rows s, columns j*Q + r)
        F, converged, grad, alternations : free-energy traces, convergence flags, final max
                    gradients and alternations per target channel
        mu0, lam0, free, M, K
    """
    X, counts, N, K, mW, mu0, lam0, rows = _setup(sequences, prior)
    args = [(i, X, counts, y_i, m, mu0_i, lam0_i, T, n_nodes) for i, y_i, m, mu0_i, lam0_i in rows]
    out = _parallel(_fullcov_target, args, n_jobs)
    res = {"mu": _to_blocks([o[0] for o in out], mW, N),
           "lam": _to_blocks([np.sqrt(np.diag(o[1])) for o in out], mW, N)}
    res.update(Sigma=[o[1] for o in out], F=[o[2] for o in out], converged=np.array([o[3] for o in out]),
               grad=np.array([o[4] for o in out]), alternations=np.array([o[5] for o in out]),
               free=mW, mu0=mu0, lam0=lam0, M=int(counts.sum()), K=K)
    return res


def posterior_transition_probs(mu, lam, config, T=1.0, n_nodes=20):
    """E_q[p_i(s)] for every channel given one input configuration, (N, Q), mean-field posterior."""
    N = mu.shape[0]
    X = pm.one_hot(np.asarray(config))[None].reshape(1, N * Q)
    gh = GaussHermite2D(n_nodes)
    out = np.zeros((N, Q))
    for i in range(N):
        hbar, nu = _moments(X, _row_layout(mu[i]), _row_layout(lam[i]))
        p, _ = gh.softmax_samples(hbar, nu, T)
        out[i] = gh.expect(p)[0]
    return out
