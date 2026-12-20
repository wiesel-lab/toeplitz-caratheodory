"""Existing maximum likelihood methods used in the comparison of Figure 4 and
Table 2: EM of Miller and Snyder, ATOM1 and ATOM2 of Aubry et al., and a
wrapper around the Newton-type method of Cederberg.

ATOM1 and ATOM2 are Python ports of the authors' MATLAB code (ATOM1.m and
ATOM2.m). The Newton-type method is the author's package `nml-toeplitz`
(https://github.com/dance858/Toeplitz-covariance-estimation), which must be
installed separately. It is only needed to rerun the comparison.
"""

import math

import numpy as np


def nll_or_inf(C, S):
    """tr(S C^-1) + log det C, or +inf if C is not positive definite."""
    C = 0.5 * (C + C.conj().T)
    ev = np.linalg.eigvalsh(C)
    if not np.all(np.isfinite(ev)) or ev.min() <= 0:
        return math.inf
    return float(np.real(np.trace(np.linalg.solve(C, S))) + np.sum(np.log(ev)))


# ----------------------------------------------------------------- EM
def em(S, L, max_iter=30000, tol_rel=1e-12, patience=50):
    """EM of Miller and Snyder. The complete data has size L and a circulant
    covariance W diag(c) W^H, and the observed data is its first P entries.

    The update c_k <- c_k + c_k^2 f_k^H (C^-1 S C^-1 - C^-1) f_k does not
    increase the NLL. c starts at tr(S) / P, which gives C = (tr(S) / P) I.
    The stopping rule is that of gradient descent in Figure 3.

    Returns the estimate, the number of iterations, and whether the iteration
    cap was reached.
    """
    P = S.shape[0]
    F = np.exp(2j * np.pi * np.outer(np.arange(P), np.arange(L)) / L) / np.sqrt(L)
    c = np.full(L, float(np.real(np.trace(S))) / P)
    stable, loss_prev, it = 0, None, 0
    for it in range(max_iter + 1):
        Cm = (F * c[None, :]) @ F.conj().T
        Cm = 0.5 * (Cm + Cm.conj().T)
        Ci = np.linalg.inv(Cm)
        loss = float(np.real(np.trace(Ci @ S))) + float(np.linalg.slogdet(Cm)[1])
        if loss_prev is not None and (loss_prev - loss) <= tol_rel * abs(loss):
            stable += 1
        else:
            stable = 0
        if stable >= patience or it == max_iter:
            break
        loss_prev = loss
        G = Ci @ S @ Ci - Ci
        q = np.real(np.sum(F.conj() * (G @ F), axis=0))
        c = np.maximum(c + c ** 2 * q, 0.0)
    return Cm, it, bool(it == max_iter)


# ----------------------------------------------------------------- ATOM
def _fb_factor(S):
    """Forward-backward averaged sample covariance R_FB and Y with Y Y^H = R_FB."""
    m = S.shape[0]
    J = np.fliplr(np.eye(m))
    R_FB = 0.5 * (S + J @ S.conj() @ J)
    R_FB = 0.5 * (R_FB + R_FB.conj().T)
    ev, U = np.linalg.eigh(R_FB)
    keep = ev > ev.max() * 1e-12
    Y = U[:, keep] * np.sqrt(ev[keep])[None, :]
    return R_FB, Y, int(keep.sum())


def _toep_proj(A):
    """Projection onto the Toeplitz matrices: average each diagonal."""
    m = A.shape[0]
    p = np.array([np.mean(np.diag(A, i)) for i in range(m)])   # first row
    p[0] = p[0].real
    i, j = np.indices((m, m))
    return np.where(j >= i, p[np.abs(j - i)], np.conj(p[np.abs(j - i)]))


def _psd_part(A):
    A = 0.5 * (A + A.conj().T)
    ev, V = np.linalg.eigh(A)
    return (V * np.maximum(ev, 0.0)[None, :]) @ V.conj().T


def _blkdiag(A, B):
    r, m = A.shape[0], B.shape[0]
    Z = np.zeros((r + m, r + m), dtype=complex)
    Z[:r, :r], Z[r:, r:] = A, B
    return Z


def fb_init(S):
    """Initial point of ATOM: the forward-backward averaged sample covariance."""
    return _fb_factor(S)[0]


def atom1(S, R0, max_outer=500, rho=0.1, eps_inner=1e-9, eps_outer=1e-4,
          max_inner=50000, seed=0):
    """ATOM1: MM outer loop with an ADMM inner loop.

    Returns the estimate, the number of outer iterations and the total number
    of inner iterations. The inner tolerance is 1e-9 (1e-5 in the authors' code).
    """
    m = S.shape[0]
    R_FB, Y, r = _fb_factor(S)
    D = np.zeros((r + m, r + m), dtype=complex)
    D[:r, r:], D[r:, :r] = Y.conj().T, Y
    R_t = R0.copy()
    E = _blkdiag(Y.conj().T @ np.linalg.pinv(R_t) @ Y, R_t)
    vv = np.random.default_rng(seed).standard_normal(m + r)
    lam = np.outer(vv, vv).astype(complex)
    hist = [nll_or_inf(R_t, R_FB)]
    inner_total, outer = 0, 0
    for outer in range(1, max_outer + 1):
        prev = math.inf
        A = _blkdiag(np.eye(r), np.linalg.pinv(R_t))
        R_k = R_t
        for _ in range(max_inner):
            inner_total += 1
            U = _psd_part(E + D + lam / rho)
            LAM = U - D - (lam + A) / rho
            X_k = LAM[:r, :r]
            R_k = _toep_proj(LAM[r:, r:])
            E = _blkdiag(X_k, R_k)
            lam = lam + rho * (E + D - U)
            g = float(np.real(np.trace(X_k) + np.trace(np.linalg.pinv(R_t) @ R_k)))
            if abs(prev - g) / abs(prev) < eps_inner:
                break
            prev = g
        R_t = R_k
        hist.append(nll_or_inf(R_t, R_FB))
        if abs(hist[-2] - hist[-1]) < eps_outer:
            break
    return R_t, outer, inner_total


def atom2(S, R0, max_outer=500, K=5, gamma_0=1e-2, eps_inner=1e-9, eps_outer=1e-4,
          max_inner=50000):
    """ATOM2: MM outer loop with a Dykstra inner loop.

    Returns the estimate, the number of outer iterations and the total number
    of inner iterations. The inner tolerance is 1e-9 (1e-5 in the authors' code).
    """
    m = S.shape[0]
    R_FB, Y, r = _fb_factor(S)
    D = np.zeros((r + m, r + m), dtype=complex)
    D[:r, r:], D[r:, :r] = Y.conj().T, Y
    R_t = R0.copy()
    E_t = _blkdiag(Y.conj().T @ np.linalg.pinv(R_t) @ Y, R_t)
    gamma = gamma_0
    hist = [nll_or_inf(R_t, R_FB)]
    inner_total, outer = 0, 0
    for outer in range(1, max_outer + 1):
        A = _blkdiag(np.eye(r), np.linalg.pinv(R_t))
        T = E_t - (0.5 / gamma) * A
        Pk = np.zeros_like(T)
        Qk = np.zeros_like(T)
        prev_R = T[r:, r:]
        for _ in range(max_inner):
            inner_total += 1
            Yk = T + Pk
            Yk = np.block([[Yk[:r, :r], np.zeros((r, m))], [np.zeros((m, r)), _toep_proj(Yk[r:, r:])]])
            Pk = T + Pk - Yk
            T = _psd_part(Yk + Qk + D) - D
            Qk = Yk + Qk - T
            R_k = T[r:, r:]
            if np.linalg.norm(R_k - prev_R) < eps_inner * max(np.linalg.norm(prev_R), 1e-300):
                break
            prev_R = R_k
        E_t = T
        R_t = E_t[r:, r:]
        hist.append(nll_or_inf(R_t, R_FB))
        gamma = gamma_0 * (outer * math.log(outer + 5)) ** K
        if abs(hist[-2] - hist[-1]) < eps_outer:
            break
    return R_t, outer, inner_total


# ----------------------------------------------------------------- Newton
def newton(X):
    """Newton-type MLE of Cederberg from the snapshots X (one per row).

    Returns the estimate and the number of iterations.
    """
    from nml import NMLSolver
    P = X.shape[1]
    r = NMLSolver(P).solve(np.asfortranarray(X.T))
    c = np.asarray(r['x'], dtype=np.complex128).copy()
    c[0] *= 2.0
    c[1:] -= 1j * np.asarray(r['y'])
    # c is the first column of the estimate
    i, j = np.indices((P, P))
    Chat = np.where(i >= j, c[np.abs(i - j)], np.conj(c[np.abs(i - j)]))
    its = int(r.get('iter', r.get('iters', r.get('n_iter', -1))))
    return Chat, its
