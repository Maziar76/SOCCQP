"""
sdp_admm.py -- Shor SDP relaxation of

    min x'Qx + q'x   s.t.  ||x-c||^2 <= (b'x-a)^2 ,  b'x >= a            (P)

    min  <C,Y>   Y = [[1 x'],[x X]] >= 0 (PSD),
         Y00 = 1,
         <I-bb', X> - 2 (c-ab)'x + c'c - a^2 <= 0      (lifted squared constraint)
         b'x - a >= 0

Solved by the alternating-direction augmented-Lagrangian method of Wen, Goldfarb, Yin (2010)
for  min <C,X> s.t. A(X)=b, X >= 0, with the two inequalities turned into equalities by
nonnegative slack variables (scalar PSD blocks).  The matrix A A* is only 3 x 3; each
iteration costs one dense symmetric eigendecomposition of size n+1.

No SDP library is available in this environment, so this is a self-written first-order
solver: its accuracy is moderate (about 1e-5 relative residuals).  The reported dual value
b'y is a lower bound on the SDP value (and on the optimum of (P)) only up to that accuracy.
"""
import time
import numpy as np


def shor_admm(inst, tol=1e-6, maxit=20000, mu0=None, verbose=False, time_limit=None):
    Q, q, b, c, a = (inst[k] for k in ("Q", "q", "b", "c", "a"))
    n = len(q)
    N = n + 1
    # --- data (scaled) ---
    C = np.zeros((N, N))
    C[0, 1:] = 0.5 * q
    C[1:, 0] = 0.5 * q
    C[1:, 1:] = Q
    sC = max(np.linalg.norm(C), 1e-12)
    C = C / sC
    A1 = np.zeros((N, N)); A1[0, 0] = 1.0
    A2 = np.zeros((N, N))
    cm = c - a * b
    A2[0, 1:] = -cm
    A2[1:, 0] = -cm
    A2[1:, 1:] = np.eye(n) - np.outer(b, b)
    A3 = np.zeros((N, N))
    A3[0, 1:] = 0.5 * b
    A3[1:, 0] = 0.5 * b
    bvec = np.array([1.0, a * a - c @ c, a])
    As = [A1, A2, A3]

    # row scaling so that the rows of A have comparable norm
    rn = np.array([np.sqrt(np.sum(Ai * Ai) + (1.0 if i > 0 else 0.0)) for i, Ai in enumerate(As)])
    rs = 1.0 / np.maximum(rn, 1e-12)
    As = [Ai * r for Ai, r in zip(As, rs)]
    bvec = bvec * rs
    sl = np.array([0.0, rs[1], -rs[2]])          # slack coefficients of constraints 2 and 3
    G = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            G[i, j] = np.sum(As[i] * As[j])
    G[1, 1] += sl[1] ** 2
    G[2, 2] += sl[2] ** 2
    Ginv = np.linalg.inv(G)
    bn = np.linalg.norm(bvec)
    Cn = np.linalg.norm(C)

    def Aop(Y, s):
        return np.array([np.sum(As[0] * Y), np.sum(As[1] * Y) + sl[1] * s[0], np.sum(As[2] * Y) + sl[2] * s[1]])

    def Aadj(y):
        return y[0] * As[0] + y[1] * As[1] + y[2] * As[2], np.array([sl[1] * y[1], sl[2] * y[2]])

    mu = mu0 if mu0 is not None else 1.0
    X = np.zeros((N, N)); Xs = np.zeros(2)
    S = np.zeros((N, N)); Ss = np.zeros(2)
    t0 = time.perf_counter()
    best = None
    for it in range(1, maxit + 1):
        rhs = mu * (Aop(X, Xs) - bvec) + Aop(S - C, Ss)
        y = -Ginv @ rhs
        AY, As_s = Aadj(y)
        V = C - AY - mu * X
        Vs = -As_s - mu * Xs
        w, U = np.linalg.eigh(0.5 * (V + V.T))
        pos = w > 0
        S = (U[:, pos] * w[pos]) @ U[:, pos].T
        Vneg = (U[:, ~pos] * (-w[~pos])) @ U[:, ~pos].T
        X = Vneg / mu
        Ss = np.maximum(Vs, 0.0)
        Xs = np.maximum(-Vs, 0.0) / mu
        if it % 10 == 0 or it == 1:
            AX = Aop(X, Xs)
            pinf = np.linalg.norm(AX - bvec) / (1.0 + bn)
            AY2, As2 = Aadj(y)
            dinf = np.sqrt(np.sum((AY2 + S - C) ** 2) + np.sum((As2 + Ss) ** 2)) / (1.0 + Cn)
            pobj = np.sum(C * X)
            dobj = bvec @ y
            gap = abs(pobj - dobj) / (1.0 + abs(pobj) + abs(dobj))
            if verbose and it % 200 == 0:
                print(it, f"p {pinf:.2e} d {dinf:.2e} gap {gap:.2e} pobj {pobj*sC:.6f} dobj {dobj*sC:.6f} mu {mu:.2e}")
            if max(pinf, dinf, gap) < tol:
                break
            if it % 50 == 0:                     # residual balancing
                if pinf > 10 * dinf:
                    mu = min(mu * 1.5, 1e4)
                elif dinf > 10 * pinf:
                    mu = max(mu / 1.5, 1e-4)
            if time_limit and time.perf_counter() - t0 > time_limit:
                break
    x = X[1:, 0] if X[0, 0] > 1e-10 else X[1:, 0]
    return dict(dual=float(dobj * sC), primal=float(pobj * sC), iters=it, pinf=float(pinf), dinf=float(dinf),
                gap=float(gap), time=time.perf_counter() - t0, converged=bool(max(pinf, dinf, gap) < tol))
