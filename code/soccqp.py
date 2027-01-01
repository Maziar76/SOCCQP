"""
soccqp.py -- numerical implementation of the candidate-generation and
certification procedure for

    min  x'Qx + q'x     s.t.  ||x - c|| <= b'x - a          (P)

following the structure of the paper (Algorithms 1-2):

  n = 1                         exact scalar solution
  b = 0                         infeasible / singleton / classical TRS
  ||b|| <= 1, b'c < a           infeasible
  0 < ||b|| < 1, b'c = a        singleton {c}
  ||b|| = 1, b'c = a            parabolic ray (Theorem "parabolic-ray")
  ||b|| = 1, b'c > a            boundedness (Thm c1<0) + multiplier method
  ||b|| > 1                     boundedness (Thm b>1, incl. critical eta=0
                                numerical Puiseux-exponent estimate), apex
                                global/local tests, multiplier method
  0 < ||b|| < 1, b'c > a        compact branch; multiplier method gives the
                                global solution with a certificate

Everything is tolerance based.  The real-algebraic parts of the paper
(root isolation, quantifier elimination, quartic chart test) are replaced
by documented numerical surrogates and are FLAGGED when they matter.

Independent validation tools (NOT used by the solver):
  slice_reference : exact TRS on every slice y1 = t + 1-D scan in t.
"""
import time
import numpy as np
from scipy.linalg import null_space, eigvals, eigh
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh

# ------------------------------------------------------------------ settings
OPT = dict(
    LAMBDA_MAX=1.0e6,
    GRID=100,                 # points per multiplier interval (each eval is O(n))
    FEAS_TOL=1.0e-6,
    STAT_TOL=1.0e-6,
    SING_TOL=1.0e-9,
    SECOND_ORDER_TOL=1.0e-7,
    DUP_TOL=1.0e-6,
    ZERO_TOL=1.0e-10,
    DENSE_EIG_MAX=300,        # dense tangent test below this n, Lanczos above
)


def f_obj(x, Q, q):
    return float(x @ Q @ x + q @ x)


def orig_slacks(x, b, c, a):
    s = float(b @ x - a)
    return s, s * s - float((x - c) @ (x - c))


def orig_feasible(x, b, c, a, tol=1e-6):
    s, sq = orig_slacks(x, b, c, a)
    return s >= -tol * (1 + abs(s)) and sq >= -tol * (1 + abs(sq) + np.linalg.norm(x - c) ** 2)


# ===================================================================== TRS
def trs_diag(delta, g, c0):
    """min sum(delta v^2) + g.v + c0  s.t. ||v|| <= 1 (diagonal form, exact).
    Returns (value, lam, v, info) with info in {'interior','boundary','hard'}."""
    delta = np.asarray(delta, float)
    g = np.asarray(g, float)
    n = len(delta)
    if n == 0:
        return c0, 0.0, np.zeros(0), "interior"
    dmin = float(delta.min())
    gscale = 1.0 + float(np.linalg.norm(g)) + abs(dmin)
    tol = 1e-12 * gscale
    lo = max(0.0, -dmin)

    def vec(lam):
        den = delta + lam
        return -g / (2.0 * den)

    # interior / lam = 0 candidate
    if dmin >= -1e-14 * gscale:
        zero = np.abs(delta) <= 1e-13 * gscale
        if np.all(np.abs(g[zero]) <= tol):
            v = np.zeros(n)
            v[~zero] = -g[~zero] / (2.0 * delta[~zero])
            if np.linalg.norm(v) <= 1.0 + 1e-12:
                return float(delta @ v ** 2 + g @ v + c0), 0.0, v, "interior"
    # hard case
    at_min = np.abs(delta - (-lo if lo > 0 else dmin)) <= 1e-12 * gscale
    if lo > 0 or dmin <= 1e-13 * gscale:
        edge = -lo if lo > 0 else 0.0
        at_edge = np.abs(delta - edge) <= 1e-11 * gscale
        if at_edge.any() and np.all(np.abs(g[at_edge]) <= 1e-11 * gscale):
            v = np.zeros(n)
            rest = ~at_edge
            v[rest] = -g[rest] / (2.0 * (delta[rest] + lo))
            nv = np.linalg.norm(v)
            if nv < 1.0:
                j = int(np.argmax(at_edge))
                v[j] = np.sqrt(max(0.0, 1.0 - nv ** 2))
                return float(delta @ v ** 2 + g @ v + c0), lo, v, "hard"
    # secular equation ||v(lam)|| = 1, lam > lo
    hi = lo + 0.5 * float(np.linalg.norm(g)) + 1.0
    eps = 1e-14 * max(1.0, lo, hi)

    def phi(lam):
        return float(np.linalg.norm(vec(lam))) - 1.0

    a_ = lo + eps
    try:
        if phi(a_) < 0:      # numerically hard case
            lam = a_
        else:
            lam = brentq(phi, a_, hi, xtol=1e-14, rtol=1e-14, maxiter=300)
    except Exception:
        lam = hi
    v = vec(lam)
    nv = np.linalg.norm(v)
    if nv > 0:
        v = v / max(nv, 1.0)
    return float(delta @ v ** 2 + g @ v + c0), float(lam), v, "boundary"


def trs_from_eig(delta, U, g, c0=0.0):
    """Same as trs() but with a precomputed eigendecomposition A = U diag(delta) U'."""
    val, lam, v, kind = trs_diag(delta, U.T @ g, c0)
    u = U @ v
    sc = 1.0 + abs(delta).max()
    null = np.abs(delta + lam) <= 1e-9 * sc
    V = U[:, null]
    vv = v.copy()
    vv[null] = 0.0
    u0 = U @ vv
    rho2 = max(0.0, 1.0 - float(vv @ vv))
    return dict(value=val, u=u, lam=lam, u0=u0, V=V, rho=float(np.sqrt(rho2)),
                kind=kind, delta=delta, U=U)


def extreme_eigs(A):
    """(lambda_min, lambda_max) of a symmetric matrix; Lanczos for large n."""
    n = A.shape[0]
    if n <= OPT["DENSE_EIG_MAX"]:
        ev = np.linalg.eigvalsh(0.5 * (A + A.T))
        return float(ev[0]), float(ev[-1])
    try:
        lo = eigsh(A, k=1, which="SA", tol=1e-9, maxiter=4000, return_eigenvectors=False)[0]
        hi = eigsh(A, k=1, which="LA", tol=1e-6, maxiter=4000, return_eigenvectors=False)[0]
        return float(lo), float(hi)
    except Exception:
        ev = np.linalg.eigvalsh(0.5 * (A + A.T))
        return float(ev[0]), float(ev[-1])


def trs(A, g, c0=0.0):
    """min u'Au + g'u + c0 over ||u|| <= 1 (dense).  Returns dict with value,
    minimizer, multiplier, and the structured description used by the paper:
    u0, V (basis of Null(A+lam I)), rho (radius in the null space)."""
    A = 0.5 * (A + A.T)
    if A.shape[0] == 0:
        return dict(value=c0, u=np.zeros(0), lam=0.0, u0=np.zeros(0),
                    V=np.zeros((0, 0)), rho=0.0, kind="interior")
    delta, U = np.linalg.eigh(A)
    val, lam, v, kind = trs_diag(delta, U.T @ g, c0)
    u = U @ v
    sc = 1.0 + abs(delta).max()
    null = np.abs(delta + lam) <= 1e-9 * sc
    V = U[:, null]
    # particular solution orthogonal to the null space
    vv = v.copy()
    vv[null] = 0.0
    u0 = U @ vv
    rho2 = max(0.0, 1.0 - float(vv @ vv))
    return dict(value=val, u=u, lam=lam, u0=u0, V=V, rho=float(np.sqrt(rho2)),
                kind=kind, delta=delta, U=U)


# ============================================================== reduction
def reduce_instance(Q, q, b, c, a):
    """Orthogonal reduction with W = Householder reflection mapping e1 -> b/||b||.
    All products are O(n^2) (rank-one updates), W is returned explicitly."""
    n = len(b)
    beta = float(np.linalg.norm(b))
    bhat = b / beta
    u = bhat.copy()
    u[0] -= 1.0
    nu = float(u @ u)
    if nu <= 1e-28:
        W = np.eye(n)
        Qb = Q.copy()
        tau = 0.0
    else:
        tau = 2.0 / nu
        W = np.eye(n) - tau * np.outer(u, u)
        v = Q @ u
        Qb = Q - tau * (np.outer(u, v) + np.outer(v, u)) + (tau * tau * float(u @ v)) * np.outer(u, u)
    Qb = 0.5 * (Qb + Qb.T)
    def Wt(x):                       # W' x = W x  (W symmetric)
        return x - tau * u * float(u @ x)
    qb = Wt(q)
    H = np.eye(n)
    H[0, 0] = 1.0 - beta ** 2
    ct = -2.0 * Wt(c - a * b)
    d = float(a * a - c @ c)
    return dict(W=W, Qb=Qb, qb=qb, H=H, ct=ct, d=d, beta=beta, a=float(a), yc=Wt(c))


def gval(y, R):
    H0 = R["H"][0, 0]
    return float(H0 * y[0] ** 2 + y[1:] @ y[1:] + R["ct"] @ y - R["d"])


# ======================================================= boundedness tests
def boundedness(R, tol_rel=1e-10, eig=None):
    """Paper's boundedness classification for the reduced problem.
    Returns dict(status in {'bounded','unbounded','critical'}, detail...)."""
    Qb, qb, ct, beta = R["Qb"], R["qb"], R["ct"], R["beta"]
    n = len(qb)
    sc = 1.0 + np.abs(Qb).max() + np.abs(qb).max()
    tol = tol_rel * sc
    q11 = Qb[0, 0]
    q12 = Qb[1:, 0]
    Q22 = Qb[1:, 1:]
    out = dict(status="bounded", rule="")
    if eig is None and beta >= 1 - 1e-12 and n > 1:
        dd, UU = np.linalg.eigh(0.5 * (Q22 + Q22.T))
        eig = (dd, UU)
    if beta < 1 - 1e-12:
        out.update(status="bounded", rule="compact_ellipsoid")
        return out
    if abs(beta - 1.0) <= 1e-12:
        c1 = ct[0]
        c2 = ct[1:]
        q1 = qb[0]
        q2 = qb[1:]
        if c1 > tol:
            return dict(status="bounded", rule="c1>0 (cannot occur for feasible data)")
        if abs(c1) <= tol:           # ray case handled elsewhere; theorem c1=0
            if q11 < -tol:
                return dict(status="unbounded", rule="c1=0,q11<0")
            if q11 > tol:
                return dict(status="bounded", rule="c1=0,q11>0")
            r0 = R["d"] + 0.25 * c2 @ c2
            phi0 = q1 - q12 @ c2 - 2 * np.sqrt(max(r0, 0.0)) * np.linalg.norm(q12)
            return dict(status="unbounded" if phi0 < -tol else "bounded",
                        rule="c1=0,q11=0,phi0")
        # c1 < 0
        if q11 < -tol:
            return dict(status="unbounded", rule="c1<0,q11<0")
        if q11 > tol:
            return dict(status="bounded", rule="c1<0,q11>0")
        if np.linalg.norm(q12) > tol:
            return dict(status="unbounded", rule="c1<0,q11=0,q12!=0")
        lmin = float(eig[0][0]) if n > 1 else 0.0
        phi = q1 - c1 * min(lmin, 0.0) if lmin <= tol else q1
        if phi < -tol:
            return dict(status="unbounded", rule="phi<0")
        if phi > tol:
            return dict(status="bounded", rule="phi>0")
        # phi = 0 : psi
        if lmin > tol:
            psi = 0.0
        else:
            lam_s = min(lmin, 0.0)
            ev, Ue = eig
            sel = np.abs(ev - lam_s) <= 1e-9 * (1 + abs(ev).max())
            V = Ue[:, sel]
            psi = -float(np.linalg.norm(V.T @ (q2 - lam_s * c2)))
        return dict(status="unbounded" if psi < -tol else "bounded",
                    rule="phi=0,psi", psi=psi)
    # beta > 1
    h = beta ** 2 - 1.0
    sh = np.sqrt(h)
    Hinv_ct = ct.copy()
    Hinv_ct[0] = ct[0] / (1.0 - beta ** 2)
    qhat = qb - Qb @ Hinv_ct
    qh1, qh2 = qhat[0], qhat[1:]
    if q11 < -tol:
        return dict(status="unbounded", rule="q11<0")
    S = trs_from_eig(h * eig[0], eig[1], 2 * sh * q12, 0.0)          # phi_* = value
    phis = S["value"]
    crit = q11 + phis
    out = dict(phi_star=phis, q11=q11)
    if crit < -tol:
        out.update(status="unbounded", rule="q11+phi*<0")
        return out
    if crit > tol:
        out.update(status="bounded", rule="q11+phi*>0")
        return out
    eta = qh1 + sh * float(qh2 @ S["u0"]) - S["rho"] * sh * float(
        np.linalg.norm(S["V"].T @ qh2)) if S["V"].shape[1] else qh1 + sh * float(qh2 @ S["u"])
    out["eta_star"] = eta
    etol = 1e-5 * sc        # TRS minimizers of flat problems are only accurate to ~eps^(1/4)
    if eta < -etol:
        out.update(status="unbounded", rule="eta*<0")
        return out
    if eta > etol:
        out.update(status="bounded", rule="eta*>0")
        return out
    # critical eta* = 0 : numerical Puiseux exponent of m(eps)
    eps = np.geomspace(1e-7, 1e-3, 13)
    m = []
    for e in eps:
        r = trs_from_eig(h * eig[0], eig[1], 2 * sh * q12 + e * sh * qh2, q11 + e * qh1)
        m.append(r["value"])
    m = np.array(m)
    if np.all(np.abs(m) <= 1e-13 * sc):
        out.update(status="bounded", rule="critical: m=0", puiseux_p=np.inf)
        return out
    neg = m < -1e-14 * sc
    if neg.sum() < 4:
        out.update(status="bounded", rule="critical: m~0", puiseux_p=np.inf)
        return out
    pfit = float(np.polyfit(np.log(eps[neg]), np.log(-m[neg]), 1)[0])
    out.update(status="unbounded" if pfit < 2 - 0.05 else "bounded",
               rule="critical: Puiseux fit", puiseux_p=pfit)
    if abs(pfit - 2) < 0.15:
        out["status"] = "critical"
    return out


# ========================================== O(n) secular evaluator (eig basis)
class Secular:
    """g(lam) = y(lam)'H y(lam) + ct'y(lam) - d with M(lam) y = r(lam)/2,
    evaluated in O(n) after one symmetric eigendecomposition of Q_bar[1:,1:]."""

    def __init__(self, R):
        Qb, qb, ct = R["Qb"], R["qb"], R["ct"]
        self.h0 = R["H"][0, 0]
        self.d = R["d"]
        self.n = len(qb)
        Q11 = 0.5 * (Qb[1:, 1:] + Qb[1:, 1:].T)
        self.delta, U = np.linalg.eigh(Q11)
        self.U = U
        self.w = U.T @ Qb[1:, 0]
        self.qt = U.T @ qb[1:]
        self.ch = U.T @ ct[1:]
        self.q00, self.q0, self.c0 = Qb[0, 0], qb[0], ct[0]
        self.dscale = max(1.0, float(np.abs(self.delta).max()))
        self.calls = 0

    def g(self, lam):
        self.calls += 1
        den = self.delta + lam
        if np.min(np.abs(den)) <= 1e-12 * max(self.dscale, abs(lam)):
            return np.nan
        zb = -0.5 * (self.qt + lam * self.ch) / den
        v = self.w / den
        wv = float(self.w @ v)
        m00 = self.q00 + lam * self.h0
        sch = m00 - wv
        if abs(sch) <= 1e-13 * max(1.0, abs(m00), abs(wv)):
            return np.nan
        y0 = (-0.5 * (self.q0 + lam * self.c0) - float(self.w @ zb)) / sch
        z = zb - v * y0
        return float(self.h0 * y0 * y0 + z @ z + self.c0 * y0 + self.ch @ z - self.d)


def _y_full(self, lam):
    den = self.delta + lam
    if np.min(np.abs(den)) <= 1e-12 * max(self.dscale, abs(lam)):
        return None
    zb = -0.5 * (self.qt + lam * self.ch) / den
    v = self.w / den
    wv = float(self.w @ v)
    m00 = self.q00 + lam * self.h0
    sch = m00 - wv
    if abs(sch) <= 1e-13 * max(1.0, abs(m00), abs(wv)):
        return None
    y0 = (-0.5 * (self.q0 + lam * self.c0) - float(self.w @ zb)) / sch
    z = zb - v * y0
    y = np.concatenate(([y0], self.U @ z))
    return y if np.all(np.isfinite(y)) else None


def _g_vec(self, lams):
    """Vectorized g over an array of multipliers (same formulas as g, NaN where degenerate)."""
    lams = np.asarray(lams, float)
    out = np.full(lams.shape, np.nan)
    n1 = len(self.delta)
    chunk = max(8, int(2_000_000 // max(n1, 1)))
    for st in range(0, len(lams), chunk):
        lam = lams[st:st + chunk]
        den = self.delta[None, :] + lam[:, None]
        bad = np.min(np.abs(den), axis=1) <= 1e-12 * np.maximum(self.dscale, np.abs(lam))
        den = np.where(bad[:, None], 1.0, den)
        zb = -0.5 * (self.qt[None, :] + lam[:, None] * self.ch[None, :]) / den
        v = self.w[None, :] / den
        wv = v @ self.w
        m00 = self.q00 + lam * self.h0
        sch = m00 - wv
        bad |= np.abs(sch) <= 1e-13 * np.maximum(1.0, np.maximum(np.abs(m00), np.abs(wv)))
        sch = np.where(bad, 1.0, sch)
        y0 = (-0.5 * (self.q0 + lam * self.c0) - zb @ self.w) / sch
        z = zb - v * y0[:, None]
        g = self.h0 * y0 * y0 + np.sum(z * z, axis=1) + self.c0 * y0 + z @ self.ch - self.d
        g[bad] = np.nan
        out[st:st + chunk] = g
    self.calls += len(lams)
    return out


Secular.g_vec = _g_vec
Secular.y_full = _y_full


def dense_y(lam, R):
    M = R["Qb"] + lam * R["H"]
    rhs = -0.5 * (R["qb"] + lam * R["ct"])
    try:
        y = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return None
    return y if np.all(np.isfinite(y)) else None


def multiplier_poles(R):
    """Real lam in [0,LAMBDA_MAX] with det(Qb + lam H) = 0."""
    Qb, H, beta = R["Qb"], R["H"], R["beta"]
    n = len(R["qb"])
    L = OPT["LAMBDA_MAX"]
    if abs(beta - 1.0) <= 1e-12:
        sc = 1.0 + np.abs(Qb).max()
        if abs(Qb[0, 0]) <= 1e-12 * sc and np.linalg.norm(Qb[1:, 0]) <= 1e-12 * sc:
            return [], True          # det M identically zero
    with np.errstate(all="ignore"):
        ev = eigvals(-Qb, H, check_finite=False)
    poles = []
    for z in ev:
        if not np.isfinite(z):
            continue
        if abs(np.imag(z)) <= 1e-7 * (1.0 + abs(np.real(z))):
            lam = float(np.real(z))
            if -1e-9 <= lam <= L:
                poles.append(max(0.0, lam))
    poles.sort()
    uniq = []
    for z in poles:
        if not uniq or abs(z - uniq[-1]) > 1e-7 * (1 + z):
            uniq.append(z)
    return uniq, False


def poles_fast(ev):
    """Real roots lam in [0, LAMBDA_MAX] of det(Qb + lam H) = Pi(delta_i+lam) * s(lam),
    s(lam) = q00 + h0 lam - sum w_i^2/(delta_i+lam), WITHOUT a QZ computation.
    Returns (special, simple, identically_singular):
      special = poles at -delta of repeated or deflated (w=0) eigenvalue clusters,
      simple  = roots of s (isolated exactly: on each interval between poles of s,
                s' is convex, so s has at most three monotone pieces)."""
    L = OPT["LAMBDA_MAX"]
    h0, q00 = ev.h0, ev.q00
    delta, w = ev.delta, ev.w
    wn = float(np.linalg.norm(w))
    sc = 1.0 + abs(q00) + float(np.abs(delta).max()) if len(delta) else 1.0
    if abs(h0) <= 1e-12 and abs(q00) <= 1e-12 * sc and wn <= 1e-12 * sc:
        return [], [], True, set()
    tol_d = 1e-9 * max(1.0, float(np.abs(delta).max()))
    wtol2 = (1e-11 * (1.0 + wn)) ** 2
    # clusters of (numerically) equal eigenvalues
    brk = np.flatnonzero(np.diff(delta) > tol_d) + 1
    starts = np.r_[0, brk]
    ends = np.r_[brk, len(delta)]
    dc, Wc, special = [], [], []
    for st, en in zip(starts, ends):
        dj = float(delta[st:en].mean())
        mj = en - st
        Wj = float(w[st:en] @ w[st:en])
        lam = -dj
        if (mj >= 2 or Wj <= wtol2) and -1e-9 <= lam <= L:
            special.append(max(0.0, lam))
        if Wj > wtol2:
            dc.append(dj)
            Wc.append(Wj)
    dc = np.array(dc)
    Wc = np.array(Wc)

    def s0(l):
        return q00 + h0 * l - float(np.sum(Wc / (dc + l)))

    def s1(l):
        return h0 + float(np.sum(Wc / (dc + l) ** 2))

    def s2(l):
        return -2.0 * float(np.sum(Wc / (dc + l) ** 3))

    act = sorted(float(-d_) for d_ in dc if -1e-12 <= -d_ < L)
    bpts = [0.0] + [p for p in act if p > 1e-12] + [L]
    left_pole0 = any(p <= 1e-12 for p in act)
    simple = []
    for i in range(len(bpts) - 1):
        a_, b_ = bpts[i], bpts[i + 1]
        lp = (i > 0) or left_pole0
        rp = (i < len(bpts) - 2)
        wid = b_ - a_
        if wid <= 0:
            continue
        lo, hi = a_, b_
        if lp:
            eps = 1e-8 * wid
            while eps > 1e-15 * max(1.0, b_) and s0(a_ + eps) >= 0:
                eps /= 10.0
            lo = a_ + eps
        if rp:
            eps = 1e-8 * wid
            while eps > 1e-15 * max(1.0, b_) and s0(b_ - eps) <= 0:
                eps /= 10.0
            hi = b_ - eps
        if hi <= lo:
            continue
        crit = []
        if h0 < 0 and len(dc):
            if s2(lo) >= 0:
                lm = lo
            elif s2(hi) <= 0:
                lm = hi
            else:
                try:
                    lm = brentq(s2, lo, hi, xtol=1e-14 * max(1.0, hi), rtol=1e-14)
                except Exception:
                    lm = 0.5 * (lo + hi)
            m = s1(lm)
            if m < 0:
                if lm > lo and s1(lo) > 0:
                    try:
                        crit.append(brentq(s1, lo, lm, xtol=1e-14 * max(1.0, hi), rtol=1e-14))
                    except Exception:
                        pass
                if lm < hi and s1(hi) > 0:
                    try:
                        crit.append(brentq(s1, lm, hi, xtol=1e-14 * max(1.0, hi), rtol=1e-14))
                    except Exception:
                        pass
        pts = [lo] + sorted(crit) + [hi]
        vals = [s0(p_) for p_ in pts]
        for j in range(len(pts) - 1):
            if vals[j] == 0.0:
                simple.append(pts[j])
            elif vals[j] * vals[j + 1] < 0:
                try:
                    simple.append(brentq(s0, pts[j], pts[j + 1], xtol=1e-14 * max(1.0, pts[j + 1]),
                                         rtol=1e-14, maxiter=300))
                except Exception:
                    pass
    dense_req = set()
    # pole at lam = 0 (singular Qb): s(0) = 0 up to rounding, which sign tests can miss
    if not left_pole0:
        s_at0 = s0(0.0)
        sc_s = 1.0 + abs(q00) + (float(np.sum(Wc / np.abs(dc))) if len(dc) and np.all(np.abs(dc) > 0) else 0.0)
        if abs(s_at0) <= 1e-9 * sc_s:
            special.append(0.0)
            dense_req.add(0.0)
    # merge near-equal poles (as the QZ-based routine did); a simple root coinciding with a
    # special pole is treated as special (dense analysis, kernel of dimension >= 2)
    special = sorted(special)
    sp_u = []
    for z in special:
        if not sp_u or abs(z - sp_u[-1]) > 1e-7 * (1 + z):
            sp_u.append(z)
        elif z in dense_req or sp_u[-1] in dense_req:
            dense_req.add(sp_u[-1])
    si_u = []
    for z in sorted(simple):
        hit = [t for t in sp_u if abs(z - t) <= 1e-7 * (1 + z)]
        if hit:
            dense_req.add(hit[0])          # a root of s coincides with a special pole
            continue
        if si_u and abs(z - si_u[-1]) <= 1e-7 * (1 + z):
            continue
        si_u.append(z)
    return sp_u, si_u, False, dense_req


def simple_pole_consistent(ev, lam):
    """O(n) test whether the (generically one-dimensional) kernel of M(lam) at a simple root
    of s is consistent with the right-hand side.  Conservative (True => do the dense analysis)."""
    den = ev.delta + lam
    if np.min(np.abs(den)) <= 1e-10 * max(ev.dscale, abs(lam)):
        return True
    zv = -ev.w / den
    rho_t = -0.5 * (ev.qt + lam * ev.ch)
    rho0 = -0.5 * (ev.q0 + lam * ev.c0)
    vr = rho0 + float(zv @ rho_t)
    nv = np.sqrt(1.0 + float(zv @ zv))
    rn = np.sqrt(rho0 * rho0 + float(rho_t @ rho_t))
    return abs(vr) / nv <= 1e-5 * (1.0 + rn)


def special_pole_consistent(ev, lam):
    """O(n) consistency test at a pole created by a repeated or deflated (w=0) eigenvalue cluster.
    The kernel of M(lam) is then (0; span of the cluster eigenvectors orthogonal to w_cluster);
    consistency means the cluster part of the eigenbasis right-hand side is parallel to w_cluster.
    Conservative: True => dense analysis."""
    tol_d = 1e-9 * max(1.0, float(np.abs(ev.delta).max()))
    cl = np.flatnonzero(np.abs(ev.delta + lam) <= 2 * tol_d)
    if len(cl) == 0:
        return True
    rho_t = -0.5 * (ev.qt + lam * ev.ch)
    rho0 = -0.5 * (ev.q0 + lam * ev.c0)
    rn = np.sqrt(rho0 * rho0 + float(rho_t @ rho_t))
    rc = rho_t[cl]
    wc = ev.w[cl]
    nw = float(np.linalg.norm(wc))
    if nw > 1e-10 * (1.0 + float(np.linalg.norm(ev.w))):
        if len(cl) == 1:
            return True                     # not a pole by this mechanism: be safe
        rc = rc - (rc @ wc) / (nw * nw) * wc
    return float(np.linalg.norm(rc)) <= 1e-5 * (1.0 + rn)


def _grid(left, right, npts, last):
    t = np.linspace(0, 1, npts)
    cos = 0.5 * (1 - np.cos(np.pi * t))
    w = right - left
    parts = [cos]
    parts.append(np.geomspace(1e-12, 1.0, npts))         # clustering at left
    parts.append(1.0 - np.geomspace(1e-12, 1.0, npts))   # clustering at right
    s = np.unique(np.concatenate(parts))
    s = s[(s > 1e-13) & (s < 1 - 1e-13)]
    return left + w * s


def regular_roots(ev, poles):
    L = OPT["LAMBDA_MAX"]
    cuts = sorted(set([0.0] + [p for p in poles if 1e-10 < p < L] + [L]))
    roots = []
    scale_g = 1.0 + abs(ev.d)
    for left, right in zip(cuts[:-1], cuts[1:]):
        grid = _grid(left, right, OPT["GRID"], right == L)
        vals = ev.g_vec(grid)
        fin = np.isfinite(vals)
        for j in range(len(grid) - 1):
            if not (fin[j] and fin[j + 1]):
                continue
            f1, f2 = vals[j], vals[j + 1]
            if f1 == 0.0:
                roots.append(float(grid[j]))
            elif f1 * f2 < 0:
                try:
                    roots.append(float(brentq(ev.g, grid[j], grid[j + 1],
                                              xtol=1e-13, rtol=1e-13, maxiter=200)))
                except Exception:
                    pass
        av = np.abs(vals)
        for j in range(1, len(grid) - 1):
            if not np.all(fin[j - 1:j + 2]):
                continue
            if av[j] < av[j - 1] and av[j] <= av[j + 1] and vals[j - 1] * vals[j] > 0 \
                    and vals[j] * vals[j + 1] > 0:
                try:
                    o = minimize_scalar(lambda z: abs(ev.g(z)), bounds=(grid[j - 1], grid[j + 1]),
                                        method="bounded", options={"xatol": 1e-13})
                    if abs(o.fun) <= 1e-9 * scale_g * (1 + abs(o.x)):
                        roots.append(float(o.x))
                except Exception:
                    pass
    # A large root must be small RELATIVE to g nearby.  Near an apex g ~ C/lambda^2
    # is tiny but never zero, and an absolute tolerance accepts false roots there.
    def genuine(z):
        if z <= 100.0:
            return True
        near = np.abs([ev.g(0.5 * z), ev.g(2.0 * z)])
        return bool(abs(ev.g(z)) <= 1e-3 * np.nanmax(near))

    roots = sorted(z for z in roots if genuine(z))
    uniq = []
    for z in roots:
        if not uniq or abs(z - uniq[-1]) > 1e-9 * (1 + z):
            uniq.append(z)
    return uniq


# ========================================== singular multipliers (any nullity)
def singular_family(lam, R):
    """Paper Thms singular-candidates / reduced-feasibility / max-solvability.
    Returns (list of representative y, status, nullity)."""
    Qb, qb, H, ct, d, beta, a = (R[k] for k in ("Qb", "qb", "H", "ct", "d", "beta", "a"))
    n = len(qb)
    M = 0.5 * ((Qb + lam * H) + (Qb + lam * H).T)
    rhs = -0.5 * (qb + lam * ct)
    ev, U = np.linalg.eigh(M)
    sc = max(1.0, np.abs(ev).max())
    null = np.abs(ev) <= OPT["SING_TOL"] * sc
    k = int(null.sum())
    if k == 0:
        return [], "not_singular", 0
    V = U[:, null]
    if np.linalg.norm(V.T @ rhs) > 1e-7 * (1.0 + np.linalg.norm(rhs)):
        return [], "inconsistent", k
    Ur = U[:, ~null]
    yp = Ur @ ((Ur.T @ rhs) / ev[~null]) if Ur.shape[1] else np.zeros(n)
    A_w = V.T @ H @ V
    b_w = 2.0 * V.T @ (H @ yp) + V.T @ ct
    c_w = gval(yp, R)
    v0 = V[0, :]
    nu = float(np.linalg.norm(v0))
    h0 = H[0, 0]
    pts = []
    sc2 = 1.0 + abs(c_w) + np.linalg.norm(b_w)
    if k == 1:
        A, B, C = float(A_w[0, 0]), float(b_w[0]), c_w
        if abs(A) <= 1e-12 * sc2:
            if abs(B) <= 1e-12 * sc2:
                if abs(C) <= 1e-9 * sc2:
                    pts_w = [np.array([0.0])]
                    status = "continuous_singular_family"
                else:
                    return [], "no_boundary_intersection", k
            else:
                pts_w = [np.array([-C / B])]
                status = "nullity_one"
        else:
            disc = B * B - 4 * A * C
            if disc < -1e-9 * sc2 ** 2:
                return [], "no_boundary_intersection", k
            sq = np.sqrt(max(0.0, disc))
            pts_w = [np.array([(-B + sq) / (2 * A)]), np.array([(-B - sq) / (2 * A)])]
            status = "nullity_one"
        for w in pts_w:
            pts.append(yp + V @ w)
        return pts, status, k
    # k >= 2 : reduce with the spectral structure  V'HV = I + (h0-1) v0 v0'
    if nu > 1e-12:
        u1 = v0 / nu
        B_ = np.linalg.qr(np.column_stack([u1, np.eye(k)]))[0][:, :k]
        B_[:, 0] = u1
        # complete to orthonormal basis with u1 first
        Qm, _ = np.linalg.qr(np.column_stack([u1, np.random.default_rng(0).normal(size=(k, k - 1))]))
        if Qm[:, 0] @ u1 < 0:
            Qm[:, 0] *= -1
        B_ = Qm
    else:
        B_ = np.eye(k)
    bh = B_.T @ b_w
    a1 = 1.0 + (h0 - 1.0) * nu ** 2
    if nu <= 1e-12:
        a1 = 1.0
    Kc = 0.25 * float(bh[1:] @ bh[1:]) - c_w if nu > 1e-12 else 0.25 * float(bh @ bh) - c_w

    def build(s):
        rho = Kc - a1 * s * s - bh[0] * s
        if rho < 0:
            rho = 0.0
        perp = -0.5 * bh[1:] + np.sqrt(rho) * np.eye(k - 1)[:, 0]
        return B_ @ np.concatenate([[s], perp])

    if nu <= 1e-12:
        # first coordinate fixed by yp: branch is constant
        if beta * yp[0] < a - 1e-9 * (1 + abs(a)):
            return [], "branch_infeasible", k
        if Kc < -1e-9 * sc2:
            return [], "no_boundary_intersection", k
        w = -0.5 * bh + np.sqrt(max(Kc, 0.0)) * np.eye(k)[:, 0]
        return [yp + V @ (B_ @ w)], "family_nullity_%d" % k, k
    smin = (a / beta - yp[0]) / nu
    # rho(s) >= 0 intervals
    cand = []
    qa, qb_, qc = -a1, -bh[0], Kc          # rho = qa s^2 + qb s + qc
    if abs(qa) <= 1e-12:
        if abs(qb_) <= 1e-12:
            if qc >= -1e-9 * sc2:
                cand = [smin, smin + 1.0]
        else:
            r = -qc / qb_
            cand = [max(smin, r) + (1.0 if qb_ > 0 else 0.0)] if qb_ > 0 else \
                   ([smin] if smin <= r else [])
    else:
        disc = qb_ ** 2 - 4 * qa * qc
        if disc >= -1e-12 * sc2 ** 2:
            sq = np.sqrt(max(disc, 0.0))
            r1, r2 = sorted([(-qb_ - sq) / (2 * qa), (-qb_ + sq) / (2 * qa)])
            if qa < 0:   # rho >= 0 on [r1, r2]
                lo_, hi_ = max(r1, smin), r2
                if lo_ <= hi_:
                    cand = [0.5 * (lo_ + hi_)]
            else:        # rho >= 0 outside (r1, r2)
                if smin <= r1:
                    cand = [smin if smin <= r1 else r1]
                    cand.append(max(smin, r2) + 1.0)
                else:
                    cand = [max(smin, r2) + 1.0]
    if not cand:
        return [], "branch_or_boundary_infeasible", k
    for s in cand[:1]:
        pts.append(yp + V @ build(float(s)))
    return pts, "family_nullity_%d" % k, k



def _screen_pole(lam, R):
    """Cheap test (inverse iteration on a 3-vector block with one LU) whether a
    pole can carry a consistent stationary family.  Returns True if the dense
    nullspace analysis is needed.  Conservative: only a clearly nullity-1,
    clearly inconsistent pole is skipped."""
    from scipy.linalg import lu_factor, lu_solve
    n = len(R["qb"])
    if n <= 120:
        return True
    M = R["Qb"] + lam * R["H"]
    M = 0.5 * (M + M.T)
    sc = max(1.0, float(np.abs(M).max()))
    rhs = -0.5 * (R["qb"] + lam * R["ct"])
    try:
        lu = lu_factor(M + 1e-12 * sc * np.eye(n))
    except Exception:
        return True
    X = np.random.default_rng(1).normal(size=(n, 3))
    for _ in range(3):
        X = lu_solve(lu, X)
        X, _ = np.linalg.qr(X)
    T = X.T @ M @ X
    ev, Ev = np.linalg.eigh(0.5 * (T + T.T))
    if abs(ev[0]) > 1e-6 * sc:
        return False                       # numerically not singular at all
    if abs(ev[1]) <= 1e-6 * sc:
        return True                        # nullity >= 2 -> dense path
    v = X @ Ev[:, 0]
    return abs(float(v @ rhs)) <= 1e-5 * (1.0 + np.linalg.norm(rhs))

# ================================================ KKT record + 2nd order
def _tangent_min_eig(M, gvec):
    n = len(gvec)
    ng = np.linalg.norm(gvec)
    if ng < 1e-14:
        return float(np.linalg.eigvalsh(M).min())
    gv = gvec / ng
    if n <= OPT["DENSE_EIG_MAX"]:
        from scipy.linalg import qr
        Z = qr(gv.reshape(-1, 1), mode="full")[0][:, 1:]
        return float(np.linalg.eigvalsh(Z.T @ M @ Z).min())
    sigma = float(np.linalg.norm(M, "fro")) + 1.0

    def mv(v):
        v = np.asarray(v).ravel()
        pv = v - gv * (gv @ v)
        w = M @ pv
        return w - gv * (gv @ w) + sigma * gv * (gv @ v)

    op = LinearOperator((n, n), matvec=mv, dtype=float)
    try:
        val = eigsh(op, k=1, which="SA", tol=1e-9, maxiter=5000, return_eigenvectors=False)
        return float(val[0])
    except Exception:
        from scipy.linalg import qr
        Z = qr(gv.reshape(-1, 1), mode="full")[0][:, 1:]
        return float(np.linalg.eigvalsh(Z.T @ M @ Z).min())


def kkt_record(y, lam, R, ctype, extra=None):
    """Check KKT of the *original* branch-aware problem at y with multiplier lam
    on the squared constraint (mu = 0 away from the apex, Thm tangency)."""
    Qb, qb, H, ct, beta, a = (R[k] for k in ("Qb", "qb", "H", "ct", "beta", "a"))
    if lam < -1e-8:
        return None
    g = gval(y, R)
    lin = float(beta * y[0] - a)
    gs = 1.0 + abs(R["d"]) + float(y @ y)
    if g > OPT["FEAS_TOL"] * gs or lin < -OPT["FEAS_TOL"] * (1 + abs(a) + abs(y[0])):
        return None
    if "yc" in R:          # strict feasibility in the unsquared SOC form (rejects near-apex artifacts)
        dist = float(np.linalg.norm(y - R["yc"]))
        if dist - float(beta * y[0] - a) > 1e-8 * (1.0 + dist):
            return None
    gf = 2.0 * Qb @ y + qb
    gg = 2.0 * H @ y + ct
    stat = gf + lam * gg
    sres = float(np.linalg.norm(stat)) / (1.0 + np.linalg.norm(gf))
    if sres > OPT["STAT_TOL"]:
        return None
    M = 0.5 * ((Qb + lam * H) + (Qb + lam * H).T)
    on_bdry = abs(g) <= 1e-5 * gs
    if on_bdry and np.linalg.norm(gg) > 1e-10:
        tmin = _tangent_min_eig(M, gg)
    else:
        tmin = float(np.linalg.eigvalsh(M).min())
    rec = dict(y=y.copy(), lam=float(lam), obj=float(y @ Qb @ y + qb @ y),
               quad_slack=-g, lin_slack=lin, stat_res=sres, min_tangent_eig=tmin,
               type=ctype, grad_g_norm=float(np.linalg.norm(gg)))
    sc = 1.0 + np.abs(M).max()
    rec["second_order_ok"] = tmin >= -OPT["SECOND_ORDER_TOL"] * sc
    rec["strict_local"] = tmin > OPT["SECOND_ORDER_TOL"] * sc
    rec["degenerate_psd"] = rec["second_order_ok"] and not rec["strict_local"]
    # lambda = 0 on the boundary: the critical cone is a half-space, so M >= 0 is needed
    if on_bdry and abs(lam) <= 1e-8 and np.linalg.norm(gg) > 1e-10:
        w, V = np.linalg.eigh(M)
        ztol = OPT["SECOND_ORDER_TOL"] * sc
        rec["second_order_ok"] = bool(w[0] >= -ztol)
        N = V[:, np.abs(w) <= ztol]
        rec["strict_local"] = rec["second_order_ok"] and (N.shape[1] == 0 or bool(
            np.linalg.norm(N.T @ gg) <= 1e-7 * np.linalg.norm(gg)
            and np.linalg.eigvalsh(N.T @ H @ N)[0] > ztol))
        rec["degenerate_psd"] = False      # fully decided by the theorem
    if extra:
        rec.update(extra)
    return rec


# ======================================================== apex (beta>1)
def apex_tests(inst):
    Q, q, b, c = inst["Q"], inst["q"], inst["b"], inst["c"]
    nb = np.linalg.norm(b)
    e = b / nb
    h = nb ** 2 - 1.0
    sh = np.sqrt(h)
    U = null_space(e.reshape(1, -1))
    pc = 2 * Q @ c + q
    ell = float(e @ pc - sh * np.linalg.norm(U.T @ pc))
    A = h * U.T @ Q @ U
    g = 2 * sh * U.T @ Q @ e
    chi = trs(A, g, float(e @ Q @ e))["value"]
    sc = 1.0 + np.abs(Q).max() + np.linalg.norm(pc)
    tol = 1e-9 * sc
    glob = ell >= -tol and chi >= -tol
    # local test: m_ap(t) >= 0 for small t > 0 (numerical, t-scan)
    if ell > tol:
        local, strict = True, True
        rule = "ell*>0"
    elif ell < -tol:
        local, strict = False, False
        rule = "ell*<0"
    else:
        ts = np.geomspace(1e-9, 1e-4, 12)
        ms = []
        for t in ts:
            Ab = t * h * U.T @ Q @ U
            gb = sh * U.T @ pc + 2 * t * sh * U.T @ Q @ e
            ms.append(trs(Ab, gb, float(pc @ e + t * e @ Q @ e))["value"])
        ms = np.array(ms)
        local = bool(np.all(ms >= -1e-12 * sc))
        strict = bool(np.all(ms > 1e-12 * sc))
        rule = "ell*=0: m_ap scan"
    return dict(ell=ell, chi=chi, global_min=glob, local_min=local, strict_local=strict, rule=rule)


def apex_tests_reduced(R, ev, c):
    """Apex tests (Thms apex-global/local) from the reduced data and the cached eigendecomposition."""
    Qb, qb, W = R["Qb"], R["qb"], R["W"]
    beta = R["beta"]
    h = beta ** 2 - 1.0
    sh = np.sqrt(h)
    yc = W.T @ c
    pb = 2.0 * Qb @ yc + qb
    ell = float(pb[0] - sh * np.linalg.norm(pb[1:]))
    chi = trs_diag(h * ev.delta, 2 * sh * ev.w, float(Qb[0, 0]))[0]
    sc = 1.0 + float(np.abs(Qb).max()) + float(np.linalg.norm(pb))
    tol = 1e-9 * sc
    glob = ell >= -tol and chi >= -tol
    if ell > tol:
        local, strict, rule = True, True, "ell*>0"
    elif ell < -tol:
        local, strict, rule = False, False, "ell*<0"
    else:
        pt = ev.U.T @ pb[1:]
        ms = []
        for t in np.geomspace(1e-9, 1e-4, 12):
            ms.append(trs_diag(t * h * ev.delta, sh * pt + 2 * t * sh * ev.w,
                               float(pb[0] + t * Qb[0, 0]))[0])
        ms = np.array(ms)
        local = bool(np.all(ms >= -1e-12 * sc))
        strict = bool(np.all(ms > 1e-12 * sc))
        rule = "ell*=0: m_ap scan"
    return dict(ell=ell, chi=chi, global_min=glob, local_min=local, strict_local=strict, rule=rule)


# ============================================================ simple branches
def solve_scalar(Q, q, b, c, a):
    Q, q, b, c = float(Q[0, 0]), float(q[0]), float(b[0]), float(c[0])
    ivs = []
    # x >= c and (1-b) x <= c - a
    lo, hi = c, np.inf
    if abs(1 - b) < 1e-14:
        if 0 <= c - a:
            pass
        else:
            lo, hi = 1, 0
    elif 1 - b > 0:
        hi = (c - a) / (1 - b)
    else:
        lo = max(lo, (c - a) / (1 - b))
    if lo <= hi:
        ivs.append((lo, hi))
    lo, hi = -np.inf, c
    if abs(1 + b) < 1e-14:
        if 0 >= c + a:
            lo, hi = 1, 0
    elif 1 + b > 0:
        lo = (c + a) / (1 + b)
    else:
        hi = min(hi, (c + a) / (1 + b))
    if lo <= hi:
        ivs.append((lo, hi))
    if not ivs:
        return dict(status="infeasible", objective=np.nan, bounded="n/a", candidates=[])
    f = lambda x: Q * x * x + q * x
    best, cands, unb = np.inf, [], False
    for lo, hi in ivs:
        pts = [p for p in (lo, hi) if np.isfinite(p)]
        if abs(Q) > 1e-14:
            xs = -q / (2 * Q)
            if lo <= xs <= hi:
                pts.append(xs)
        for p in pts:
            if f(p) < best:
                best = f(p)
        if not np.isfinite(hi):
            if Q < -1e-14 or (abs(Q) <= 1e-14 and q < -1e-14):
                unb = True
        if not np.isfinite(lo):
            if Q < -1e-14 or (abs(Q) <= 1e-14 and q > 1e-14):
                unb = True
        # relative local minimizers
        fp = lambda x: 2 * Q * x + q
        if np.isfinite(lo) and (fp(lo) > 1e-14 or (abs(fp(lo)) <= 1e-14 and Q >= 0)):
            cands.append(lo)
        if np.isfinite(hi) and (fp(hi) < -1e-14 or (abs(fp(hi)) <= 1e-14 and Q >= 0)):
            cands.append(hi)
        if abs(Q) > 1e-14 and Q > 0 and lo < -q / (2 * Q) < hi:
            cands.append(-q / (2 * Q))
    return dict(status="unbounded" if unb else "optimal", objective=-np.inf if unb else best,
                bounded="unbounded" if unb else "bounded", candidates=sorted(set(cands)))


def solve_ball(inst):
    Q, q, c, a = inst["Q"], inst["q"], inst["c"], inst["a"]
    if a > 0:
        return dict(status="infeasible", objective=np.nan)
    if a == 0:
        return dict(status="optimal", objective=f_obj(c, Q, q), x=c.copy(), branch="b=0,a=0 singleton",
                    global_certificate=True)
    r = -a
    S = trs(r * r * Q, r * (2 * Q @ c + q), f_obj(c, Q, q))
    x = c + r * S["u"]
    return dict(status="optimal", objective=S["value"], x=x, branch="b=0 TRS", global_certificate=True)


def solve_ray(inst):
    Q, q, b, c = inst["Q"], inst["q"], inst["b"], inst["c"]
    Ab = float(b @ Q @ b)
    Bb = float(2 * b @ Q @ c + q @ b)
    Cb = float(c @ Q @ c + q @ c)
    tol = 1e-12 * (1 + abs(Ab) + abs(Bb))
    if Ab < -tol or (abs(Ab) <= tol and Bb < -tol):
        stat, obj, t = "unbounded", -np.inf, None
        bounded = "unbounded"
    else:
        bounded = "bounded"
        if Ab > tol:
            t = max(0.0, -Bb / (2 * Ab))
        else:
            t = 0.0
        stat, obj = "optimal", Ab * t * t + Bb * t + Cb
    loc = []
    if Ab > tol and Bb < -tol:
        loc.append(-Bb / (2 * Ab))
    elif (Ab > tol and Bb >= -tol) or (abs(Ab) <= tol and Bb > tol) or (Ab < -tol and Bb > tol):
        loc.append(0.0)
    return dict(status=stat, objective=obj, x=None if t is None else c + t * b, bounded=bounded,
                branch="parabolic ray", local_t=loc, global_certificate=(stat == "optimal"))


# =========================================================== general solver
def solve(inst, want_all_local=True):
    """Full procedure.  inst has keys Q,q,b,c,a."""
    t0 = time.perf_counter()
    Q, q, b, c, a = (inst[k] for k in ("Q", "q", "b", "c", "a"))
    n = len(q)
    nb = float(np.linalg.norm(b))
    res = dict(branch="", status="", bounded="", objective=np.nan, global_certificate=False,
               n_kkt=0, n_local=0, n_strict=0, n_degenerate=0, n_regular_roots=0,
               n_poles=0, n_singular_flags=0, apex=None, candidates=[], x=None,
               unresolved=False, timing={})
    if n == 1:
        r = solve_scalar(Q, q, b, c, a)
        res.update(branch="n=1", status=r["status"], objective=r["objective"], bounded=r["bounded"],
                   global_certificate=(r["status"] == "optimal"), n_local=len(r["candidates"]))
        res["runtime"] = time.perf_counter() - t0
        return res
    if nb <= 1e-14:
        r = solve_ball(inst)
        res.update(r)
        res["bounded"] = "bounded" if r["status"] == "optimal" else "n/a"
        res["runtime"] = time.perf_counter() - t0
        return res
    gap = float(b @ c - a)
    eqtol = 1e-12 * (1 + abs(a) + abs(b @ c))
    if nb <= 1 + 1e-12 and gap < -eqtol:
        res.update(branch="infeasible", status="infeasible", bounded="n/a")
        res["runtime"] = time.perf_counter() - t0
        return res
    if nb < 1 - 1e-12 and abs(gap) <= eqtol:
        res.update(branch="singleton", status="optimal", bounded="bounded",
                   objective=f_obj(c, Q, q), x=c.copy(), global_certificate=True)
        res["runtime"] = time.perf_counter() - t0
        return res
    if abs(nb - 1) <= 1e-12 and abs(gap) <= eqtol:
        r = solve_ray(inst)
        res.update(r)
        res["runtime"] = time.perf_counter() - t0
        return res

    # ------------------------------------------------------------ general
    t1 = time.perf_counter()
    R = reduce_instance(Q, q, b, c, a)
    W = R["W"]
    res["timing"]["reduction"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    ev = Secular(R)                                   # one eigendecomposition of Qb[1:,1:]
    res["timing"]["eigh"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    bd = boundedness(R, eig=(ev.delta, ev.U))
    res["bounded"] = bd["status"]
    res["bound_rule"] = bd.get("rule", "")
    res["bound_detail"] = {k: v for k, v in bd.items() if k not in ("status", "rule")}
    res["timing"]["boundedness"] = time.perf_counter() - t1

    cands = []
    t1 = time.perf_counter()
    lminQ, lmaxQ = extreme_eigs(R["Qb"])
    scQ = 1.0 + max(abs(lminQ), abs(lmaxQ))
    if lminQ >= -OPT["SECOND_ORDER_TOL"] * scQ:
        yint, *_ = np.linalg.lstsq(R["Qb"], -0.5 * R["qb"], rcond=None)
        if np.linalg.norm(2 * R["Qb"] @ yint + R["qb"]) <= 1e-8 * (1 + np.linalg.norm(R["qb"])):
            g = gval(yint, R)
            if g < -1e-9 and R["beta"] * yint[0] - a > 1e-9:
                rec = kkt_record(yint, 0.0, R, "interior_stationary",
                                 dict(family=bool(lminQ <= 1e-9 * scQ)))
                if rec:
                    cands.append(rec)

    # multiplier candidates (poles without QZ)
    tq = time.perf_counter()
    special, simple, ident_sing, dense_req = poles_fast(ev)
    res["timing"]["poles"] = time.perf_counter() - tq
    poles = sorted(set(special) | set(simple))
    sing_status = []
    if ident_sing:
        c1 = R["ct"][0]
        poles = []
        if abs(c1) > 1e-12:
            lam = -R["qb"][0] / c1
            if lam >= -1e-10:            # lam = 0 may come out as -1e-17
                poles = [max(lam, 0.0)]
        special, simple = list(poles), []
    res["n_poles"] = len(poles)
    if not ident_sing:
        tq = time.perf_counter()
        roots = regular_roots(ev, poles)
        res["timing"]["root_search"] = time.perf_counter() - tq
        res["n_regular_roots"] = len(roots)
        res["evaluator_calls"] = ev.calls
        tq = time.perf_counter()
        for lam in roots:
            y = ev.y_full(lam) if n > OPT["DENSE_EIG_MAX"] else None
            if y is None:
                y = dense_y(lam, R)
            if y is None:
                continue
            rec = kkt_record(y, lam, R, "regular_boundary")
            if rec is not None and not any(np.linalg.norm(rec["y"] - o["y"]) <= OPT["DUP_TOL"] * (1 + np.linalg.norm(y)) for o in cands):
                cands.append(rec)
        res["timing"]["kkt_regular"] = time.perf_counter() - tq
    tq = time.perf_counter()
    simple_set = set(simple)
    special_set = set(special)
    for lam in poles:
        if (not ident_sing) and n > 120 and lam not in dense_req:
            if lam in simple_set and not simple_pole_consistent(ev, lam):
                sing_status.append((lam, "screened_out", 1))
                continue
            if lam in special_set and not special_pole_consistent(ev, lam):
                sing_status.append((lam, "screened_out", 1))
                continue
        pts, status, k = singular_family(lam, R)
        sing_status.append((lam, status, k))
        if status.startswith("continuous") or status.startswith("family"):
            res["n_singular_flags"] += 1
        for y in pts:
            rec = kkt_record(y, lam, R, "singular_boundary", dict(nullity=k, status=status))
            if rec is not None and not any(np.linalg.norm(rec["y"] - o["y"]) <= OPT["DUP_TOL"] * (1 + np.linalg.norm(y)) for o in cands):
                cands.append(rec)
    res["singular_status"] = sing_status
    res["timing"]["singular"] = time.perf_counter() - tq
    res["timing"]["candidates"] = time.perf_counter() - t1

    # apex (beta > 1)
    apex = None
    if nb > 1 + 1e-12 and abs(gap) <= eqtol:
        tq = time.perf_counter()
        apex = apex_tests_reduced(R, ev, c)
        res["timing"]["apex"] = time.perf_counter() - tq
        res["apex"] = apex
        if apex["local_min"]:
            y = W.T @ c
            cands.append(dict(y=y, lam=np.nan, obj=float(y @ R["Qb"] @ y + R["qb"] @ y),
                              type="apex", second_order_ok=True, strict_local=apex["strict_local"],
                              degenerate_psd=not apex["strict_local"], min_tangent_eig=np.nan,
                              quad_slack=0.0, lin_slack=0.0, stat_res=0.0,
                              global_apex=apex["global_min"]))

    res["n_kkt"] = len(cands)
    loc = [r_ for r_ in cands if r_["second_order_ok"]]
    res["n_local"] = len(loc)
    res["n_strict"] = sum(1 for r_ in loc if r_["strict_local"])
    res["n_degenerate"] = sum(1 for r_ in loc if r_["degenerate_psd"])
    res["unresolved"] = res["n_singular_flags"] > 0 or res["n_degenerate"] > 0 or bd["status"] == "critical"
    loc.sort(key=lambda r_: r_["obj"])
    res["all_kkt"] = cands
    res["candidates"] = loc
    res["branch"] = {True: "beta<1 compact", False: ""}[R["beta"] < 1 - 1e-12] or \
        ("beta=1 parabolic" if abs(R["beta"] - 1) <= 1e-12 else "beta>1 nonconvex")
    if not loc:
        res["status"] = "unbounded" if bd["status"] == "unbounded" else "no_candidate"
        res["objective"] = -np.inf if bd["status"] == "unbounded" else np.nan
        res["runtime"] = time.perf_counter() - t0
        return res
    best = loc[0]
    xb = W @ best["y"]
    res["x"] = xb
    res["objective"] = f_obj(xb, Q, q)
    res["original_feasible"] = orig_feasible(xb, b, c, a)
    cert_type = ""
    tq = time.perf_counter()
    if best["type"] == "apex":
        cert = bool(best.get("global_apex", False))
        cert_type = "apex_exact_test" if cert else ""
        res["min_eig_M"] = np.nan
    else:
        M = R["Qb"] + best["lam"] * R["H"]
        M = 0.5 * (M + M.T)
        me, _ = extreme_eigs(M)
        res["min_eig_M"] = me
        cert = (me >= -1e-7 * (1 + np.abs(M).max())) and best["lam"] >= -1e-8 \
            and abs(best["lam"] * best["quad_slack"]) <= 1e-6 * (1 + abs(best["lam"]))
        if cert:
            cert_type = "lagrangian_psd"
    res["timing"]["certificate"] = time.perf_counter() - tq
    if not cert and lminQ >= -1e-9 * scQ:
        cert, cert_type = True, "convex_objective"        # KKT point of a convex problem
    if cert and bd["status"] in ("critical", "unbounded"):
        res["bounded"] = "bounded"          # a certified point implies boundedness
        res["bound_rule"] += " (overridden by certificate)"
        bd["status"] = "bounded"
    coercive = bd.get("rule", "") in ("compact_ellipsoid", "q11+phi*>0", "c1<0,q11>0")
    res["coercive"] = bool(coercive)
    res["cert_type"] = cert_type
    res["global_certificate"] = bool(cert) and bd["status"] != "unbounded"
    if bd["status"] == "unbounded":
        res["status"] = "unbounded"          # local candidates only
    elif cert:
        res["status"] = "optimal_certified"
    elif coercive:
        res["status"] = "optimal_by_enumeration"   # attained (coercive); best candidate of a complete list
        res["cert_type"] = "coercive_enumeration"
    else:
        res["status"] = "candidate_uncertified"
    res["runtime"] = time.perf_counter() - t0
    return res


# ====================================================== independent reference
def slice_reference(inst, tmax_factor=1e4, ngrid=4000, refine=True):
    """Independent exact reference: for every t = y1 the feasible slice is a
    ball and the objective is quadratic on it => exact TRS.  Then 1-D scan in t.
    Returns dict(value, t, unbounded_flag)."""
    R = reduce_instance(inst["Q"], inst["q"], inst["b"], inst["c"], inst["a"])
    Qb, qb, ct, d, beta, a = R["Qb"], R["qb"], R["ct"], R["d"], R["beta"], R["a"]
    n = len(qb)
    h0 = 0.0 if abs(beta - 1) <= 1e-12 else 1 - beta ** 2
    if abs(beta - 1) <= 1e-12:
        beta = 1.0
    q11, q12, Q22, q1, q2 = Qb[0, 0], Qb[1:, 0], Qb[1:, 1:], qb[0], qb[1:]
    c1, c2 = ct[0], ct[1:]
    Rr = d + 0.25 * c2 @ c2
    u0 = -0.5 * c2
    delta, U = np.linalg.eigh(0.5 * (Q22 + Q22.T))
    p1 = U.T @ q12
    p2 = 2 * delta * (U.T @ u0) + U.T @ q2
    f00 = q1 * 0 + float(u0 @ Q22 @ u0 + q2 @ u0)
    tlo = a / beta

    def rho(t):
        return Rr - h0 * t * t - c1 * t

    def V(t):
        r = rho(t)
        if r < 0:
            if r > -1e-11 * (1 + abs(Rr) + t * t):
                r = 0.0
            else:
                return np.inf
        s = np.sqrt(r)
        f0 = q11 * t * t + q1 * t + 2 * t * (q12 @ u0) + f00
        val, *_ = trs_diag(s * s * delta, s * (2 * t * p1 + p2), f0)
        return val

    scale = 1.0 + abs(tlo) + np.sqrt(abs(Rr)) + np.linalg.norm(c2)
    if beta >= 1:
        # feasible t-range may start far from tlo: include the roots of rho
        if abs(h0) <= 1e-14:
            if c1 < 0:
                scale += abs(Rr / c1)
        else:
            A2, B2 = -h0, -c1
            disc = B2 * B2 - 4 * A2 * Rr
            if disc >= 0:
                scale += max(abs((-B2 - np.sqrt(disc)) / (2 * A2)), abs((-B2 + np.sqrt(disc)) / (2 * A2)))
    if beta < 1:
        disc = c1 * c1 + 4 * h0 * Rr
        if disc < 0:
            return dict(value=np.nan, t=np.nan, unbounded=False)
        tm = (-c1 - np.sqrt(disc)) / (2 * h0)
        tp = (-c1 + np.sqrt(disc)) / (2 * h0)
        tgrid = np.linspace(max(tlo, tm), tp, ngrid)
        tail = None
    else:
        L1 = 60 * scale
        tgrid = np.concatenate([np.linspace(tlo, tlo + L1, ngrid),
                                tlo + L1 + np.geomspace(scale, tmax_factor * scale, 400)])
    vals = np.array([V(t) for t in tgrid])
    fin = np.isfinite(vals)
    if not fin.any():
        return dict(value=np.nan, t=np.nan, unbounded=False)
    i = int(np.argmin(np.where(fin, vals, np.inf)))
    bestv, bestt = vals[i], tgrid[i]
    if refine:
        idx = np.argsort(np.where(fin, vals, np.inf))[:6]
        for j in idx:
            lo = tgrid[max(j - 1, 0)]
            hi = tgrid[min(j + 1, len(tgrid) - 1)]
            try:
                o = minimize_scalar(V, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
                if o.fun < bestv:
                    bestv, bestt = o.fun, o.x
            except Exception:
                pass
    unb = False
    if beta >= 1:
        t3 = tlo + 60 * scale + 1e2 * scale
        t6 = tlo + 60 * scale + tmax_factor * scale
        v3, v6 = V(t3), V(t6)
        marg = max(1e-3 * (1 + abs(v3)), 1e-9 * (t6 * t6))
        unb = bool(np.isfinite(v6) and np.isfinite(v3) and v6 < v3 - marg)
    return dict(value=float(bestv), t=float(bestt), unbounded=unb)


# ============================================================ NLP baselines
def nlp_funcs(inst):
    b, c, a = inst["b"], inst["c"], inst["a"]

    def cons(x):
        s = float(b @ x - a)
        return np.array([s, s * s - float((x - c) @ (x - c))])

    def jac(x):
        s = float(b @ x - a)
        return np.vstack((b, 2.0 * s * b - 2.0 * (x - c)))
    return cons, jac


def feasible_starts(inst, count, seed):
    rng = np.random.default_rng(seed)
    b, c, a = inst["b"], inst["c"], inst["a"]
    starts = []
    if b @ c - a > 1e-9:
        starts.append(c.copy())
        gap = b @ c - a
        tries = 0
        while len(starts) < count and tries < 500:
            tries += 1
            dvec = rng.normal(size=len(c))
            dvec /= np.linalg.norm(dvec)
            r = rng.uniform(0.1, 0.9) * gap / (1 + np.linalg.norm(b))
            trial = c + r * dvec
            if orig_feasible(trial, b, c, a, 1e-9):
                starts.append(trial)
    nb = np.linalg.norm(b)
    if not starts:
        starts.append(c.copy())            # apex / ray: c itself is feasible
    tries = 0
    while len(starts) < count and nb > 1 and tries < 2000:
        tries += 1
        dvec = rng.normal(size=len(c))
        dvec /= np.linalg.norm(dvec)
        for r in (1.0, 3.0, 10.0, 30.0):
            trial = c + r * (b / nb + 0.3 * dvec)
            if orig_feasible(trial, b, c, a, 1e-9):
                starts.append(trial)
                break
    return starts


def run_slsqp(inst, starts=3, maxiter=500, seed=0, time_limit=None):
    Q, q = inst["Q"], inst["q"]
    cons, jac = nlp_funcs(inst)
    out = []
    t0 = time.perf_counter()
    for x0 in feasible_starts(inst, starts, seed):
        if time_limit and time.perf_counter() - t0 > time_limit:
            break
        t1 = time.perf_counter()
        try:
            r = minimize(lambda x: f_obj(x, Q, q), x0, jac=lambda x: 2 * Q @ x + q, method="SLSQP",
                         constraints=[dict(type="ineq", fun=cons, jac=jac)],
                         options=dict(maxiter=maxiter, ftol=1e-12))
            s = cons(r.x)
            viol = float(np.linalg.norm(r.x - inst["c"]) - (inst["b"] @ r.x - inst["a"]))   # unsquared SOC violation
            feas = bool(viol <= 1e-7 * (1 + np.linalg.norm(r.x - inst["c"])))
            out.append(dict(x=r.x, obj=f_obj(r.x, Q, q) if feas else np.nan, success=bool(r.success),
                            feasible=feas, time=time.perf_counter() - t1, nit=int(r.nit)))
        except Exception:
            out.append(dict(x=x0, obj=np.nan, success=False, feasible=False, time=time.perf_counter() - t1, nit=-1))
    vals = [o["obj"] for o in out if o["feasible"] and np.isfinite(o["obj"])]
    return dict(runs=out, best=min(vals) if vals else np.nan, total_time=time.perf_counter() - t0)
