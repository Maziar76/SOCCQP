"""Algorithm 1 (GenerateSOCCQPCandidates) and Algorithm 2 (ClassifySOCCQPCandidates),
step by step, in floating point.  No grid root search and no fitted exponent.
Where the paper asks for real quantifier elimination (or the Puiseux order), the
item is returned as UNRESOLVED instead of being replaced by a sampled test.

    from soccqp_paper import solve;  solve(Q, q, b, c, a)
"""
import numpy as np
import scipy.linalg as sl
import soccqp as S

TOL = 1e-8


def psd_info(A):
    """(has negative eigenvalue, is positive definite)"""
    if A.shape[0] == 0:
        return False, True
    w = np.linalg.eigvalsh(0.5 * (A + A.T))
    t = TOL * (1 + np.abs(w).max())
    return bool(w[0] < -t), bool(w[0] > t)


def null_of(A):
    U, s, Vt = np.linalg.svd(np.atleast_2d(A))
    r = int((s > TOL * (1 + (s[0] if s.size else 0))).sum())
    return Vt[r:].T


def real_nonneg(vals):
    out = []
    for z in vals:
        if np.isfinite(z) and abs(z.imag) <= 1e-6 * (1 + abs(z)) and z.real >= -TOL:
            x = max(float(z.real), 0.0)
            if not any(abs(x - y) <= 1e-7 * (1 + x) for y in out):
                out.append(x)
    return sorted(out)


class Data:
    def __init__(self, R):
        self.__dict__.update(R)
        self.n = len(self.qb)

    def M(self, lam):
        return self.Qb + lam * self.H

    def r(self, lam):
        return -self.qb - lam * self.ct

    def f(self, y):
        return float(y @ self.Qb @ y + self.qb @ y)

    def g(self, y):
        return float(y @ self.H @ y + self.ct @ y - self.d)

    def branch(self, y):
        return self.beta * y[0] - self.a

    def gsc(self, y):
        return 1 + abs(self.d) + np.abs(self.H).max() * (y @ y) + abs(self.ct @ y)


# ================================================================= Algorithm 1
def family(D, lam):
    """Full affine stationary set at lam (None if the range test fails)."""
    M, rhs = D.M(lam), D.r(lam) / 2
    N = null_of(M)
    y0 = np.linalg.lstsq(M, rhs, rcond=TOL)[0]
    if np.linalg.norm(M @ y0 - rhs) > 1e-6 * (1 + np.linalg.norm(rhs)):
        return None
    return y0, N


def keep_stationary_set(D, lam, y0, N, points, families, unresolved):
    """Intersect y0 + N w with the active boundary and the branch inequality."""
    k = N.shape[1]
    if k == 0:
        cand = [y0]
    elif k == 1:
        v = N[:, 0]
        coef = np.array([v @ D.H @ v, v @ (2 * D.H @ y0 + D.ct), D.g(y0)])
        if np.all(np.abs(coef) <= TOL * D.gsc(y0)):
            families.append(dict(lam=lam, y0=y0, N=N, note="whole line on the boundary"))
            return
        cand = [y0 + z.real * v for z in np.roots(coef) if abs(z.imag) <= 1e-7 * (1 + abs(z))]
    else:
        families.append(dict(lam=lam, y0=y0, N=N, note="quadric g(y0+Nw)=0 with branch inequality"))
        return
    for y in cand:
        if abs(D.g(y)) <= 1e-6 * D.gsc(y) and D.branch(y) >= -TOL * (1 + abs(D.a)):
            if not any(np.linalg.norm(y - p["y"]) <= 1e-6 * (1 + np.linalg.norm(y)) for p in points):
                points.append(dict(y=y, lam=lam))


def pencil(D):
    n = D.n
    N = 2 * n + 1
    K0, K1 = np.zeros((N, N)), np.zeros((N, N))
    K0[:n, :n] = D.Qb
    K1[:n, :n] = D.H
    K0[:n, n:2 * n] = -D.H
    K0[n:2 * n, n:2 * n] = D.Qb
    K1[n:2 * n, n:2 * n] = D.H
    K0[n:2 * n, -1] = -D.qb
    K1[n:2 * n, -1] = -D.ct
    K0[-1, :n] = -0.25 * D.qb
    K1[-1, :n] = -0.25 * D.ct
    K0[-1, n:2 * n] = 0.5 * D.ct
    K0[-1, -1] = D.d
    return K0, K1


def identically_singular(K0, K1):
    rng = np.random.default_rng(0)
    for lam in rng.uniform(0.1, 5.0, 3):
        s = np.linalg.svd(K0 + lam * K1, compute_uv=False)
        if s[-1] > 1e-11 * s[0]:
            return False
    return True


def generate(D, points, families, unresolved):
    n = D.n
    detM_zero = (abs(D.beta - 1) <= 1e-12 and np.abs(D.Qb[:, 0]).max() <= TOL * (1 + np.abs(D.Qb).max()))
    if detM_zero:                                           # identically singular pencil theorem
        if abs(D.ct[0]) > TOL:
            lam = -D.qb[0] / D.ct[0]
            if lam >= -TOL:
                fam = family(D, max(lam, 0.0))
                if fam:
                    keep_stationary_set(D, max(lam, 0.0), *fam, points, families, unresolved)
        return
    for lam in real_nonneg(sl.eigvals(D.Qb, -D.H)):         # det M(lam) = 0
        fam = family(D, lam)
        if fam:
            keep_stationary_set(D, lam, *fam, points, families, unresolved)
    K0, K1 = pencil(D)
    if identically_singular(K0, K1):
        families.append(dict(lam=None, note="rational branch y(lam)=M(lam)^-1 r(lam)/2, lam>=0, "
                                            "beta*y1(lam)>=a"))
        unresolved.append("det K == 0: the rational branch is returned in parametric form")
        return
    for lam in real_nonneg(sl.eigvals(K0, -K1)):            # det K(lam) = 0
        M = D.M(lam)
        s = np.linalg.svd(M, compute_uv=False)
        if s[-1] <= 1e-9 * (1 + s[0]):
            continue                                        # det M = 0 : handled above
        y = 0.5 * np.linalg.solve(M, D.r(lam))
        for _ in range(2):                                  # Newton refinement of the QZ root
            a = 2 * D.H @ y + D.ct
            slope = -0.5 * a @ np.linalg.solve(M, a)
            if abs(slope) < 1e-12 or abs(D.g(y)) <= 1e-12 * D.gsc(y):
                break
            new = lam - D.g(y) / slope
            if new < 0 or abs(new - lam) > 1e-3 * (1 + lam):
                break
            lam, M = new, D.M(new)
            y = 0.5 * np.linalg.solve(M, D.r(lam))
        keep_stationary_set(D, lam, y, np.zeros((n, 0)), points, families, unresolved)


# ================================================================= Algorithm 2
def singular_tangent(Qo, qo, bo, co, gap, x):
    """Theorem singular-tangent-exact (b'c-a != 0).  Returns (local, strict)."""
    f = lambda z: z @ Qo @ z + qo @ z
    s = (x - co) / np.linalg.norm(x - co)
    k, Qc = f(co) - f(x), Qo @ co
    A = (k * np.outer(bo, bo) - gap * (np.outer(bo, Qc) + np.outer(Qc, bo)) + gap ** 2 * Qo
         - gap / 2 * (np.outer(bo, qo) + np.outer(qo, bo)))
    d = -k * bo + gap * Qc + gap / 2 * qo
    B = A - (s @ (A @ s + d)) * np.eye(len(s))
    V = null_of(s.reshape(1, -1))
    C, cT, b0 = V.T @ B @ V, V.T @ B @ s, s @ B @ s
    w, E = np.linalg.eigh(C)
    t = 1e-7 * (1 + np.abs(B).max())
    null, rng_ = E[:, np.abs(w) <= t], E[:, w > t]
    if null.shape[1] and np.linalg.norm(null.T @ cT) > t:
        return False, False
    kappa = b0 - ((rng_.T @ cT) ** 2 / w[w > t]).sum()
    return bool(kappa >= -t), bool(kappa > t)


def classify(D, inst, y, lam, bounded):
    M = D.M(lam)
    a = 2 * D.H @ y + D.ct
    if np.linalg.norm(a) <= 1e-7 * (1 + np.linalg.norm(y)):
        return None                                         # apex / ray: routed to those tests
    neg, pd = psd_info(M)
    glob = bounded is True and not neg
    if lam <= TOL:
        if neg:
            return dict(glob=False, local=False, strict=False)
        N = null_of(M)
        strict = N.shape[1] == 0 or (np.linalg.norm(N.T @ a) <= 1e-7 * np.linalg.norm(a)
                                     and psd_info(N.T @ D.H @ N)[1])
        return dict(glob=glob or (bounded is True and strict), local=True, strict=bool(strict))
    V = null_of(a.reshape(1, -1))
    tneg, tpd = psd_info(V.T @ M @ V)
    if tpd:
        return dict(glob=glob, local=True, strict=True)
    if tneg:
        return dict(glob=glob, local=False, strict=False)
    gap = float(inst["b"] @ inst["c"] - inst["a"])
    if abs(gap) > TOL * (1 + abs(inst["a"])):
        loc, st = singular_tangent(inst["Q"], inst["q"], inst["b"], inst["c"], gap, D.W @ y)
        return dict(glob=glob, local=loc, strict=st)
    return dict(glob=glob, local=True if glob else None, strict=None,
                note="cone-coordinate polynomial test: needs real quantifier elimination")


# ================================================================= apex tests
def apex(D, inst):
    """Theorems apex-global / apex-local.  For ell* = 0 the sign of m_ap(t) as t->0+
    follows from the unique minimiser of the linear part."""
    Q, q, b, c = inst["Q"], inst["q"], inst["b"], inst["c"]
    ap = S.apex_tests(inst)
    nb = np.linalg.norm(b)
    e, sh = b / nb, np.sqrt(nb ** 2 - 1)
    U = null_of(e.reshape(1, -1))
    pc = 2 * Q @ c + q
    g = U.T @ pc
    ell = float(e @ pc - sh * np.linalg.norm(g))
    t = 1e-9 * (1 + np.linalg.norm(pc))
    chi_neg = ap["chi"] < -1e-9 * (1 + np.abs(Q).max())
    glob = ell >= -t and not chi_neg
    if ell > t:
        local = strict = True
    elif ell < -t:
        local = strict = False
    elif np.linalg.norm(g) <= t:                            # p_c = 0
        local = not chi_neg
        strict = ap["chi"] > 1e-9 * (1 + np.abs(Q).max())
    else:                                                   # unique u*
        u = -g / np.linalg.norm(g)
        d = e + sh * U @ u
        H = d @ Q @ d
        tq = 1e-9 * (1 + np.abs(Q).max())
        if abs(H) > tq:
            local = strict = bool(H > 0)
        else:
            grad = sh * U.T @ (Q @ d)
            tang = grad - (grad @ u) * u
            local, strict = bool(np.linalg.norm(tang) <= tq), False
    return dict(glob=bool(glob), local=bool(local), strict=bool(strict))


# ================================================================= driver
def solve(Q, q, b, c, a):
    Q, q, b, c = (np.asarray(v, float) for v in (Q, q, b, c))
    a = float(a)
    inst = dict(Q=Q, q=q, b=b, c=c, a=a)
    n, nb, gap = len(q), float(np.linalg.norm(b)), float(b @ c - a)
    eq = 1e-12 * (1 + abs(a) + abs(b @ c))
    res = dict(status="", bounded=None, value=None, points=[], families=[], interior=None,
               apex=None, unresolved=[])
    single = lambda: dict(res, status="optimal", bounded=True, value=float(c @ Q @ c + q @ c),
                          points=[dict(x=c, glob=True, local=True, strict=True)])
    if n == 1:
        r = S.solve_scalar(Q, q, b, c, a)
        return dict(res, status=r["status"], bounded=r["bounded"], value=r["objective"], points=r["candidates"])
    if nb <= 1e-14:
        if a > 0:
            return dict(res, status="infeasible")
        if a == 0:
            return single()
        r = S.solve_ball(inst)
        return dict(res, status=r["status"], bounded=True, value=r["objective"])
    if nb <= 1 + 1e-12 and gap < -eq:
        return dict(res, status="infeasible")
    if nb < 1 - 1e-12 and abs(gap) <= eq:
        return single()
    if abs(nb - 1) <= 1e-12 and abs(gap) <= eq:             # parabolic ray
        r = S.solve_ray(inst)
        glob = r["bounded"] == "bounded"
        pts = []
        for t in r["local_t"]:
            x = c + t * b
            val = float(x @ Q @ x + q @ x)
            pts.append(dict(x=x, value=val, local=True, glob=bool(glob and abs(val - r["objective"]) <= TOL * (1 + abs(val)))))
        return dict(res, status=r["status"], bounded=glob, points=pts,
                    value=r["objective"] if glob else None)
    R = S.reduce_instance(Q, q, b, c, a)
    D = Data(R)
    if nb > 1 + 1e-12 and abs(gap) <= eq:
        res["apex"] = apex(D, inst)
    if nb < 1 - 1e-12:                                      # compact: eTRS, global only
        r = S.solve(inst)
        return dict(res, status="optimal", bounded=True, value=r["objective"],
                    points=[dict(x=r.get("x"), glob=True)])
    bd = S.boundedness(R)
    bounded = {"bounded": True, "unbounded": False}.get(bd["status"])
    if bounded is None:
        res["unresolved"].append("boundedness: eta* = 0, needs the Puiseux order test")
    res["bounded"] = bounded
    # interior stationary set
    y0 = np.linalg.lstsq(2 * D.Qb, -D.qb, rcond=TOL)[0]
    if np.linalg.norm(2 * D.Qb @ y0 + D.qb) <= 1e-7 * (1 + np.linalg.norm(D.qb)):
        neg, pd = psd_info(D.Qb)
        N = null_of(D.Qb)
        inside = D.g(y0) < -TOL * D.gsc(y0) and D.branch(y0) > TOL
        if not neg and (inside or N.shape[1]):
            res["interior"] = dict(x0=D.W @ y0, directions=D.W @ N, strict=bool(pd),
                                   x0_strictly_feasible=bool(inside))
            if inside:
                res["points"].append(dict(x=D.W @ y0, lam=0.0, glob=True, local=True, strict=bool(pd)))
            else:
                res["unresolved"].append("interior affine set: its strictly feasible part is parametric")
    points, families = [], []
    generate(D, points, families, res["unresolved"])
    for p in points:
        k = classify(D, inst, p["y"], p["lam"], bounded)
        if k is None:
            continue
        if "note" in k:
            res["unresolved"].append(k["note"])
        res["points"].append(dict(x=D.W @ p["y"], lam=p["lam"], value=D.f(p["y"]), **k))
    family_values = []
    for fm in families:
        if fm["lam"] is not None:
            # nonemptiness: Theorems reduced-feasibility / max-solvability
            if fm["N"].shape[1] >= 2 and not S.singular_family(fm["lam"], R)[0]:
                continue
            neg = psd_info(D.M(fm["lam"]))[0]
            if neg or bounded is not True:
                res["unresolved"].append("a continuous family needs real quantifier elimination")
            else:
                fm["all_global"] = True
                # f is constant on the family: f = L(y0, lam) on the boundary
                fm["value"] = D.f(fm["y0"]) + fm["lam"] * D.g(fm["y0"])
                family_values.append(fm["value"])
            fm["x0"], fm["directions"] = D.W @ fm.pop("y0"), D.W @ fm.pop("N")
        res["families"].append(fm)
    if res["apex"]:
        res["points"].append(dict(x=c, **res["apex"], value=float(c @ Q @ c + q @ c)))
    for p in res["points"]:
        p["glob"] = bool(p["glob"] and bounded is True)
        p.setdefault("value", float(p["x"] @ Q @ p["x"] + q @ p["x"]))
    g = [p["value"] for p in res["points"] if p["glob"]]
    if bounded is False:
        res["status"] = "unbounded below"
    elif g or (bounded and family_values):
        res["status"], res["value"] = "optimal", min(g + family_values)
    elif bounded:
        res["status"] = "bounded below; no attained global minimizer certified"
    else:
        res["status"] = "unresolved"
    return res
