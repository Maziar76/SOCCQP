"""Exact (tolerance-free) SOCCQP procedure for rational data and small n.

    min x'Qx + q'x   s.t.  ||x - c|| <= b'x - a

Polynomials and root isolation: SymPy (exact).  Sign, feasibility and
"for all small eps" questions: Z3 nonlinear real arithmetic (exact).
No tolerance, grid or fit is used.  If Z3 cannot decide, the answer is
UNDECIDED; it is never guessed.  Work is in the original coordinates:
M(lam) = Q + lam (I - bb') is orthogonally similar to the paper's M(lam).
"""
from fractions import Fraction as F
import sympy as sp
import z3

TIMEOUT_MS = 10000


class Undecided(Exception):
    pass


def R(v):
    v = F(str(v))
    return z3.Q(v.numerator, v.denominator)


def solve_z3(*cons):
    """model if satisfiable, None if unsatisfiable; raises Undecided."""
    s = z3.Solver()
    s.set("timeout", TIMEOUT_MS)
    s.add(*cons)
    r = s.check()
    if r == z3.unknown:
        raise Undecided(s.reason_unknown())
    return s.model() if r == z3.sat else None


def exists(*cons):
    return solve_z3(*cons) is not None


def dot(u, v):
    return z3.Sum([a * b for a, b in zip(u, v)]) if len(u) else z3.RealVal(0)


def mv(A, v):
    return [dot(row, v) for row in A]


def reals(name, n):
    return [z3.Real(f"{name}{i}") for i in range(n)]


class Problem:
    def __init__(self, Q, q, b, c, a):
        rat = lambda v: sp.Rational(str(v))
        self.n = n = len(q)
        self.Q = sp.Matrix([[rat(v) for v in row] for row in Q])
        if self.Q != self.Q.T:
            raise ValueError("Q must be symmetric")
        self.q = sp.Matrix([rat(v) for v in q])
        self.b = sp.Matrix([rat(v) for v in b])
        self.c = sp.Matrix([rat(v) for v in c])
        self.a = rat(a)
        self.H = sp.eye(n) - self.b * self.b.T
        self.ct = -2 * (self.c - self.a * self.b)
        self.d = self.a ** 2 - (self.c.T * self.c)[0]
        self.bb = (self.b.T * self.b)[0]
        self.gap = (self.b.T * self.c)[0] - self.a
        z = lambda M: [[R(M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
        v = lambda x: [R(e) for e in x]
        self.zQ, self.zH, self.zq, self.zb, self.zc = z(self.Q), z(self.H), v(self.q), v(self.b), v(self.c)
        self.za = R(self.a)

    # ---------------- polynomial expressions for z3
    def f(self, x):
        return dot(x, mv(self.zQ, x)) + dot(self.zq, x)

    def g(self, x):                       # squared constraint, g <= 0
        w = [xi - ci for xi, ci in zip(x, self.zc)]
        s = dot(self.zb, x) - self.za
        return dot(w, w) - s * s

    def lin(self, x):
        return dot(self.zb, x) - self.za

    def feasible(self, x):
        return z3.And(self.g(x) <= 0, self.lin(x) >= 0)

    def grad_g(self, x):
        s = self.lin(x)
        return [2 * (x[i] - self.zc[i]) - 2 * s * self.zb[i] for i in range(self.n)]

    def cone(self, z):                    # recession directions / apex directions, normalised
        return z3.And(dot(z, z) <= 1, dot(self.zb, z) == 1)

    def psd(self):
        v = reals("v", self.n)
        return not exists(dot(v, mv(self.zQ, v)) < 0)


# ================================================================ boundedness
def forall_small(body):
    """exists eps0>0 such that body(t) holds for every 0<t<eps0."""
    t, e = z3.Real("t"), z3.Real("eps0")
    return exists(e > 0, z3.ForAll([t], z3.Implies(z3.And(t > 0, t < e), body(t))))


def boundedness(P):
    n = P.n
    if P.bb < 1:
        return True, "compact"
    if P.bb == 1:
        b, Q = P.b, P.Q
        q11 = (b.T * Q * b)[0]
        if P.gap == 0:                                  # parabolic ray
            B = (2 * b.T * Q * P.c + P.q.T * b)[0]
            return bool(q11 > 0 or (q11 == 0 and B >= 0)), "ray"
        if q11 < 0:
            return False, "q11<0"
        if q11 > 0:
            return True, "q11>0"
        q12 = (sp.eye(n) - b * b.T) * Q * b
        if any(e != 0 for e in q12):
            return False, "q12!=0"
        c1 = -2 * P.gap
        v = reals("v", n)
        ball = [dot(P.zb, v) == 0, dot(v, v) <= 1]
        q1 = (P.q.T * b)[0]
        phi = R(q1) - R(c1) * dot(v, mv(P.zQ, v))
        if exists(*ball, phi < 0):
            return False, "phi<0"
        if not exists(*ball, phi == 0):
            return True, "phi>0"
        c2 = P.ct - c1 * b
        lin = P.q - q1 * b - (sp.eye(n) - b * b.T) * Q * c2
        lv = [R(e) for e in lin]
        return (not exists(*ball, phi == 0, dot(lv, v) < 0)), "phi=0, psi"
    # ||b|| > 1
    z = reals("z", n)
    zQz = dot(z, mv(P.zQ, z))
    if exists(P.cone(z), zQz < 0):
        return False, "q11+phi*<0"
    if not exists(P.cone(z), zQz == 0):
        return True, "q11+phi*>0"
    x0 = P.H.LUsolve(-P.ct / 2)
    g = [R(e) for e in (P.q + 2 * P.Q * x0)]
    if exists(P.cone(z), zQz == 0, dot(g, z) < 0):
        return False, "eta*<0"
    if not exists(P.cone(z), zQz == 0, dot(g, z) == 0):
        return True, "eta*>0"
    # eta* = 0 : bounded iff m(eps) >= -C eps^2 for small eps (Puiseux order p >= 2)
    C, t, e = z3.Real("C"), z3.Real("t"), z3.Real("eps0")
    body = z3.Implies(z3.And(t > 0, t < e, P.cone(z)), zQz + t * dot(g, z) >= -C * t * t)
    return exists(C > 0, e > 0, z3.ForAll([t] + z, body)), "eta*=0, order test"


# ================================================================ exact algebra at a root
L = sp.Symbol("lam")


class Root:
    """The real root of the irreducible rational polynomial f in [lo, hi]."""
    def __init__(self, f, lo, hi):
        self.f, self.lo, self.hi = sp.Poly(f, L, domain="QQ"), lo, hi

    def red(self, e):
        return sp.Poly(e, L, domain="QQ").rem(self.f)

    def inv(self, p):
        return p.invert(self.f)

    def sign(self, e):
        p = self.red(e)
        if p.is_zero:
            return 0
        if p.degree() == 0:
            return 1 if p.LC() > 0 else -1
        while self.lo != self.hi and p.count_roots(self.lo, self.hi):
            eps = (self.hi - self.lo) / 16
            self.lo, self.hi = self.f.refine_root(self.lo, self.hi, eps=eps)
        v = p.eval((self.lo + self.hi) / 2)
        return 1 if v > 0 else -1

    def inertia(self, M):
        """(negative, zero) eigenvalue counts of the symmetric matrix M(alpha)."""
        m = M.rows
        if m == 0:
            return 0, 0
        t = sp.Dummy("t")
        cf = M.charpoly(t).all_coeffs()                    # highest degree first
        sg = [self.sign(c) for c in cf][::-1]              # sg[k] = sign of t^k coefficient
        zero = next(k for k, s in enumerate(sg) if s)
        neg_seq = [s * (-1) ** k for k, s in enumerate(sg) if s]
        return sum(a != b for a, b in zip(neg_seq, neg_seq[1:])), zero

    def rref(self, rows, ncols):
        """Gaussian elimination over Q(alpha).  Returns (particular, null basis) or None."""
        A = [[self.red(e) for e in row] for row in rows]
        piv, r = [], 0
        for col in range(ncols):
            p = next((i for i in range(r, len(A)) if not A[i][col].is_zero), None)
            if p is None:
                continue
            A[r], A[p] = A[p], A[r]
            iv = self.inv(A[r][col])
            A[r] = [self.red(e * iv) for e in A[r]]
            for i in range(len(A)):
                if i != r and not A[i][col].is_zero:
                    k = A[i][col]
                    A[i] = [self.red(x - k * y) for x, y in zip(A[i], A[r])]
            piv.append(col)
            r += 1
        if any(not A[i][ncols].is_zero for i in range(r, len(A))):
            return None
        zero = self.red(0)
        part = [zero] * ncols
        for i, col in enumerate(piv):
            part[col] = A[i][ncols]
        basis = []
        for free in (j for j in range(ncols) if j not in piv):
            v = [zero] * ncols
            v[free] = self.red(1)
            for i, col in enumerate(piv):
                v[col] = -A[i][free]
            basis.append(v)
        return part, basis


def classify_root(P, rt, x):
    """Exact second-order classification at (alpha, x), x in Q(alpha)^n."""
    n = P.n
    M = (P.Q + L * P.H).applyfunc(lambda e: rt.red(e).as_expr())
    neg, zero = rt.inertia(M)
    glob = neg == 0
    xe = sp.Matrix([p.as_expr() for p in x])
    s = (P.b.T * xe)[0] - P.a
    a = [rt.red(2 * (xe[i] - P.c[i]) - 2 * s * P.b[i]).as_expr() for i in range(n)]
    lam0 = rt.sign(L) == 0
    if lam0:
        if not glob:
            return dict(lagrangian_global=False, local=False, strict=False)
        null = rt.rref([list(M.row(i)) + [0] for i in range(n)], n)[1]
        N = sp.Matrix.hstack(sp.zeros(n, 0), *[sp.Matrix([p.as_expr() for p in v]) for v in null])
        perp = all(rt.sign(e) == 0 for e in (sp.Matrix(a).T * N))
        hneg, hzero = rt.inertia(N.T * P.H * N) if N.cols else (0, 0)
        return dict(lagrangian_global=True, local=True, strict=bool(perp and not hneg and not hzero))
    k = next(i for i in range(n) if rt.sign(a[i]) != 0)
    V = sp.zeros(n, 0)
    for j in range(n):
        if j != k:
            v = sp.zeros(n, 1)
            v[j], v[k] = a[k], -a[j]
            V = V.row_join(v)
    MT = (V.T * M * V).applyfunc(lambda e: rt.red(e).as_expr())
    tneg, tzero = rt.inertia(MT)
    if tneg:
        return dict(lagrangian_global=glob, local=False, strict=False)
    if not tzero:
        return dict(lagrangian_global=glob, local=True, strict=True)
    return dict(lagrangian_global=glob, degenerate=True)


# ================================================================= candidates
def isolate(poly, lam):
    """(factor, lo, hi) for every distinct real root of poly."""
    out = []
    for fac, _ in sp.factor_list(poly.as_expr(), lam)[1]:
        fp = sp.Poly(fac, lam)
        if fp.degree() < 1:
            continue
        for (lo, hi), _m in fp.intervals(eps=sp.Rational(1, 10 ** 8)):
            out.append((fp, lo, hi))
    return out


def root_cons(fp, lo, hi, z):
    val = z3.RealVal(0)
    for coef in fp.all_coeffs():
        val = val * z + R(coef)
    return [z == R(lo)] if lo == hi else [val == 0, z >= R(lo), z <= R(hi)]


def stationarity(P, x, lam):
    Qx, Hx = mv(P.zQ, x), mv(P.zH, x)
    ct = [R(e) for e in P.ct]
    return [2 * (Qx[i] + lam * Hx[i]) + P.zq[i] + lam * ct[i] == 0 for i in range(P.n)]


def candidates(P):
    """List of (kind, x variables, lambda variable, defining constraints)."""
    n, out, notes = P.n, [], []
    lam = L

    def new(kind, extra, info=None):
        k = len(out)
        x, l = reals(f"x{k}_", n), z3.Real(f"l{k}")
        cons = extra(x, l)
        if info is not None or exists(*cons):
            out.append((kind, x, l, cons, info))

    strict_branch = lambda x: P.lin(x) > 0              # excludes the apex
    if P.Q_psd:
        new("interior", lambda x, l: [l == 0, *stationarity(P, x, l), P.g(x) < 0, strict_branch(x)])
    M = P.Q + lam * P.H
    r = -P.q - lam * P.ct
    detM = sp.Poly(sp.expand(M.det(method="berkowitz")), lam)

    def boundary(x, l):
        return [l >= 0, *stationarity(P, x, l), P.g(x) == 0, strict_branch(x)]

    if detM.is_zero:
        notes.append("det M == 0 identically: the whole boundary stationary set is treated as one family")
        new("singular", boundary)
        return out, notes
    y = M.adjugate(method="berkowitz") * r                       # y = adj(M) r / (2 det M)
    D = detM.as_expr()
    pK = sp.Poly(sp.expand((y.T * P.H * y)[0] / 4 + (P.ct.T * y)[0] * D / 2 - P.d * D ** 2), lam)

    def at_root(rt, ws):
        """constraints x = xp + N w at lambda = alpha."""
        def extra(x, l):
            part, basis = ws
            w = reals(f"w{len(out)}_", len(basis))
            ev = lambda p: det_z(p, l)
            return root_cons(rt.f, rt.lo, rt.hi, l) + [
                x[i] == ev(part[i]) + z3.Sum([ev(v[i]) * wj for v, wj in zip(basis, w)] + [z3.RealVal(0)])
                for i in range(n)] + [l >= 0, P.g(x) == 0, strict_branch(x)]
        return extra

    for fp, lo, hi in isolate(detM, lam):                        # singular multipliers
        rt = Root(fp, lo, hi)
        if rt.sign(lam) < 0:
            continue
        sol = rt.rref([list(M.row(i)) + [r[i] / 2] for i in range(n)], n)
        if sol is not None:                                      # range condition
            new("singular", at_root(rt, sol))
    if pK.is_zero:
        notes.append("det K == 0 identically: rational branch y(lambda)")
        new("rational_branch", lambda x, l: boundary(x, l) + [det_z(detM, l) != 0])
        return out, notes
    for fp, lo, hi in isolate(pK, lam):
        rt = Root(fp, lo, hi)
        if rt.sign(lam) < 0 or rt.sign(D) == 0:
            continue
        inv = rt.inv(rt.red(2 * D))
        x = [rt.red(rt.red(y[i]) * inv) for i in range(n)]
        if rt.sign((P.b.T * sp.Matrix([p.as_expr() for p in x]))[0] - P.a) <= 0:
            continue
        new("regular", at_root(rt, (x, [])), info=classify_root(P, rt, x))
    return out, notes


def det_z(poly, z):
    val = z3.RealVal(0)
    for coef in poly.all_coeffs():
        val = val * z + R(coef)
    return val


# ============================================================= classification
def M_form(P, v, l):
    return dot(v, mv(P.zQ, v)) + l * dot(v, mv(P.zH, v))


def is_local_by_definition(P, x, cons, strict=False):
    y, e = reals("y", P.n), z3.Real("delta")
    w = [yi - xi for yi, xi in zip(y, x)]
    near = z3.And(P.feasible(y), dot(w, w) < e, *([dot(w, w) > 0] if strict else []))
    better = P.f(y) > P.f(x) if strict else P.f(y) >= P.f(x)
    return exists(*cons, e > 0, z3.ForAll(y, z3.Implies(near, better)))


def classify(P, x, l, cons):
    """Theorems 'second-order classification' (+ singular tangent case by its definition)."""
    v = reals("v", P.n)
    nz = dot(v, v) == 1
    out = dict(lagrangian_global=not exists(*cons, nz, M_form(P, v, l) < 0))
    if not exists(*cons, l > 0):                          # lambda = 0
        if not out["lagrangian_global"]:
            return dict(out, local=False, strict=False)
        # strict iff no nearby feasible point has the same value
        a = P.grad_g(x)
        Mv0 = [dot(row, v) + l * dot(rowH, v) == 0 for row, rowH in zip(P.zQ, P.zH)]
        bad = exists(*cons, nz, *Mv0, z3.Or(dot(a, v) != 0, dot(v, mv(P.zH, v)) <= 0))
        return dict(out, local=True, strict=not bad)
    tang = [nz, dot(P.grad_g(x), v) == 0]
    if exists(*cons, *tang, M_form(P, v, l) < 0):
        return dict(out, local=False, strict=False)
    if not exists(*cons, *tang, M_form(P, v, l) <= 0):
        return dict(out, local=True, strict=True)
    loc = True if out["lagrangian_global"] else is_local_by_definition(P, x, cons)
    st = is_local_by_definition(P, x, cons, strict=True) if loc else False
    return dict(out, local=loc, strict=st)


def apex(P):
    n = P.n
    pc = [R(e) for e in (2 * P.Q * P.c + P.q)]
    z = reals("z", n)
    ell_neg = exists(P.cone(z), dot(pc, z) < 0)
    chi_neg = exists(P.cone(z), dot(z, mv(P.zQ, z)) < 0)
    glob = not ell_neg and not chi_neg

    def m_ok(strict):
        def body(t):
            val = dot(pc, z) + t * dot(z, mv(P.zQ, z))
            return z3.ForAll(z, z3.Implies(P.cone(z), val > 0 if strict else val >= 0))
        return forall_small(body)

    if ell_neg:
        local = strict = False
    elif not exists(P.cone(z), dot(pc, z) == 0):          # ell* > 0
        local = strict = True
    else:                                                 # ell* = 0 : sign of m_ap(t)
        local = m_ok(False)
        strict = m_ok(True) if local else False
    return dict(global_=glob, local=local, strict=strict)


def approx(model, e, digits=12):
    v = model.eval(e, model_completion=True)
    s = v.approx(digits).as_decimal(digits) if z3.is_algebraic_value(v) else v.as_decimal(digits)
    return float(s.rstrip("?"))


def solve(Q, q, b, c, a):
    P = Problem(Q, q, b, c, a)
    P.Q_psd = Root(L, 0, 0).inertia(P.Q)[0] == 0
    res = dict(status="", bounded=None, rule="", points=[], notes=[], value=None)
    if P.bb <= 1 and P.gap < 0:
        return dict(res, status="infeasible")
    if P.bb < 1 and P.gap == 0 or (P.bb == 0 and P.a == 0):
        val = float((P.c.T * P.Q * P.c + P.q.T * P.c)[0])
        return dict(res, status="optimal", bounded=True, value=val, rule="singleton",
                    points=[dict(kind="singleton", x=[float(e) for e in P.c], glob=True, local=True, strict=True)])
    res["bounded"], res["rule"] = boundedness(P)
    if P.bb == 1 and P.gap == 0:                          # parabolic ray x = c + t b
        A = (P.b.T * P.Q * P.b)[0]
        B = (2 * P.b.T * P.Q * P.c + P.q.T * P.b)[0]
        ts = []
        if A > 0 and B < 0:
            ts = [(-B / (2 * A), True, True)]
        elif B > 0 or (B == 0 and A > 0):
            ts = [(sp.Integer(0), None, True)]
        elif A == 0 and B == 0:
            res["notes"].append("every point of the ray is a (non-strict) global minimizer")
            ts = [(sp.Integer(0), True, False)]
        for t, glob, strict in ts:
            x = P.c + t * P.b
            val = (x.T * P.Q * x + P.q.T * x)[0]
            if glob is None:                              # t = 0 is the ray minimum iff bounded
                glob = res["bounded"]
            res["points"].append(dict(kind="ray", x=[float(e) for e in x], glob=bool(glob), local=True,
                                      strict=strict, value=float(val)))
    else:
        cands, res["notes"] = candidates(P)
        if P.bb > 1 and P.gap == 0:
            ap = apex(P)
            x = reals("ap", P.n)
            cands.append(("apex", x, None, [xi == ci for xi, ci in zip(x, P.zc)], None))
        for kind, x, l, cons, known in cands:
            if kind == "apex":
                info = dict(glob=ap["global_"], local=ap["local"], strict=ap["strict"])
            else:
                try:
                    if known is None:
                        k = classify(P, x, l, cons)
                    elif known.get("degenerate"):      # M_T singular PSD: decide by the definition
                        loc = True if known["lagrangian_global"] else is_local_by_definition(P, x, cons)
                        k = dict(known, local=loc,
                                 strict=is_local_by_definition(P, x, cons, True) if loc else False)
                    else:
                        k = known
                except Undecided:
                    k = dict(known or dict(lagrangian_global=None), local=None, strict=None)
                    res["notes"].append("a local-minimality test is UNDECIDED")
                lg = k["lagrangian_global"]
                info = dict(glob=bool(lg and res["bounded"]), local=k["local"], strict=k["strict"])
                if P.Q_psd:
                    info["glob"] = True                  # KKT point of a convex problem
                if kind in ("singular", "rational_branch"):
                    res["notes"].append(f"{kind}: labels refer to one representative of the family")
            m = solve_z3(*cons)
            res["points"].append(dict(kind=kind, x=[approx(m, e) for e in x], value=approx(m, P.f(x)),
                                      _v=(x, cons), **info))
    # ---- global value
    glob = [p for p in res["points"] if p["glob"]]
    coercive = res["rule"] in ("compact", "q11+phi*>0", "q11>0")
    if not res["bounded"]:
        res["status"] = "unbounded"
    elif glob:
        res["status"], res["value"] = "optimal", glob[0]["value"]
    elif coercive:                                        # attained: smallest candidate value, compared exactly
        best = res["points"][0]
        for p in res["points"][1:]:
            (x1, c1), (x2, c2) = p["_v"], best["_v"]
            if exists(*c1, *c2, P.f(x1) < P.f(x2)):
                best = p
        best["glob"] = True
        res["status"], res["value"] = "optimal", best["value"]
    else:
        res["status"] = "bounded, attainment not certified"
    for p in res["points"]:
        p.pop("_v", None)
    return res


if __name__ == "__main__":
    ex = solve([[1, 0], [0, -1]], [1, 0], [2, 0], [0, 0], 0)      # apex remark of the paper
    print(ex)
