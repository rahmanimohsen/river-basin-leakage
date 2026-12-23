"""
model.py -- data and basic functions of the river basin pollution game.

Paper: Z. Mashreghi, M. Nasri, M. Rahmani, "Pollution Leakage and Equilibrium
Selection under Shared Standards in the River Basin Pollution Game".

Model (Section 2 of the paper)
------------------------------
Firms j = 1..J choose outputs x_j >= 0 and earn

    pi_j(x) = (d1 - d2 * sum_i x_i) * x_j - (c1_j + c2_j * x_j) * x_j .

Firm j discharges e_j * x_j into the river. The decay-and-transportation
coefficient delta[j, l] converts this discharge into concentration at
monitoring station l, so the standards are

    q_l(x) = sum_j U[l, j] * x_j <= K_l ,   U[l, j] = delta[j, l] * e_j .

With b_j = d1 - c1_j, k_j = 2 c2_j + d2 and Q = diag(k) + d2 * 1 1^T, the
marginal profit of firm j is b_j - (Q x)_j.

Data: Haurie and Krawczyk (1997), Krawczyk and Uryasev (2000).
All scripts import this file, so the data are defined in one place only.
"""
import numpy as np
from scipy.optimize import linprog

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
d1, d2 = 3.0, 0.01                       # inverse demand p = d1 - d2 * total output
c1 = np.array([0.10, 0.12, 0.15])        # linear cost coefficients
c2 = np.array([0.01, 0.05, 0.01])        # quadratic cost coefficients
e = np.array([0.50, 0.25, 0.75])         # emission rate per unit of output

# delta[j, l]: decay-and-transportation coefficient from firm j to station l
delta = np.array([[6.5, 4.583],
                  [5.0, 6.25],
                  [5.5, 3.75]])

K = np.array([100.0, 100.0])             # standards (maximum concentrations)

J, L = delta.shape                       # 3 firms, 2 stations


def pollution_matrix(e=e, delta=delta):
    """U[l, j] = delta[j, l] * e_j: concentration at station l per unit of firm j's output."""
    return (delta * e[:, None]).T


U = pollution_matrix()                   # L x J
b = d1 - c1                              # intercepts of marginal profit
k = 2 * c2 + d2                          # own slopes of marginal profit
Q = np.diag(k) + d2 * np.ones((J, J))    # marginal profit is b - Q x
Qinv = np.linalg.inv(Q)


# ----------------------------------------------------------------------------
# Outcomes
# ----------------------------------------------------------------------------
def profits(x):
    """Profit of each firm before any tax or penalty."""
    x = np.asarray(x, float)
    price = d1 - d2 * x.sum()
    return price * x - (c1 + c2 * x) * x


def consumer_surplus(x):
    """Consumer surplus under linear demand: (d2 / 2) * (total output)^2."""
    return 0.5 * d2 * np.sum(x) ** 2


def total_surplus(x):
    """Total surplus = profits + consumer surplus (pollution below the standard is not valued)."""
    return profits(x).sum() + consumer_surplus(x)


def emissions(x, e=e):
    """Total discharge into the river, sum_j e_j x_j."""
    return float(e @ np.asarray(x, float))


# ----------------------------------------------------------------------------
# Equilibria
# ----------------------------------------------------------------------------
def nash_no_standards():
    """Cournot-Nash equilibrium without standards (all firms produce here): Q x = b."""
    return np.linalg.solve(Q, b)


def taxed_equilibrium(t_out, Qm=Q, bm=b):
    """
    Unique Nash equilibrium when firm j pays t_out[j] per unit of output.

    Each firm maximizes pi_j - t_out[j] x_j, so x solves the linear
    complementarity problem  x >= 0,  b - t_out - Q x <= 0,  x_j (b - t_out - Q x)_j = 0.
    Solved by a small active-set loop (Q is positive definite, so the solution is unique).
    """
    rhs = bm - t_out
    active = np.ones(len(bm), bool)          # firms assumed to produce
    for _ in range(50):
        x = np.zeros(len(bm))
        idx = np.where(active)[0]
        if len(idx):
            x[idx] = np.linalg.solve(Qm[np.ix_(idx, idx)], rhs[idx])
        slack = rhs - Qm @ x                 # marginal profit at x
        new = (x > 1e-12) | (~active & (slack > 1e-12))
        if (new == active).all():
            return np.maximum(x, 0)
        active = new
    raise RuntimeError("active-set loop did not converge")


def variational_equilibrium(Kv=K, Um=U, Qm=Q, bm=b):
    """
    Variational (normalized) equilibrium: the GNE in which all firms face the same
    multiplier lambda_l at each station. It solves the KKT system

        x >= 0,  b - Q x - U^T lambda <= 0,  x_j (b - Q x - U^T lambda)_j = 0,
        lambda >= 0,  U x <= K,  lambda_l (K - U x)_l = 0.

    Since Q is positive definite the VE is unique. We try every set P of producing firms
    and every set S of binding stations, solve the resulting linear equations and keep
    the solution that satisfies all signs. Firms may produce nothing at the VE.
    Returns (x, lambda).
    """
    from itertools import combinations
    nJ, nL = len(bm), len(Kv)
    Ps = [list(c) for r in range(nJ, 0, -1) for c in combinations(range(nJ), r)]
    Ss = [list(c) for r in range(nL + 1) for c in combinations(range(nL), r)]
    for P in Ps:
        for S in Ss:
            n = len(S)
            QP = Qm[np.ix_(P, P)]
            A = np.block([[QP, Um[np.ix_(S, P)].T], [Um[np.ix_(S, P)], np.zeros((n, n))]]) if n else QP
            try:
                sol = np.linalg.solve(A, np.r_[bm[P], Kv[S]] if n else bm[P])
            except np.linalg.LinAlgError:
                continue
            x = np.zeros(nJ)
            x[P] = sol[:len(P)]
            lam = np.zeros(nL)
            lam[S] = sol[len(P):]
            slack = bm - Qm @ x - Um.T @ lam            # marginal profit net of lambda
            if ((x >= -1e-9).all() and (lam >= -1e-9).all() and (Um @ x <= Kv + 1e-7).all()
                    and (slack <= 1e-9).all()):
                return np.maximum(x, 0), np.maximum(lam, 0)
    raise RuntimeError("no VE found")


# ----------------------------------------------------------------------------
# Polytopes: exact vertex enumeration in R^3
# ----------------------------------------------------------------------------
def vertices(A_eq, b_eq, A_ub, b_ub, tol=1e-7):
    """
    Vertices of {x in R^3 : A_eq x = b_eq, A_ub x <= b_ub}.

    With m equality rows, a vertex is a point where 3 - m independent inequality
    rows are tight. We solve every such square system and keep the feasible points.
    Used to compute exact corners and ranges of the equilibrium sets.
    """
    from itertools import combinations
    A_eq, A_ub = np.atleast_2d(A_eq), np.atleast_2d(A_ub)
    m = A_eq.shape[0]
    out = []
    for rows in combinations(range(A_ub.shape[0]), 3 - m):
        A = np.r_[A_eq, A_ub[list(rows)]]
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        x = np.linalg.solve(A, np.r_[b_eq, b_ub[list(rows)]])
        if (A_ub @ x <= b_ub + tol).all() and np.allclose(A_eq @ x, b_eq, atol=1e-6):
            if not any(np.allclose(x, y, atol=1e-6) for y in out):
                out.append(x)
    return np.array(out)


def lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None):
    """Minimize c^T x subject to the constraints and x >= 0 (thin wrapper around scipy)."""
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=[(0, None)] * len(c), method="highs")
    if not r.success:
        return None
    return r.x


def fmt(v, nd=2):
    """Format a vector for printing."""
    v = np.atleast_1d(np.asarray(v, float)) + 0.0          # + 0.0 turns -0.0 into 0.0
    v[np.abs(v) < 0.5 * 10 ** -nd] = 0.0
    return "(" + ", ".join(f"{t:.{nd}f}" for t in v) + ")"
