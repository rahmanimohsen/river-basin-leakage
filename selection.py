"""
selection.py -- exact test of whether the penalty at the VE levels selects the VE.

Used by 08_sensitivity.py. Works for any data, including instances in which some
firms produce nothing at the VE (where Propositions 3 and 4, which assume x* > 0,
do not apply directly).

Penalty game at levels lambda*: firm j pays lambda*_l * max(0, q_l(x) - K_l) for each l.
A profile x with q(x) <= K is an equilibrium of this game ("overload-free equilibrium")
iff there are multipliers 0 <= M_jl <= lambda*_l, zero at stations that are slack at x, with

    b_j - (Q x)_j - sum_l M_jl U_lj <= 0,   with equality if x_j > 0.

Because U > 0, for a set S of stations binding at x the attainable values of
sum_l M_jl U_lj are the whole interval [0, cap_j], cap_j = sum_{l in S} lambda*_l U_lj.
So, for a set P of producing firms, the overload-free equilibria form the polytope

    U_S x = K_S,  U_{not S} x <= K_{not S},  x_j = 0 (j not in P),
    0 <= b_j - (Q x)_j <= cap_j (j in P),   b_j - (Q x)_j <= cap_j (j not in P).

The VE is selected iff every such polytope is empty or equal to {x*}.
This is the exact, global test; analytic_condition() gives the conditions of Proposition 4. We test this with
two linear programs per (S, P): maximize and minimize c^T x for a fixed generic direction c.
A polytope with more than one point gives different values (with probability one in c),
and a single point is compared with x*.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import linprog

_C = np.array([0.7316, 1.2189, 0.9542])      # fixed generic direction


def _subsets(n, empty=False):
    return [list(c) for r in range(0 if empty else 1, n + 1) for c in combinations(range(n), r)]


def selects(Um, Qm, bm, Kv, x_ve, lam_ve, tol=1e-6):
    """True if the VE is the only overload-free equilibrium of the penalty game at lam_ve."""
    nL, nJ = Um.shape
    c = _C[:nJ]
    for S in _subsets(nL):
        O = [l for l in range(nL) if l not in S]
        cap = Um[S].T @ lam_ve[S]
        for P in _subsets(nJ, empty=True):
            N = [j for j in range(nJ) if j not in P]
            # inequality rows:  -(b - Qx) <= 0 for P,  (b - Qx) <= cap for all,  U_O x <= K_O
            A_ub, b_ub = [], []
            for j in P:
                A_ub.append(Qm[j]); b_ub.append(bm[j])            # Q x <= b  (b - Qx >= 0)
            for j in range(nJ):
                A_ub.append(-Qm[j]); b_ub.append(cap[j] - bm[j])  # b - Qx <= cap
            for l in O:
                A_ub.append(Um[l]); b_ub.append(Kv[l])
            bounds = [(0, None) if j in P else (0, 0) for j in range(nJ)]
            vals = []
            for sgn in (1, -1):
                r = linprog(sgn * c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                            A_eq=Um[S], b_eq=Kv[S], bounds=bounds, method="highs")
                if r.status == 2:                                  # infeasible
                    break
                vals.append(r.x)
            if not vals:
                continue
            if np.abs(vals[0] - vals[1]).max() > tol or np.abs(vals[0] - x_ve).max() > tol:
                return False
    return True


def analytic_condition(Um, Qm, x_ve, B, sign_free=True):
    """
    Condition of Proposition 4 on the producing firms P = {j : x*_j > 0}:
    R = U[B, P] Q[P, P]^{-1}. Returns the best margin

        max_z min_j (z^T R)_j   over z >= 0 with sum(z) = 1     (sign_free=False, part (i)),
                                over z with |z_l| <= 1           (sign_free=True, part (ii)).

    Part (i) (margin > 0) is sufficient for selection; part (ii) (margin > 0) is necessary,
    and is equivalent to the VE being the only overload-free equilibrium near x*.
    For one binding station both reduce to a_j > abar over the producing firms.
    """
    P = [j for j in range(len(x_ve)) if x_ve[j] > 1e-7]
    R = Um[np.ix_(B, P)] @ np.linalg.inv(Qm[np.ix_(P, P)])
    nB, nP = R.shape
    if sign_free:
        r = linprog(np.r_[np.zeros(nB), -1.0], A_ub=np.c_[-R.T, np.ones(nP)], b_ub=np.zeros(nP),
                    bounds=[(-1, 1)] * nB + [(None, None)], method="highs")
    else:
        r = linprog(np.r_[np.zeros(nB), -1.0], A_ub=np.c_[-R.T, np.ones(nP)], b_ub=np.zeros(nP),
                    A_eq=[np.r_[np.ones(nB), 0.0]], b_eq=[1.0],
                    bounds=[(0, None)] * nB + [(None, None)], method="highs")
    return r.x[-1]
