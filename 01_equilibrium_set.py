"""
01_equilibrium_set.py -- Sections 2 and 3: the set of generalized Nash equilibria.

Reproduces
  * the Nash equilibrium without standards and the variational equilibrium (VE);
  * Proposition 1: the GNE set is {x >= 0 : q_1(x) = 100, Q x <= b} (station 2 slack);
  * the corners of this polygon and the ranges of profits, total surplus and emissions;
  * Table 1 (outcomes at selected equilibria).

Why Q x <= b: a GNE with station 1 binding needs b_j - (Q x)_j = M_j * U[0, j] for some
multiplier M_j >= 0, which is possible exactly when b_j - (Q x)_j >= 0 ("no firm would
gain by producing less"). For a firm with x_j = 0 the condition is weaker, but here
(Q x)_j = d2 * sum(x) is far below b_j, so writing Q x <= b for all firms loses nothing.
"""
import numpy as np
from scipy.optimize import minimize
from model import (U, K, Q, b, e, J, profits, total_surplus, consumer_surplus, emissions,
                   nash_no_standards, variational_equilibrium, vertices, lp, fmt)

a = U[0]                                     # coefficients at station 1, a_j = U[0, j]

# --- Without standards ------------------------------------------------------
xn = nash_no_standards()
print("Nash equilibrium without standards:", fmt(xn), " q =", fmt(U @ xn, 1))

# --- Variational equilibrium -----------------------------------------------
xv, lv = variational_equilibrium()
print("VE:", fmt(xv, 3), " shadow prices", fmt(lv, 4), " q =", fmt(U @ xv))

# --- Can station 2 bind while station 1 holds? ------------------------------
# Feasibility LP: q_2 = 100, q_1 <= 100, Q x <= b, x >= 0.
r = lp(np.zeros(J), A_ub=np.r_[[a], Q], b_ub=np.r_[K[0], b], A_eq=[U[1]], b_eq=[K[1]])
print("Station 2 can bind while station 1 holds:", r is not None)

# --- The GNE set: polygon on the face q_1 = 100 -----------------------------
A_ub = np.r_[-np.eye(J), Q, [U[1]]]          # x >= 0, Q x <= b, q_2 <= 100
b_ub = np.r_[np.zeros(J), b, K[1]]
V = vertices([a], [K[0]], A_ub, b_ub)
print("\nCorners of the GNE set (q_1 = 100):")
for v in V:
    print("  x =", fmt(v), " profits", fmt(profits(v)), " surplus %.2f" % total_surplus(v),
          " emissions %.2f" % emissions(v))


def in_set(x):
    """Membership test for the GNE set (used for the dense grid check)."""
    return (x >= -1e-9).all() and (Q @ x <= b + 1e-9).all() and U[1] @ x <= K[1] + 1e-9


# Dense grid over (x1, x3); x2 is fixed by q_1 = 100. Checks that the ranges are
# attained at corners (profits are not concave in x, so this is checked, not assumed).
g1, g3 = np.meshgrid(np.linspace(0, 31, 621), np.linspace(0, 25, 501))
x2 = (K[0] - a[0] * g1 - a[2] * g3) / a[1]
G = np.c_[g1.ravel(), x2.ravel(), g3.ravel()]
G = G[[in_set(x) for x in G]]
PG = np.array([profits(x) for x in G])

print("\nRanges over the GNE set (corners | dense grid check):")
PV = np.array([profits(v) for v in V])
for j in range(J):
    print(f"  firm {j+1} profit: {PV[:, j].min():.2f} - {PV[:, j].max():.2f}"
          f"   | grid {PG[:, j].min():.2f} - {PG[:, j].max():.2f}")
EV = [emissions(v) for v in V]
print(f"  emissions: {min(EV):.2f} - {max(EV):.2f}  (linear, so attained at corners)")

# --- Highest total surplus and highest joint profit (concave programs) -------
cons = [{"type": "eq", "fun": lambda x: a @ x - K[0]},
        {"type": "ineq", "fun": lambda x: b - Q @ x},
        {"type": "ineq", "fun": lambda x: K[1] - U[1] @ x}]


def maximize(f):
    """Maximize a concave function over the GNE set, starting from every corner."""
    best = None
    for x0 in V:
        r = minimize(lambda x: -f(x), x0, constraints=cons, bounds=[(0, None)] * J,
                     method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
        if r.success and (best is None or -r.fun > f(best)):
            best = r.x
    return best


x_ts = maximize(total_surplus)
x_jp = maximize(lambda x: profits(x).sum())
WV = [total_surplus(v) for v in V]
print(f"  total surplus: {min(WV):.2f} (corner) - {total_surplus(x_ts):.2f} (concave maximum)"
      f";  spread / VE value = {(total_surplus(x_ts) - min(WV)) / total_surplus(xv):.2f}")

# --- Table 1 ----------------------------------------------------------------
# Smallest uniform penalty (explained in 03_penalty_leakage.py): minimize lam over
# variables (x, lam) subject to q_1 = 100 and 0 <= b_j - (Q x)_j <= lam * a_j.
z = lp(np.r_[np.zeros(J), 1.0],
       A_ub=np.r_[np.c_[-Q, -a], np.c_[Q, np.zeros(J)]], b_ub=np.r_[-b, b],
       A_eq=[np.r_[a, 0.0]], b_eq=[K[0]])
x_pen = z[:J]
x_kr = np.array([24.63, 14.66, 0.40])       # Krawczyk (2007), Rosen-weighted equilibrium
x_f1 = V[np.argmax(V[:, 0])]
x_f3 = V[np.argmax(V[:, 2])]
rows = [("VE", xv), ("Highest total surplus", x_ts), ("Highest joint profit", x_jp),
        ("  (Krawczyk 2007 point)", x_kr), ("Smallest uniform penalty", x_pen),
        ("Firm 1 alone", x_f1), ("Firm 3 alone", x_f3)]
print("\nTable 1")
print(f"{'Equilibrium':26s}{'x':>24s}{'pi1':>8s}{'pi2':>8s}{'pi3':>8s}{'Surplus':>9s}{'Emiss.':>8s}{'q2':>8s}")
for name, x in rows:
    p = profits(x)
    print(f"{name:26s}{fmt(x):>24s}{p[0]:8.2f}{p[1]:8.2f}{p[2]:8.2f}"
          f"{total_surplus(x):9.2f}{emissions(x):8.2f}{U[1] @ x:8.2f}")
