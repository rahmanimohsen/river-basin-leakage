"""
03_penalty_leakage.py -- Section 5.1: penalty on violations, one binding station.

Penalty: firm j pays lambda_l * max(0, q_l(x) - K_l) for each station l, nothing otherwise.
A profile with q(x) <= K is an equilibrium of the penalty game ("overload-free
equilibrium") iff it is a GNE whose firm-specific multipliers satisfy 0 <= M_jl <= lambda_l.
With only station 1 binding this is the polygon

    { x >= 0 : q_1(x) = 100,  0 <= b_j - (Q x)_j <= lambda_1 * a_j  for all j },  a = U[0].

Reproduces
  * the threshold abar = d2 sum(a_i/k_i) / (1 + d2 sum(1/k_i)) = 1.463 and a_2 = 1.25 < abar;
  * (Q^{-1} a)_j = (a_j - abar)/k_j (Sherman-Morrison); firm 2's entry is -1.94 (leakage);
  * Proposition 3 with the data: at lambda_1 = lambda_1* the overload-free set is a region,
    with x_2 in [16.03, 22.19] and firm 1's profit in [44.9, 48.4] (red region of Fig. 1);
  * the smallest uniform penalty 0.5719 < lambda_1* and where it is reached;
  * the Remark (equal coefficients always pass the test);
  * Rosen weights: the weighted (joint-profit) equilibrium is not selected by its penalty either.
"""
import numpy as np
from model import (U, K, Q, Qinv, b, k, d2, J, profits, variational_equilibrium,
                   vertices, lp, fmt)

a = U[0]
xv, lv = variational_equilibrium()
lam = lv[0]

# --- Threshold and leakage --------------------------------------------------
abar = d2 * np.sum(a / k) / (1 + d2 * np.sum(1 / k))
v = Qinv @ a
print(f"k = {fmt(k)}   a = {fmt(a, 4)}   abar = {abar:.4f}")
print("Q^-1 a           :", fmt(v))
print("(a_j - abar)/k_j :", fmt((a - abar) / k), " (Sherman-Morrison check)")
print("Leakage firms (a_j < abar):", [j + 1 for j in range(J) if a[j] < abar])
print(f"Raising firm 2's marginal cost by 1 changes q_1 by {-v[1]:+.2f}")


def overload_free_set(levels):
    """
    Constraints of the overload-free set with station 1 binding, for firm-specific penalty
    levels levels[j] (all equal to lambda_1 for a uniform penalty):
        x >= 0,  Q x <= b,  b - Q x <= levels * a,  q_2 <= K_2,  q_1 = K_1.
    """
    A_ub = np.r_[-np.eye(J), Q, -Q, [U[1]]]
    b_ub = np.r_[np.zeros(J), b, levels * a - b, K[1]]
    return A_ub, b_ub


# --- Proposition 3(i): overload-free equilibria at lambda_1 = lambda_1* ------
A_ub, b_ub = overload_free_set(np.full(J, lam))
V = vertices([a], [K[0]], A_ub, b_ub)
print(f"\nPenalty at lambda_1* = {lam:.4f}: corners of the overload-free set")
for x in V:
    print("  x =", fmt(x), " profits", fmt(profits(x)), " firm prices", fmt((b - Q @ x) / a, 4))
P = np.array([profits(x) for x in V])
print(f"  x_2 range {V[:, 1].min():.2f} - {V[:, 1].max():.2f};"
      f"  firm 1 profit {P[:, 0].min():.2f} - {P[:, 0].max():.2f}")

# Grid check of the profit range inside the region (profits are not concave in x).
rng = np.random.default_rng(0)
W = rng.dirichlet(np.ones(len(V)), 200000) @ V          # random points of the convex hull
PW = np.array([profits(x) for x in W])
print(f"  grid check: firm 1 profit {PW[:, 0].min():.2f} - {PW[:, 0].max():.2f}")

# --- Proposition 3(ii): smallest uniform penalty ----------------------------
# Variables (x, s): minimize s subject to q_1 = 100, 0 <= b - Q x <= s * a.
z = lp(np.r_[np.zeros(J), 1.0],
       A_ub=np.r_[np.c_[-Q, -a], np.c_[Q, np.zeros(J)]], b_ub=np.r_[-b, b],
       A_eq=[np.r_[a, 0.0]], b_eq=[K[0]])
x_min, s_min = z[:J], z[J]
print(f"\nSmallest uniform penalty: {s_min:.4f} (< lambda_1* = {lam:.4f}), reached at x = {fmt(x_min, 3)}"
      f"  q_2 = {U[1] @ x_min:.2f}")

# --- Remark: equal coefficients ---------------------------------------------
a_eq = np.full(J, a.mean())
abar_eq = d2 * np.sum(a_eq / k) / (1 + d2 * np.sum(1 / k))
print(f"\nRemark: with equal coefficients a_j = {a_eq[0]:.3f}, abar = {abar_eq:.3f} < a_j:",
      bool((a_eq > abar_eq).all()))

# --- Rosen weights: penalty at firm-specific levels -------------------------
# The joint-profit-maximizing GNE (a Rosen-weighted equilibrium, Krawczyk 2007).
from scipy.optimize import minimize
cons = [{"type": "eq", "fun": lambda x: a @ x - K[0]},
        {"type": "ineq", "fun": lambda x: b - Q @ x},
        {"type": "ineq", "fun": lambda x: K[1] - U[1] @ x}]
r = minimize(lambda x: -profits(x).sum(), xv, constraints=cons, bounds=[(0, None)] * J,
             method="SLSQP", options={"ftol": 1e-12})
xw = r.x
mu = (b - Q @ xw) / a                                   # its firm prices = lambda*/r_j
print(f"\nJoint-profit equilibrium x = {fmt(xw)}, firm prices {fmt(mu, 3)}")
A_ub, b_ub = overload_free_set(mu)
lo = lp(np.eye(J)[1], A_ub=A_ub, b_ub=b_ub, A_eq=[a], b_eq=[K[0]])
hi = lp(-np.eye(J)[1], A_ub=A_ub, b_ub=b_ub, A_eq=[a], b_eq=[K[0]])
print(f"  penalty at these firm-specific levels: x_2 ranges over {lo[1]:.2f} - {hi[1]:.2f}"
      " -> not selected uniquely")
