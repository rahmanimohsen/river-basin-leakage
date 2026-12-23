"""
02_uniform_tax.py -- Section 4: a uniform tax per unit of pollution (Proposition 2).

The regulator charges every firm tau_l per unit of pollution reaching station l,
whether or not the standard binds. Firm j then pays t_j = sum_l tau_l U[l, j] per unit
of output, and the taxed game has a unique Nash equilibrium x(tau).

Reproduces
  * x(lambda*) = VE (Proposition 2) and that other taxes miss the VE;
  * the equivalent firm-specific output-tax rates t = U^T lambda* = (1.867, 0.718, 2.369);
  * that one common output tax for all firms does not select the VE;
  * after-tax profits (8.94, 15.41, 0.15) and the tax revenue 57.44.
"""
import numpy as np
from model import U, K, J, profits, variational_equilibrium, taxed_equilibrium, fmt

xv, lv = variational_equilibrium()
t = U.T @ lv                                     # output-tax rate of each firm
x_tax = taxed_equilibrium(t)
print("VE                     :", fmt(xv, 4))
print("Taxed equilibrium at lambda*:", fmt(x_tax, 4), " equal to VE:", np.allclose(x_tax, xv))
print("Equivalent output-tax rates t_j = sum_l lambda*_l U[l, j]:", fmt(t, 3))

# Any other tau misses the VE (U has full row rank, so U^T tau != U^T lambda*).
for tau in ([0.55, 0.0], [0.60, 0.0], [0.5744, 0.05]):
    x = taxed_equilibrium(U.T @ np.array(tau))
    print(f"  tau = {fmt(tau, 4)}: x = {fmt(x)}  q = {fmt(U @ x)}")

# A single output tax for all firms: choose the level that meets the standard q_1 = 100
# (bisection), and compare the resulting outputs with the VE.
lo, hi = 0.0, 3.0
for _ in range(100):
    s = 0.5 * (lo + hi)
    x = taxed_equilibrium(np.full(J, s))
    lo, hi = (s, hi) if U[0] @ x > K[0] else (lo, s)
x_single = taxed_equilibrium(np.full(J, hi))
print(f"Single output tax {hi:.4f} meeting q_1 = 100: x = {fmt(x_single)}  (VE is {fmt(xv)})")

# After-tax profits and revenue at the VE
pay = t * xv
print("Profits before tax:", fmt(profits(xv)), " after tax:", fmt(profits(xv) - pay),
      f" revenue {pay.sum():.2f}  (= lambda*_1 x K_1 = {lv[0] * K[0]:.2f})")
