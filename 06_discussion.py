"""
06_discussion.py -- Section 7: numbers used in the discussion.

Reproduces
  * cleaner technology: firm 2's after-tax profit at the VE for emission rates
    e_2 = 0.75, 0.5, 0.25 is 0.64, 5.56, 15.41 (the VE and its tax are recomputed for each e_2);
  * overproduction by firm 3 (10 units above its VE output):
      - under the uniform tax the others keep paying the tax, the standard is exceeded and
        firm 3's after-tax profit falls to -1.47;
      - under hard limits firms 1 and 2 must make room: they play the VE of the remaining
        game with firm 3's output fixed, and firm 3's profit rises from 6.61 to 30.0.
"""
import numpy as np
from model import U, K, Q, b, e, profits, pollution_matrix, variational_equilibrium, fmt

# --- Cleaner technology ------------------------------------------------------
print("Firm 2's emission rate and after-tax profits at the VE:")
for e2 in (0.75, 0.5, 0.25):
    ee = e.copy()
    ee[1] = e2
    Um = pollution_matrix(ee)
    x, lam = variational_equilibrium(K, Um)
    t = Um.T @ lam
    print(f"  e_2 = {e2:.2f}: VE {fmt(x)}, tax {lam[0]:.4f}, after-tax profits {fmt(profits(x) - t * x)}")

# --- Overproduction by firm 3 --------------------------------------------------
xv, lv = variational_equilibrium()
t = U.T @ lv
x3 = xv[2] + 10.0
others = [0, 1]
Qo = Q[np.ix_(others, others)]

# (a) Uniform tax: firms 1 and 2 best-respond to x3 at the same tax rates.
xo = np.linalg.solve(Qo, (b - t)[others] - Q[others, 2] * x3)
x = np.r_[xo, x3]
print(f"\nUniform tax, firm 3 produces {x3:.2f}: x = {fmt(x)}, q = {fmt(U @ x)}, "
      f"after-tax profits {fmt(profits(x) - t * x)}")

# (b) Hard limits: firms 1 and 2 play the VE of the game with firm 3 fixed,
#     facing the remaining room at station 1 (station 2 stays slack).
room = K[0] - U[0, 2] * x3
A = np.block([[Qo, U[0, others][:, None]], [U[0, others][None, :], np.zeros((1, 1))]])
s = np.linalg.solve(A, np.r_[b[others] - Q[others, 2] * x3, room])
x = np.r_[s[:2], x3]
print(f"Hard limits, firm 3 produces {x3:.2f}: x = {fmt(x)}, q = {fmt(U @ x)}, profits {fmt(profits(x))}"
      f"  (firm 3 at the VE: {profits(xv)[2]:.2f})")
