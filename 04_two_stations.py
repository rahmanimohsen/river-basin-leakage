"""
04_two_stations.py -- Section 5.2: several binding stations (Proposition 4).

Proposition 4 (weights z in R^|B|, one per binding station, R = U_B Q^{-1}):
  (i)  if some z >= 0 satisfies z^T R > 0, the penalty at the VE levels selects the VE;
  (ii) the VE is the only overload-free equilibrium near x* iff some z of any sign has z^T R > 0.
Here we check (i) with K_2 = 80 and confirm selection directly by linear programming.

Reproduces
  * the rows of U Q^{-1}: (59.55, -1.94, 88.72) and (41.42, 4.67, 58.79);
  * K_2 = 80: both stations bind, VE x* = (21.01, 14.40, 3.32), lambda* = (0.388, 0.271);
  * the admissible weights: z_2 > 0.415 z_1, i.e. z_1 < 0.707 when z_1 + z_2 = 1;
  * a direct check by linear programming that the VE is the only overload-free equilibrium;
  * the GNE set with K_2 = 80 is as wide as before (profits up to 70.3, 30.9, 57.3;
    total surplus 60.3 - 89.9).
"""
import numpy as np
from scipy.optimize import minimize
from model import (U, Q, Qinv, b, J, profits, total_surplus, variational_equilibrium,
                   vertices, lp, fmt)

R = U @ Qinv
print("Rows of U Q^-1 (pollution reduction at each station when a firm's cost rises by 1):")
for l in range(2):
    print(f"  station {l+1}:", fmt(R[l]))

K80 = np.array([100.0, 80.0])
xv, lv = variational_equilibrium(K80)
B = np.where(lv > 1e-9)[0]
print(f"\nK_2 = 80: VE x* = {fmt(xv)}, lambda* = {fmt(lv, 3)}, q = {fmt(U @ xv)}, "
      f"binding stations B = {[int(l) + 1 for l in B]}")

# --- Admissible weights z ----------------------------------------------------
# z^T R > 0 is one inequality per firm; only firm 2 (negative entry at station 1) restricts z.
ratio = -R[0, 1] / R[1, 1]
print(f"Admissible z: z_2 > {ratio:.3f} z_1  (normalized z_1 + z_2 = 1: z_1 < {1 / (1 + ratio):.3f})")
for z in ([1, 0], [0, 1], [0.5, 0.5], [0.7, 0.3], [0.75, 0.25]):
    w = np.array(z) @ R[B]
    print(f"  z = {fmt(z)}: z^T U_B Q^-1 = {fmt(w)}  ->", "satisfies" if (w > 0).all() else "fails")

# Best margin by LP: maximize s subject to z^T R_B >= s, z >= 0, sum z = 1.
nB = len(B)
sol = lp(np.r_[np.zeros(nB), -1.0], A_ub=np.c_[-R[B].T, np.ones(J)], b_ub=np.zeros(J),
         A_eq=[np.r_[np.ones(nB), 0.0]], b_eq=[1.0])
print(f"  LP: best margin {sol[-1]:.3f} > 0 at z = {fmt(sol[:nB], 3)} -> condition holds")

# --- Direct check: all overload-free equilibria at lambda* --------------------
# An overload-free equilibrium has b - Q x = sum_l M_l * U[l] (per firm) with 0 <= M_jl <= lambda_l
# and M_jl = 0 at slack stations. Because U > 0, the attainable values of (b - Q x)_j are the
# interval [0, sum_{l binding} lambda_l U[l, j]]. We check each pattern of binding stations.
print("\nOverload-free equilibria at lambda* (range of each output, by binding pattern):")
for S in ([0, 1], [0], [1]):
    cap = U[S].T @ lv[S]
    other = [l for l in range(2) if l not in S]
    A_ub = np.r_[Q, -Q] if not other else np.r_[Q, -Q, U[other]]
    b_ub = np.r_[b, cap - b] if not other else np.r_[b, cap - b, K80[other] - 1e-6]
    rng = []
    for j in range(J):
        lo = lp(np.eye(J)[j], A_ub=A_ub, b_ub=b_ub, A_eq=U[S], b_eq=K80[S])
        hi = lp(-np.eye(J)[j], A_ub=A_ub, b_ub=b_ub, A_eq=U[S], b_eq=K80[S])
        rng.append(None if lo is None else (lo[j], hi[j]))
    name = "+".join(f"station {l+1}" for l in S) + " binding"
    if rng[0] is None:
        print(f"  {name}: none")
    else:
        print(f"  {name}: " + ", ".join(f"x{j+1} in [{r[0]:.4f}, {r[1]:.4f}]" for j, r in enumerate(rng)))

# --- The GNE set with K_2 = 80 is still wide ---------------------------------
# GNE: feasible, some station binds, Q x <= b. Union of two faces (q_1 = 100, q_2 = 80).
pts, faces = [], []
for l in range(2):
    o = 1 - l
    A_ub = np.r_[-np.eye(J), Q, [U[o]]]
    b_ub = np.r_[np.zeros(J), b, K80[o]]
    V = vertices([U[l]], [K80[l]], A_ub, b_ub)
    if len(V):
        pts.append(V)
        faces.append((l, A_ub, b_ub, V))
V = np.vstack(pts)
P = np.array([profits(x) for x in V])
best = -np.inf
for l, A_ub, b_ub, Vf in faces:                       # concave max of surplus on each face
    cons = [{"type": "eq", "fun": lambda x, l=l: U[l] @ x - K80[l]},
            {"type": "ineq", "fun": lambda x, A=A_ub, c=b_ub: c - A @ x}]
    for x0 in Vf:
        r = minimize(lambda x: -total_surplus(x), x0, constraints=cons, method="SLSQP",
                     options={"ftol": 1e-12})
        if r.success:
            best = max(best, -r.fun)
print("\nGNE set with K_2 = 80: profit maxima", fmt(P.max(0), 1),
      f"; total surplus {min(total_surplus(x) for x in V):.1f} - {best:.1f}")
