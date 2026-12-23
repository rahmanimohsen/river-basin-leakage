"""
05_learning.py -- Section 6: a regulator learns the taxes from measured concentrations.

Each round the regulator announces taxes tau^n, firms play the taxed game (unique
equilibrium x(tau^n)), the stations measure q(x), and the regulator updates

    additive       : tau_l <- max(0, tau_l + kappa * (q_l - K_l))
    multiplicative : tau_l <- tau_l * exp((q_l - K_l) / (gamma * K_l))

(the multiplicative rule has the form of the dual update of exponential augmented
Lagrangian methods, Torrealba et al. 2020, eq. (27)).

Near the VE, q(x(tau)) - K = -U_B Q^{-1} U_B^T (tau - lambda*), so the additive rule
converges locally iff kappa < 2 / rho, rho = largest eigenvalue of U_B Q^{-1} U_B^T.

Reproduces the eigenvalues (557.1; 821.8 and 2.92), the step limits and Table 2.
"""
import numpy as np
from model import U, Qinv, fmt, variational_equilibrium, taxed_equilibrium

MAX_ROUNDS = 20000
cases = {"K2=100": np.array([100.0, 100.0]), "K2=80": np.array([100.0, 80.0])}


def rounds(Kv, rule, par, tau0=(0.1, 0.1)):
    """Rounds until taxes are within 1e-4 of lambda* (and outputs within 1e-3 of the VE)."""
    xs, ls = variational_equilibrium(Kv)
    tau = np.array(tau0, float)
    for n in range(MAX_ROUNDS):
        x = taxed_equilibrium(U.T @ tau)          # firms' response to the announced taxes
        g = U @ x - Kv                            # measured excess concentration
        if np.abs(tau - ls).max() < 1e-4 and np.abs(x - xs).max() < 1e-3:
            return n
        if rule == "additive":
            tau = np.maximum(0.0, tau + par * g)
        else:
            tau = tau * np.exp(np.clip(g / (par * Kv), -50, 50))
    return None                                   # no convergence


for name, Kv in cases.items():
    xs, ls = variational_equilibrium(Kv)
    B = np.where(ls > 1e-9)[0]
    eig = np.linalg.eigvalsh(U[B] @ Qinv @ U[B].T)
    print(f"{name}: binding stations {[int(l) + 1 for l in B]}, eigenvalues of U_B Q^-1 U_B^T "
          f"{fmt(eig)}, step limit kappa < 2/rho = {2 / eig.max():.4f}")

print("\nTable 2: rounds to reach the VE taxes from tau = (0.1, 0.1) ('-' = no convergence)")
for rule, pars in (("additive", (0.0005, 0.001, 0.002, 0.003)),
                   ("multiplicative", (0.25, 0.5, 1, 2, 5))):
    print(f"  {rule:15s}" + "".join(f"{p:>9}" for p in pars))
    for name, Kv in cases.items():
        out = [rounds(Kv, rule, p) for p in pars]
        print(f"  {name:15s}" + "".join(f"{('-' if r is None else r):>9}" for r in out))
