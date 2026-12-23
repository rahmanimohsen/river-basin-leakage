"""
07_figure.py -- Figure 1: the GNE set and the overload-free equilibria under the penalty.

Both sets are polygons on the face q_1 = 100 and are drawn exactly from their corners
(computed by vertex enumeration), in the plane of x_1 and x_3 (x_2 is fixed by q_1 = 100).
Writes eqset.pdf and eqset.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import U, K, Q, b, J, variational_equilibrium, vertices, lp

a = U[0]
xv, lv = variational_equilibrium()


def polygon(extra_A=None, extra_b=None):
    """Corners on q_1 = 100 of {x >= 0, Q x <= b, q_2 <= K_2} plus optional extra rows, ordered."""
    A_ub = np.r_[-np.eye(J), Q, [U[1]]]
    b_ub = np.r_[np.zeros(J), b, K[1]]
    if extra_A is not None:
        A_ub, b_ub = np.r_[A_ub, extra_A], np.r_[b_ub, extra_b]
    V = vertices([a], [K[0]], A_ub, b_ub)[:, [0, 2]]
    c = V.mean(0)
    return V[np.argsort(np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]))]


gne = polygon()
pen = polygon(-Q, lv[0] * a - b)                     # b - Q x <= lambda_1* a

# smallest uniform penalty (see 03_penalty_leakage.py)
z = lp(np.r_[np.zeros(J), 1.0], A_ub=np.r_[np.c_[-Q, -a], np.c_[Q, np.zeros(J)]],
       b_ub=np.r_[-b, b], A_eq=[np.r_[a, 0.0]], b_eq=[K[0]])
x_min, s_min = z[:J], z[J]

plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.fill(gne[:, 0], gne[:, 1], color="#c9d9e8", ec="#1f4e79", lw=0.8,
        label="All equilibria (station 1 at its limit)")
ax.fill(pen[:, 0], pen[:, 1], color="#c0392b", ec="#c0392b", lw=1.2,
        label="Penalty at the VE tax:\noverload-free equilibria")
ax.plot(xv[0], xv[2], "o", ms=5, color="k", zorder=5)
ax.annotate("VE", (xv[0], xv[2]), xytext=(4, 4), textcoords="offset points")
ax.plot(x_min[0], x_min[2], "s", ms=4, color="#c0392b", zorder=5)
ax.annotate(f"smallest penalty {s_min:.3f}", (x_min[0], x_min[2]), xytext=(-6, -3),
            textcoords="offset points", fontsize=6.5, ha="right")
ax.plot(24.62, 0.40, "^", ms=5, color="#2e7d32", zorder=5)
ax.annotate("max joint profit", (24.62, 0.40), xytext=(-2, -9), textcoords="offset points",
            fontsize=6.5, ha="center")
ax.annotate("firm 1 alone", (K[0] / a[0], 0), xytext=(-4, 6), textcoords="offset points",
            fontsize=6.5, ha="center")
ax.annotate("firm 3 alone", (0, K[0] / a[2]), xytext=(5, -3), textcoords="offset points",
            fontsize=6.5)
ax.set_xlabel("Output of firm 1, $x_1$")
ax.set_ylabel("Output of firm 3, $x_3$")
ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.14), frameon=False)
ax.set_xlim(-1, 33)
ax.set_ylim(-2.5, 26)
fig.tight_layout()
fig.savefig("eqset.pdf")
fig.savefig("eqset.png", dpi=200)
print("Wrote eqset.pdf and eqset.png")
