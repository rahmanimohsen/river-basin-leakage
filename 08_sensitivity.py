"""
08_sensitivity.py -- Section 5.3: sensitivity of selection by the penalty.

Part A. Standards. For a grid of standards (K_1, K_2) we compute the VE, its binding
        stations, and whether the penalty at the VE levels selects the VE (exact LP test in
        selection.py). Prints the sweep over K_2 with K_1 = 100 and draws the regime map
        sensitivity.pdf / sensitivity.png.

Part B. Data. Each transport coefficient delta_jl, emission rate e_j and cost coefficient
        c1_j, c2_j is multiplied by an independent factor drawn uniformly from [1-w, 1+w]
        (demand and standards fixed). For each w we report how often the penalty fails to
        select the VE, by binding pattern. Firms may produce nothing at the VE.
        The exact LP test is compared with Proposition 4 on the producing firms:
        part (i) (z >= 0) must never claim selection wrongly, and part (ii) (z of any sign)
        is reported for agreement with the exact global test.

Runtime: about 5 minutes on two cores (N_DRAWS = 5000 per width).
"""
import numpy as np
from multiprocessing import Pool
import model as M
from selection import selects, analytic_condition

N_DRAWS = 5000
WIDTHS = (0.1, 0.2, 0.3, 0.5)
SEED = 2026


def classify(Um, Qm, bm, Kv):
    """
    Return (binding stations, all firms produce?, selected? (exact LP test),
            Prop. 4(i) holds?, Prop. 4(ii) holds?), conditions taken on the producing firms.
    """
    x, lam = M.variational_equilibrium(Kv, Um, Qm, bm)
    B = [int(l) for l in np.where(lam > 1e-9)[0]]
    if not B:
        return B, None, None, None, None                  # standards not binding: nothing to select
    sel = selects(Um, Qm, bm, Kv, x, lam)
    allprod = bool((x > 1e-7).all())
    c1 = analytic_condition(Um, Qm, x, B, sign_free=False) > 1e-9
    c2 = analytic_condition(Um, Qm, x, B, sign_free=True) > 1e-9
    return B, allprod, sel, c1, c2


# ----------------------------------------------------------------------------
# Part A: standards
# ----------------------------------------------------------------------------
def part_a():
    print("Part A: K_1 = 100, varying K_2")
    print(f"{'K2':>6} {'binding':>9} {'lambda*':>18} {'x*':>24}  penalty")
    for K2 in (120, 100, 90, 82, 81.5, 81.0, 80, 78, 77.7, 77.5, 75, 70, 60, 50):
        Kv = np.array([100.0, K2])
        x, lam = M.variational_equilibrium(Kv)
        B, allprod, sel, _, _ = classify(M.U, M.Q, M.b, Kv)
        print(f"{K2:6.1f} {str([l + 1 for l in B]):>9} {M.fmt(lam, 3):>18} {M.fmt(x):>24}  "
              f"{'selects' if sel else 'fails'}")
    xv, _ = M.variational_equilibrium()
    print(f"Station 2 starts to bind at K_2 = q_2(VE) = {M.U[1] @ xv:.2f}")
    # exact switch from both binding to station 2 only: lambda_1 = 0 where station 2 alone binds
    # and q_1 = 100; found by bisection on K_2.
    lo, hi = 70.0, 81.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, lam = M.variational_equilibrium(np.array([100.0, mid]))
        lo, hi = (mid, hi) if lam[0] <= 1e-12 else (lo, mid)
    print(f"Station 1 stops binding at K_2 = {hi:.2f}")

    # Regime map over (K_1, K_2)
    g = np.arange(50, 150.01, 2.5)
    code = np.zeros((len(g), len(g)))               # 0 none, 1 st1 fails, 2 st1 selects, 3 both, 4 st2
    sel_map = np.zeros_like(code)
    prod = np.zeros_like(code)                       # 1 if all firms produce at the VE
    for i, K2 in enumerate(g):
        for j, K1 in enumerate(g):
            B, allprod, sel, _, _ = classify(M.U, M.Q, M.b, np.array([K1, K2]))
            code[i, j] = {(): 0, (0,): 1, (0, 1): 3, (1,): 4}[tuple(B)]
            sel_map[i, j] = np.nan if sel is None else float(sel)
            prod[i, j] = np.nan if allprod is None else float(allprod)
    for name, c in (("station 1 only", 1), ("both stations", 3), ("station 2 only", 4)):
        for pname, pv in (("all firms produce", 1), ("some firm idle", 0)):
            m = (code == c) & (prod == pv)
            if m.sum():
                print(f"  map: {name:15s} {pname:18s} {m.sum():5d} grid points, penalty selects in "
                      f"{np.nansum(sel_map[m]) / m.sum():.0%}")
    # K_1 below which firm 3 stops producing (K_2 slack)
    lo, hi = 50.0, 100.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x, _ = M.variational_equilibrium(np.array([mid, 150.0]))
        lo, hi = (mid, hi) if x[2] <= 1e-12 else (lo, mid)
    print(f"  with station 2 slack, firm 3 produces at the VE iff K_1 > {hi:.2f}")
    a = M.U[0]
    P = [0, 1]
    abarP = M.d2 * np.sum(a[P] / M.k[P]) / (1 + M.d2 * np.sum(1 / M.k[P]))
    print(f"  threshold over firms 1 and 2 only: abar = {abarP:.3f} < a_2 = {a[1]:.3f} -> no leakage")
    return g, code, sel_map


def draw_map(g, code, sel_map):
    """
    Regime map. Regions are computed on a fine grid from the VE alone (binding stations and
    producing firms); the coarse-grid LP results of part_a() confirm that the penalty fails
    exactly in the region 'station 1 alone, all firms produce'.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    f = np.arange(50, 150.01, 0.5)
    reg = np.zeros((len(f), len(f)))
    for i, K2 in enumerate(f):
        for j, K1 in enumerate(f):
            x, lam = M.variational_equilibrium(np.array([K1, K2]))
            B = tuple(int(l) for l in np.where(lam > 1e-9)[0])
            if B == (0,):
                reg[i, j] = 0 if (x > 1e-7).all() else 1   # 0: fails, 1: st.1 alone, firm idle
            else:
                reg[i, j] = 2 if B == (0, 1) else 3        # 2: both bind, 3: station 2 alone
    # consistency with the exact LP results on the coarse grid
    for i, K2 in enumerate(g):
        for j, K1 in enumerate(g):
            ii, jj = np.argmin(abs(f - K2)), np.argmin(abs(f - K1))
            assert (reg[ii, jj] == 0) == (sel_map[i, j] == 0), (K1, K2)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    cmap = ListedColormap(["#e6a19a", "#d6e4f0", "#7fa7cf", "#b9d3e8"])
    ext = [f[0] - 0.25, f[-1] + 0.25, f[0] - 0.25, f[-1] + 0.25]
    ax.imshow(reg, origin="lower", extent=ext, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto",
              interpolation="nearest")
    ax.contour(f, f, reg, levels=[0.5, 1.5, 2.5], colors="k", linewidths=0.5)
    ax.plot(100, 100, "ko", ms=3.5)
    ax.annotate("standard data", (100, 100), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.plot(100, 80, "ks", ms=3.5)
    ax.annotate("$K_2=80$", (100, 80), xytext=(-30, -9), textcoords="offset points", fontsize=6.5)
    ax.text(122, 132, "station 1 binds,\nall firms produce:\npenalty fails", ha="center",
            va="center", fontsize=6.5)
    ax.text(67, 132, "station 1 binds,\nfirm 3 idle:\nselects", ha="center", va="center",
            fontsize=6.5)
    ax.text(127, 72, "station 2 binds\n(alone or with\nstation 1):\nselects", ha="center",
            va="center", fontsize=6.5)
    ax.set_xlabel("Standard at station 1, $K_1$")
    ax.set_ylabel("Standard at station 2, $K_2$")
    fig.tight_layout()
    fig.savefig("sensitivity.pdf")
    fig.savefig("sensitivity.png", dpi=200)
    print("  wrote sensitivity.pdf and sensitivity.png")


# ----------------------------------------------------------------------------
# Part B: random perturbations of the data
# ----------------------------------------------------------------------------
def one_draw(args):
    w, seed = args
    rng = np.random.default_rng(seed)
    f = lambda v: v * rng.uniform(1 - w, 1 + w, np.shape(v))
    delta, e, c1, c2 = f(M.delta), f(M.e), f(M.c1), f(M.c2)
    Um = M.pollution_matrix(e, delta)
    k = 2 * c2 + M.d2
    Qm = np.diag(k) + M.d2 * np.ones((M.J, M.J))
    bm = M.d1 - c1
    return classify(Um, Qm, bm, M.K)


def part_b():
    print("\nPart B: random perturbations of delta, e, c1, c2 (uniform factors in [1-w, 1+w])")
    print(f"{'w':>5} {'binding':>8} {'st.1 only':>14} {'both':>14} {'st.2 only':>14} "
          f"{'all':>8} {'zero-output':>12} {'LP=4(ii)':>12} {'4(i)miss':>7} {'4(i)err':>6}")
    rows = []
    with Pool() as pool:
        for iw, w in enumerate(WIDTHS):
            res = pool.map(one_draw, [(w, SEED + 100000 * iw + n) for n in range(N_DRAWS)])
            res = [r for r in res if r[0]]                       # standards binding
            def stat(Bset):
                sub = [r for r in res if tuple(r[0]) == Bset]
                fail = sum(not r[2] for r in sub)
                return len(sub), fail
            n1, f1 = stat((0,))
            n12, f12 = stat((0, 1))
            n2, f2 = stat((1,))
            nall = len(res)
            fall = f1 + f12 + f2
            zero = sum(not r[1] for r in res)
            agree = sum(r[2] == r[4] for r in res)                # exact test vs Prop. 4(ii)
            missed = sum(r[2] and not r[3] for r in res)          # selected although 4(i) fails
            wrong = sum((not r[2]) and r[3] for r in res)         # 4(i) holds but not selected (must be 0)
            pct = lambda f, n: f"{f / n:6.1%} of {n:<5d}" if n else f"{'-':>14}"
            print(f"{w:5.0%} {nall:8d} {pct(f1, n1):>14} {pct(f12, n12):>14} {pct(f2, n2):>14} "
                  f"{fall / nall:8.1%} {zero:12d} {agree}/{nall:<6d} {missed:7d} {wrong:6d}")
            rows.append((w, nall, n1, f1, n12, f12, n2, f2, fall, zero, agree, missed, wrong))
    print("(st.1 only / both / st.2 only / all: share of instances in which the penalty FAILS;")
    print(" LP=4(ii): exact test agrees with Proposition 4(ii) on the producing firms;")
    print(" 4(i)miss: selected although 4(i) fails; 4(i)err: 4(i) holds but not selected, must be 0)")
    return rows


if __name__ == "__main__":
    g, code, sel_map = part_a()
    draw_map(g, code, sel_map)
    part_b()
