Code for "Pollution Leakage and Equilibrium Selection in the River Basin Pollution Game"

* *The files have been Cleaned up, comment, and organized helping AI (Claude).* 
* *This README file is also built helping AI (Claude).* 


> Z. Mashreghi, M. Nasri, M. Rahmani, *Pollution Leakage and Equilibrium Selection under Shared Standards in the River Basin Pollution Game*, manuscript, 2026.



Every number, table and figure in the paper is reproduced by the scripts below.

## The model in brief

Three firms along a river choose outputs and compete à la Cournot. Their effluent is carried and decays downstream, and the authority sets maximum concentrations at two monitoring stations:

$$q_l(x)=\sum_j U_{lj}x_j\le K_l,\qquad U_{lj}=\delta_{jl}\,e_j ,$$

where $e_j$ is firm $j$'s emission rate and $\delta_{jl}$ is the decay-and-transportation coefficient from firm $j$ to station $l$. Because the standards restrict all firms jointly, the game has a whole set of generalized Nash equilibria (GNE). The paper asks which equilibrium each enforcement rule selects:

* a **uniform tax** per unit of pollution at the station's shadow price selects the variational equilibrium (VE);
* a **penalty on violations** at the same level selects the VE only if no firm causes **pollution leakage** at the binding stations: $a_j>\bar a$ for all $j$ with one binding station, or $z^\top U_BQ^{-1}>0$ for some weights $z\ge 0$ with several.

Data: Haurie and Krawczyk (1997), Krawczyk and Uryasev (2000).

## Files
## Files
| File | Paper section | What it computes |
|---|---|---|
| `model.py` | 2 | Data, profits, surplus, emissions, VE solver, taxed-game solver, exact vertex enumeration. Imported by all scripts. |
| `01_equilibrium_set.py` | 2–3 | Nash equilibrium without standards, VE, corners of the GNE set (Proposition 1), ranges of profits, surplus and emissions, **Table 1**. |
| `02_uniform_tax.py` | 4 | Proposition 2: the tax at $\lambda^*$ gives the VE; equivalent output-tax rates (1.867, 0.718, 2.369); after-tax profits. |
| `03_penalty_leakage.py` | 5.1 | Threshold $\bar a=1.463$, leakage of firm 2, overload-free equilibria at $\lambda_1^*$ (Proposition 3), smallest uniform penalty 0.5719, Remark, Rosen weights. |
| `04_two_stations.py` | 5.2 | Proposition 4 with $K_2=80$: rows of $UQ^{-1}$, admissible weights $z$, direct LP check that the VE is the only overload-free equilibrium, GNE ranges. |
| `05_learning.py` | 6 | Additive and multiplicative learning rules, eigenvalues and step limits, **Table 2**. |
| `06_discussion.py` | 7 | Cleaner technology (firm 2's emission rate) and overproduction under the tax and under hard limits. |
| `07_figure.py` | 3 | **Figure 1** (`eqset.pdf`, `eqset.png`), drawn exactly from the polygon corners. |
| `selection.py` | 5 | Exact global test of whether the penalty selects the VE (linear programs over all patterns of binding stations and producing firms), and the conditions of Proposition 4. Used by `08_sensitivity.py`. |
| `08_sensitivity.py` | 5.3 | Sweep over the standards $(K_1,K_2)$ and **Figure 2** (`sensitivity.pdf`, `sensitivity.png`); random perturbations of the data and **Table 3**; agreement of the exact test with Proposition 4. |
| `run_all.py` | – | Runs all scripts in order. |





| File | Paper section | What it computes |
|---|---|---|
| `model.py` | 2 | Data, profits, surplus, emissions, VE solver, taxed-game solver, exact vertex enumeration. Imported by all scripts. |
| `01_equilibrium_set.py` | 2–3 | Nash equilibrium without standards, VE, corners of the GNE set (Proposition 1), ranges of profits, surplus and emissions, **Table 1**. |
| `02_uniform_tax.py` | 4 | Proposition 2: the tax at $\lambda^*$ gives the VE; equivalent output-tax rates (1.867, 0.718, 2.369); after-tax profits. |
| `03_penalty_leakage.py` | 5.1 | Threshold $\bar a=1.463$, leakage of firm 2, overload-free equilibria at $\lambda_1^*$ (Proposition 3), smallest uniform penalty 0.5719, Remark, Rosen weights. |
| `04_two_stations.py` | 5.2 | Proposition 4 with $K_2=80$: rows of $UQ^{-1}$, admissible weights $z$, direct LP check that the VE is the only overload-free equilibrium, GNE ranges. |
| `05_learning.py` | 6 | Additive and multiplicative learning rules, eigenvalues and step limits, **Table 2**. |
| `06_discussion.py` | 7 | Cleaner technology (firm 2's emission rate) and overproduction under the tax and under hard limits. |
| `07_figure.py` | 3 | **Figure 1** (`eqset.pdf`, `eqset.png`), drawn exactly from the polygon corners. |
| `run_all.py` | – | Runs all scripts in order. |

## How to run

Python 3.9 or later.

```bash
pip install -r requirements.txt
python run_all.py            # everything (about 10 seconds)
python 03_penalty_leakage.py # or any single script
```

The scripts can also be run in Google Colab: upload the files, then run `!pip install -r requirements.txt` and `!python run_all.py`.

## Methods

* **Equilibrium sets.** With the standard data the GNE set is the polygon $\{x\ge0:\ q_1(x)=100,\ Qx\le b\}$ and the overload-free set under a penalty adds $b-Qx\le\lambda_1 a$. Both are polytopes, so their corners are found exactly by vertex enumeration (`model.vertices`), with no sampling.
* **Ranges.** Emissions are linear, so their extremes are at corners. Profits are not concave in $x$; their extremes are taken at the corners and confirmed by a dense grid or random points of the polygon. Total surplus and joint profit are concave and are maximized by SLSQP started from every corner; their minima are at corners.
* **Smallest penalty and uniqueness checks** are linear programs (`scipy.optimize.linprog`, HiGHS).
* **Taxed game.** Its Nash equilibrium is the unique solution of a linear complementarity problem, solved by a short active-set loop (`model.taxed_equilibrium`).

## License

MIT (see `LICENSE`).

## Contact

Mohsen Rahmani, Department of Mathematics and Statistics, University of Winnipeg, Canada. (mohsen.rahmani@gmail.com)
