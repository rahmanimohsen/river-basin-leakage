"""run_all.py -- runs every script in order and prints all numbers reported in the paper."""
import runpy

for script in ("01_equilibrium_set.py", "02_uniform_tax.py", "03_penalty_leakage.py",
               "04_two_stations.py", "05_learning.py", "06_discussion.py", "07_figure.py", "08_sensitivity.py"):
    print("\n" + "=" * 78 + f"\n{script}\n" + "=" * 78)
    runpy.run_path(script, run_name="__main__")
