# SOCCQP: quadratic optimization with one second-order cone constraint

Python code and result files for the numerical section of the paper.

The computational experiments were run on [Deepnote](https://deepnote.com) (one thread).

## Requirements

Python 3 with numpy, scipy, pandas and jinja2. The SDP runs also need MOSEK 11.2.12 and your own licence;
set `MOSEKLM_LICENSE_FILE` to its path. Never add the licence file to this repository.

Run the scripts from `code/`. Copy `results/*.csv` there first if a script needs earlier results.

## Scripts and results

| Paper item | Script | Result file(s) |
|---|---|---|
| Small validation | `validate.py 2.5` | `validation_*` |
| Targeted tests T1-T6 | `targeted.py` | `targeted.csv` |
| Large instances | `experiments.py 100,500,1000,2000 3` | `results_instances.csv`, `results_candidates.csv` |
| Running time by stage | `scaling.py 100,500,1000,2000` | `scaling.csv` |
| Secular poles vs QZ | `speedup_check.py` | `speedup_check.csv` |
| Eigenvalue vs grid vs SLSQP | `compare_table.py 100,500,1000` | `compare_table.csv` |
| Eigenvalue vs grid, small tests | `eig_check.py targeted`, `eig_check.py validate 2.5` | `eig_check_*.csv` (disagreements; empty means none) |
| Other solvers, 35 instances | `solver_comparison.py` | `solver_comparison.csv` |
| SDP, 35 instances | `mosek_soc35.py` | `mosek_soc35.csv` |
| SDP times, up to n=1000 | `mosek_vs_eig.py` | `mosek_vs_eig.csv` |
| Recovering x from the SDP | `mosek_x.py` | `mosek_x.csv`, `mosek_x.log` |
| SDP, one instance with n=2000 | `mosek_2000.py` | `mosek_2000.csv` |
