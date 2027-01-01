Code and results for the numerical section.
Requirements: Python 3, numpy, scipy, pandas, jinja2; Mosek (with your own licence) for the SDP runs.
Scripts are in code/. Copy results/*.csv next to them if a script needs earlier results.

Paper item                         script                              result file(s)
Small validation                   validate.py 2.5                     validation_*.csv / .json
Targeted tests T1-T6               targeted.py                         targeted.csv (*)
Large instances                    experiments.py 100,500,1000,2000 3  results_instances.csv, results_candidates.csv
Running time by stage              scaling.py 100,500,1000,2000        scaling.csv
Secular poles vs QZ                speedup_check.py                    speedup_check.csv (*)
Eigenvalue vs grid vs SLSQP        compare_table.py 100,500,1000       compare_table.csv
Eigenvalue vs grid, small tests    eig_check.py targeted|validate 2.5  eig_check_*.csv (disagreements only; empty = none)
Other solvers, 35 instances        solver_comparison.py                solver_comparison.csv
SDP, 35 instances                  mosek_soc35.py                      mosek_soc35.csv
SDP times vs eigenvalue, n<=1000   mosek_vs_eig.py                     mosek_vs_eig.csv
Recovery of x from the SDP         mosek_x.py                          mosek_x.csv, mosek_x.log
SDP, single instance n=2000        mosek_2000.py                       mosek_2000.csv

(*)  produced on a different machine from the timing runs.
MOSEK version 11.2.12.  Use your own licence file; never add mosek.lic to this package.
Set MOSEKLM_LICENSE_FILE to its path, and run mosek_vs_eig.py with results/compare_table.csv beside it.
