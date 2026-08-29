# ERM and Cross-Validation

This project studies learning a union of intervals over a synthetic one-dimensional distribution. `erm_experiments.py` implements data sampling, repeated empirical-versus-true-risk experiments, model-complexity comparisons, an analytical true-error calculation, and an 80/20 holdout procedure for selecting the number of intervals.

`intervals.py` is a course-provided dynamic-programming utility used to find the minimum-error interval union. It is included only because the experiment driver depends on it and is not claimed as original work.
