# Solve the LP on the saved digits matrix (3 vs 8) and print the optimal value gamma*.
# Also prints how many stumps and how many examples get nonzero weight,
# which shows the optimal vote and the hardest examples are sparse.
# Run from the repo root:  PYTHONPATH=src python experiments/02_digits_lp_value.py
import numpy as np
from zsboost.lp import solve_lp

M=np.load("results/data/M_train.npy")
gamma,p,q=solve_lp(M)
print("Matrix shape:",M.shape)
print("LP value gamma* =",gamma)
print("Stumps with nonzero weight:",(p>1e-9).sum())
print("Examples with nonzero weight:",(q>1e-9).sum())
