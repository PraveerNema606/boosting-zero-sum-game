import numpy as np
from zsboost.lp import solve_lp

M = np.load("data/M_train.npy")

print("Matrix shape:", M.shape)

gamma, p, q = solve_lp(M)

print("Game value:", gamma)
print("p shape:", p.shape)
print("q shape:", q.shape)

print("Sum of p:", np.sum(p))
print("Sum of q:", np.sum(q))
