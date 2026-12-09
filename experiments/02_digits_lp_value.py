import numpy as np
from zsboost.lp import solve_lp

M=np.load("results/data/M_train.npy")
gamma,p,q=solve_lp(M)
print("Matrix shape:",M.shape)
print("LP value gamma* =",gamma)
print("Stumps with nonzero weight:",(p>1e-9).sum())
print("Examples with nonzero weight:",(q>1e-9).sum())
