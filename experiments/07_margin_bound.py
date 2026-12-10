# Compare the margin-based generalisation bound with the real test error.
# Plays the game for T=5000 rounds, takes theta = the minimum training margin of the vote,
# and prints: bound = (fraction of training margins <= theta) + sqrt(ln n * ln|H| / (n theta^2)).
# The bound is much larger than the actual test error, so it is valid but loose.
# Run from the repo root:  PYTHONPATH=src python experiments/07_margin_bound.py
import numpy as np
from zsboost.data import load_digits_38
from zsboost.stumps import build_M
from zsboost.metrics import margins,accuracy
from zsboost.game import run_game

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)
n,m=M.shape

T=5000
eta=np.sqrt(2*np.log(n)/T)
history,p_bar,q_final=run_game(M,eta,T)
mg=margins(M,p_bar)
theta=mg.min()

train_term=(mg<=theta+1e-12).mean()
complexity=np.sqrt(np.log(n)*np.log(m)/(n*theta**2))
test_err=1-accuracy(Xte,yte,p_bar)

print("n",n,"stumps",m,"theta",round(theta,4))
print("fraction of training margins <= theta:",round(train_term,4))
print("complexity term sqrt(ln n * ln|H| / (n*theta^2)):",round(complexity,2))
print("bound (constant 1) = train term + complexity:",round(train_term+complexity,2))
print("actual test error:",round(test_err,4))
