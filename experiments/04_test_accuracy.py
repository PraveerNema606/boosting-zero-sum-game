import numpy as np
from zsboost.data import load_digits_38
from zsboost.stumps import build_M
from zsboost.metrics import margins,accuracy
from zsboost.game import run_game

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)
n=M.shape[0]

T=1000
eta=np.sqrt(2*np.log(n)/T)
history,p_bar,q_final=run_game(M,eta,T)

print("eta",round(eta,4))
print("min margin",round(margins(M,p_bar).min(),4))
print("train acc",accuracy(Xtr,ytr,p_bar))
print("test acc",accuracy(Xte,yte,p_bar))
