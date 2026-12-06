import numpy as np
from zsboost.data import load_digits_38
from zsboost.stumps import build_M
from zsboost.metrics import margins,accuracy
from zsboost.game import run_game

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)
n=M.shape[0]

print("T eta min_margin train_acc test_acc stumps_used")
for T in [10,100,1000,10000]:
    eta=np.sqrt(2*np.log(n)/T)
    history,p_bar,q_final=run_game(M,eta,T)
    mm=margins(M,p_bar).min()
    tr=accuracy(Xtr,ytr,p_bar)
    te=accuracy(Xte,yte,p_bar)
    print(T,round(eta,4),round(mm,4),round(tr,4),round(te,4),(p_bar>0).sum())
