from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from zsboost.data import load_digits_38
from zsboost.stumps import build_M
from zsboost.metrics import margins,accuracy
from zsboost.game import run_game
try:
    from zsboost.lp import solve_lp
except ImportError:
    solve_lp=None

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)
n,m=M.shape

rows=[]
def add(name,p):
    rows.append((name,margins(M,p).min(),accuracy(Xtr,ytr,p),accuracy(Xte,yte,p),int((p>0).sum())))

best=int(np.argmax((M==1).mean(axis=0)))
b=np.zeros(m)
b[best]=1
add("best single stump",b)
add("uniform vote",np.ones(m)/m)

Ts=[10,20,50,100,200,500,1000,2000,5000]
mms=[]
trs=[]
tes=[]
for T in Ts:
    eta=np.sqrt(2*np.log(n)/T)
    history,p_bar,q_final=run_game(M,eta,T)
    mms.append(margins(M,p_bar).min())
    trs.append(accuracy(Xtr,ytr,p_bar))
    tes.append(accuracy(Xte,yte,p_bar))
    if T in (10,100,1000,5000):
        add("game T=%d"%T,p_bar)

if solve_lp is not None:
    gamma,p_lp,q_lp=solve_lp(M)
    add("LP-optimal vote",np.asarray(p_lp))

lines=["%-20s %10s %9s %9s %7s"%("vote","min_margin","train_acc","test_acc","stumps")]
for r in rows:
    lines.append("%-20s %10.4f %9.4f %9.4f %7d"%r)
print("\n".join(lines))
Path("results").mkdir(exist_ok=True)
Path("results/accuracy_table.txt").write_text("\n".join(lines)+"\n")

fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].plot(Ts,mms,marker="o")
ax[0].axhline(0,color="gray",lw=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel("Rounds T")
ax[0].set_ylabel("Minimum training margin")
ax[1].plot(Ts,trs,marker="o",label="train")
ax[1].plot(Ts,tes,marker="o",label="test")
ax[1].set_xscale("log")
ax[1].set_xlabel("Rounds T")
ax[1].set_ylabel("Accuracy")
ax[1].legend()
plt.tight_layout()
out=Path("results/figures/accuracy_vs_rounds.png")
out.parent.mkdir(parents=True,exist_ok=True)
plt.savefig(out,dpi=150)
print("saved",out)
