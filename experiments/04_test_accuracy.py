from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from zsboost.metrics import margins,accuracy
from zsboost.game import run_game
from zsboost.lp import solve_lp

# Load the saved data: images and labels (train/test) and the game matrix M
Xtr=np.load("results/data/X_train.npy")
Xte=np.load("results/data/X_test.npy")
ytr=np.load("results/data/y_train.npy")
yte=np.load("results/data/y_test.npy")
M=np.load("results/data/M_train.npy")
n,m=M.shape   # n = 249 training images, m = 128 stumps

"""
TABLE: one row per vote p (a vote = weights on the 128 stumps)

Columns:
  vote        name of the vote
  min_margin  minimum training margin = min over the 249 training images of (Mp)_i
              (positive means every training image is classified correctly)
  train_acc   fraction of the 249 training images classified correctly
  test_acc    fraction of the 108 held-out test images classified correctly
  stumps      number of stumps with nonzero weight in the vote

Rows:
  best single stump   all weight on the stump that is right most often (baseline)
  uniform vote        equal weight 1/128 on every stump (baseline, margin 0)
  game T=...          final vote of the repeated game after T rounds
  LP-optimal vote     exact best vote from the one-shot LP (its min_margin is gamma*)
"""
rows=[]
def add(name,p):
    # adds one row: name, min training margin, train accuracy, test accuracy, number of stumps used
    rows.append((name,margins(M,p).min(),accuracy(Xtr,ytr,p),accuracy(Xte,yte,p),int((p>1e-9).sum())))

# Baseline 1: all weight on the stump that is correct on the most training images
best=int(np.argmax((M==1).mean(axis=0)))
b=np.zeros(m)
b[best]=1
add("best single stump",b)
# Baseline 2: equal weight on every stump
add("uniform vote",np.ones(m)/m)

# One-shot LP: gamma is the best worst-case margin (gamma*), p_lp the best vote
gamma,p_lp,q_lp=solve_lp(M)

# Play a fresh game for each number of rounds T, with eta = sqrt(2 ln n / T) (Theorem 4)
# and keep three numbers of its final vote for the plot
Ts=[10,20,50,100,200,500,1000,2000,5000]
mms=[]   # minimum training margin
trs=[]   # training accuracy
tes=[]   # test accuracy
for T in Ts:
    eta=np.sqrt(2*np.log(n)/T)
    history,p_bar,q_final=run_game(M,eta,T)
    mms.append(margins(M,p_bar).min())
    trs.append(accuracy(Xtr,ytr,p_bar))
    tes.append(accuracy(Xte,yte,p_bar))
    if T in (10,100,1000,5000):
        add("game T=%d"%T,p_bar)   # only these four T get a table row
add("LP-optimal vote",p_lp)

# Turn the rows into aligned text, print it, and save it in results/figures
lines=["%-20s %10s %9s %9s %7s"%("vote","min_margin","train_acc","test_acc","stumps")]
for r in rows:
    lines.append("%-20s %10.4f %9.4f %9.4f %7d"%r)
print("\n".join(lines))
figdir=Path("results/figures")
figdir.mkdir(parents=True,exist_ok=True)
(figdir/"accuracy_table.txt").write_text("\n".join(lines)+"\n")

"""
PLOT: two panels side by side, saved as results/figures/accuracy_vs_rounds.png
x-axis of both: number of rounds T (log scale)

Left panel:  minimum training margin of the game's final vote
             red dashed line = LP optimum gamma* (the best any vote can do)
             gray line = 0 (above it, every training image is classified correctly)
Right panel: training accuracy and test accuracy of the game's final vote
             (the test set has 108 images, so one image is about 0.009)
"""
fig,ax=plt.subplots(1,2,figsize=(10,4))
ax[0].plot(Ts,mms,marker="o",label="repeated game")
ax[0].axhline(gamma,color="tab:red",linestyle="--",label="LP optimum")
ax[0].axhline(0,color="gray",lw=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel("Rounds T")
ax[0].set_ylabel("Minimum training margin")
ax[0].legend()
ax[1].plot(Ts,trs,marker="o",label="train")
ax[1].plot(Ts,tes,marker="o",label="test")
ax[1].set_xscale("log")
ax[1].set_xlabel("Rounds T")
ax[1].set_ylabel("Accuracy")
ax[1].legend()
plt.tight_layout()
out=figdir/"accuracy_vs_rounds.png"
plt.savefig(out,dpi=150)
print("saved",out)
print("saved",figdir/"accuracy_table.txt")
