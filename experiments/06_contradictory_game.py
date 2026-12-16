# Experiment 6: the contradiction experiment (Theorem 6).
# Take one training image and add a copy of it with the OPPOSITE label.
# The new row of M is minus the old row, so every stump is right on one copy and wrong on the other.
# Prediction: the margins of the pair always add up to 0, so the best minimum margin is at most 0,
# and since every stump has its twin in the pool (Theorem 3) the LP value is exactly 0.
# This script checks that, plays the repeated game on the clean and on the contradictory matrix,
# and shows where the tester's weight q goes.
# Run from the repo root:  PYTHONPATH=src python experiments/06_contradictory_game.py
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from zsboost.metrics import accuracy
from zsboost.game import run_game
from zsboost.lp import solve_lp

# Load the saved data: the clean game matrix and the test images
Xte=np.load("results/data/X_test.npy")
yte=np.load("results/data/y_test.npy")
M=np.load("results/data/M_train.npy")
n,m=M.shape   # n = 249 training images, m = 128 stumps

# Contradictory matrix: add the row of image k with its sign flipped (= same image, opposite label)
k=0
Mc=np.vstack([M,-M[k]])
nc=Mc.shape[0]   # 250 rows; row k and row nc-1 are the contradictory pair

# One-shot LP value of both matrices
gamma,_,_=solve_lp(M)
gamma_c,_,_=solve_lp(Mc)
assert abs(gamma_c)<1e-7   # Theorem 6: the LP value of the contradictory matrix is exactly 0

# Play the repeated game on both, with eta = sqrt(2 ln n / T) from Theorem 4
T=1000
eta=np.sqrt(2*np.log(n)/T)
eta_c=np.sqrt(2*np.log(nc)/T)
hist,p,q=run_game(M,eta,T)
hist_c,p_c,q_c=run_game(Mc,eta_c,T)

# How much weight did the tester put on the pair? (uniform would be 2/250 = 0.008)
pair=q_c[k]+q_c[-1]
top=np.sort(q_c)[::-1][:5]

lines=[]
lines.append("LP value, clean matrix           : %.4f"%gamma)
lines.append("LP value, contradictory matrix   : %.4f"%(round(gamma_c,4)+0.0))
lines.append("game min margin after T=%d, clean: %.4f  (gap to LP %.4f)"%(T,hist[-1],gamma-hist[-1]))
lines.append("game min margin after T=%d, contr: %.4f  (gap to LP %.4f)"%(T,hist_c[-1],round(gamma_c-hist_c[-1],4)+0.0))
lines.append("Theorem 4 bound on the gap       : %.4f"%np.sqrt(2*np.log(nc)/T))
lines.append("test accuracy, clean vote        : %.4f"%accuracy(Xte,yte,p))
lines.append("test accuracy, contradictory vote: %.4f"%accuracy(Xte,yte,p_c))
lines.append("weight q on the contradictory pair: %.4f  (uniform would be %.4f)"%(pair,2/nc))
lines.append("five largest weights in q (contr) : "+" ".join("%.4f"%v for v in top))
lines.append("largest weight in q (clean)       : %.4f"%q.max())
print("\n".join(lines))
figdir=Path("results/figures")
figdir.mkdir(parents=True,exist_ok=True)
(figdir/"contradictory_game_summary.txt").write_text("\n".join(lines)+"\n")

"""
PLOT: two panels side by side, saved as results/figures/contradictory_game.png

Left panel:  minimum training margin after each round, clean data (blue) vs contradictory data (orange)
             dashed lines = the two LP values: gamma* (clean) and 0 (contradictory)
Right panel: the tester's final weight q on each of the 250 images of the contradictory matrix
             red bars = the contradictory pair, blue bars = all the other images
"""
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(np.arange(1,T+1),hist,label="clean")
ax[0].plot(np.arange(1,T+1),hist_c,label="contradictory")
ax[0].axhline(gamma,color="tab:blue",linestyle="--",lw=1,label="LP optimum, clean")
ax[0].axhline(gamma_c,color="tab:orange",linestyle="--",lw=1,label="LP optimum, contradictory (0)")
ax[0].set_xlabel("Round")
ax[0].set_ylabel("Minimum training margin")
ax[0].legend()
colors=["tab:blue"]*nc
colors[k]="tab:red"
colors[-1]="tab:red"
ax[1].bar(np.arange(nc),q_c,color=colors)
ax[1].set_xlabel("Training image (row of the contradictory matrix)")
ax[1].set_ylabel("Final weight q")
plt.tight_layout()
out=figdir/"contradictory_game.png"
plt.savefig(out,dpi=150)
print("saved",out)
print("saved",figdir/"contradictory_game_summary.txt")
