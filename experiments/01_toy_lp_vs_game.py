# Toy check on the 3x3 matrix with -1 on the diagonal.
# Solves it exactly with the LP and also by playing the repeated game for 3 rounds,
# then prints how far the game's margin is from the exact value gamma* = 1/3.
# Run from the repo root:  PYTHONPATH=src python experiments/01_toy_lp_vs_game.py
import numpy as np
from zsboost.lp import solve_lp
from zsboost.game import run_game

M=np.array([[-1,1,1],[1,-1,1],[1,1,-1]])

gamma,p,q=solve_lp(M)
print("LP value gamma* =",gamma)
print("LP vote p* =",p)
print("LP tester weights q* =",q)

history,p_bar,_=run_game(M,eta=0.5,T=3)
print("Game margin after each round:",history)
print("Game vote:",p_bar)
print("Gap to LP value after the last round:",gamma-history[-1])
