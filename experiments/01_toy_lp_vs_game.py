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
