# For drawing the convergence plot
from pathlib import Path
import matplotlib.pyplot as plt

# For solving the L.P using botbh game and one shot way
import numpy as np
from zsboost.game import run_game
from zsboost.lp import solve_lp

# Solving the L.P using game and one shot way using run_game and solve_lp functions
M = np.load("results/data/M_train.npy")
T = 1000
eta = np.sqrt(2 * np.log(M.shape[0]) / T)
history, p_bar, _ = run_game(M, eta, T)
np.save("results/data/p_game_1000.npy", p_bar)
np.testing.assert_allclose(history[-1], (M @ p_bar).min())
print(f"Learning rate: {eta:.4f}")
print(f"Final minimum training margin: {history[-1]:.4f}")

"""
PLOT: repeated game vs LP optimum on the digits matrix

x-axis: round number t = 1, ..., T
y-axis: minimum training margin of the vote after t rounds, i.e. min S / t
        (this is history, the margin_history list returned by run_game)
red dashed line: the LP optimum gamma*, the best worst-case margin any vote can reach

How to read it:
- the curve starts far below the line (margin -1 in the first rounds),
  rises, and becomes positive once the vote classifies every training image correctly
- it approaches the line from below and never crosses it, since no vote can beat gamma*
- the gap between the curve and the line shows how close the game is to the exact LP answer
"""
gamma_star,_,_=solve_lp(M)
plt.plot(np.arange(1, T + 1), history, label="Repeated game")
plt.xlabel("Round")
plt.ylabel("Minimum training margin")
plt.axhline(gamma_star, color="tab:red", linestyle="--", label="LP optimum")
plt.legend()
plt.tight_layout()
output = Path("results/figures/digits_convergence.png")
output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output, dpi=150)
print(f"Saved plot to {output}")
print(f"Gap to LP optimum: {gamma_star - history[-1]:.6f}")
