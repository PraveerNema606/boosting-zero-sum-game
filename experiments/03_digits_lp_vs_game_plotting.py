from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from zsboost.game import run_game

M = np.load("results/data/M_train.npy")
T = 1000
eta = np.sqrt(2 * np.log(M.shape[0]) / T)

history, p_bar, _ = run_game(M, eta, T)
np.save("results/data/p_game_1000.npy", p_bar)
np.testing.assert_allclose(history[-1], (M @ p_bar).min())

print(f"Learning rate: {eta:.4f}")
print(f"Final minimum training margin: {history[-1]:.4f}")

plt.plot(np.arange(1, T + 1), history, label="Repeated game")
plt.xlabel("Round")
plt.ylabel("Minimum training margin")
gamma_star = 0.07286101865577715
plt.axhline(gamma_star, color="tab:red", linestyle="--", label="LP optimum")
plt.legend()
plt.tight_layout()

output = Path("results/figures/digits_convergence.png")
output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output, dpi=150)
print(f"Saved plot to {output}")
print(f"Gap to LP optimum: {gamma_star - history[-1]:.6f}")
