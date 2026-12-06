import numpy as np

from zsboost.game import run_game

M_toy = np.array([
    [-1,  1,  1],
    [ 1, -1,  1],
    [ 1,  1, -1],
])

history, p_bar, q_final = run_game(M_toy, eta=0.5, T=3)

print("Margin after each round:", history)
print("Final vote:", p_bar)

np.testing.assert_allclose(history, [-1, 0, 1 / 3])
np.testing.assert_allclose(p_bar, [1 / 3, 1 / 3, 1 / 3])
np.testing.assert_allclose(q_final.sum(), 1.0)

print("Toy check passed.")