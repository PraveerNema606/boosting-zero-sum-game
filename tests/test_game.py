import numpy as np

from zsboost.game import run_game


M_TOY = np.array([
    [-1,  1,  1],
    [ 1, -1,  1],
    [ 1,  1, -1],
])


def test_three_round_toy_example():
    history, vote, _ = run_game(M_TOY, eta=0.5, T=3)

    np.testing.assert_allclose(history, [-1, 0, 1 / 3])
    np.testing.assert_allclose(vote, [1 / 3, 1 / 3, 1 / 3])


def test_first_round_increases_weight_on_missed_image():
    _, vote, q_final = run_game(M_TOY, eta=0.5, T=1)
    np.testing.assert_allclose(vote, [1, 0, 0])
    expected_weights = np.exp([0.5, -0.5, -0.5])
    expected_weights /= expected_weights.sum()
    np.testing.assert_allclose(q_final, expected_weights)


def test_final_margin_matches_final_vote():
    rounds = 10
    history, vote, q_final = run_game(M_TOY, eta=0.5, T=rounds)

    assert len(history) == rounds
    np.testing.assert_allclose(vote.sum(), 1.0)
    np.testing.assert_allclose(q_final.sum(), 1.0)
    np.testing.assert_allclose(history[-1], (M_TOY @ vote).min())