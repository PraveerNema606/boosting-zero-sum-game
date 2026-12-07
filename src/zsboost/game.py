import numpy as np


def run_game(M, eta, T):
    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T must be a positive integer.")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite.")

    n_images, n_stumps = M.shape
    q = np.full(n_images, 1.0 / n_images)
    pick_counts = np.zeros(n_stumps, dtype=int)
    cumulative_scores = np.zeros(n_images)
    margin_history = []

    for round_number in range(1, T + 1):
        stump_scores = q @ M
        stump = int(np.argmax(stump_scores))
        image_scores = M[:, stump]

        pick_counts[stump] += 1
        cumulative_scores += image_scores
        worst_score = cumulative_scores.min()
        margin_history.append(worst_score / round_number)

        q = np.exp(-eta * (cumulative_scores - worst_score))
        q /= q.sum()

    p_bar = pick_counts / T
    return np.array(margin_history), p_bar, q