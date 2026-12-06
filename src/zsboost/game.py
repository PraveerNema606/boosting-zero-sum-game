import numpy as np

def run_game(M, eta, T):
    n_images, n_stumps = M.shape
    q = np.full(n_images, 1/n_images)
    pick_counts = np.zeros(n_stumps, dtype=int)
    cumulative_scores = np.zeros(n_images)
    margin_history = []
    for round_number in range(1,T+1):
        stump_scores = q@M
        stump = int(np.argmax(stump_scores))
        image_scores = M[:, stump]
        pick_counts[stump] += 1
        cumulative_scores += image_scores
        margin_history.append(cumulative_scores.min()/round_number)
        q *= np.exp(-eta * image_scores)
        q /= q.sum()
    p_bar = pick_counts/T
    return np.array(margin_history), p_bar, q

M_toy = np.array([
    [-1,  1,  1],
    [ 1, -1,  1],
    [ 1,  1, -1],
])

history, p_bar, q_final = run_game(M_toy, eta=0.5, T=3)

print(history)    # [-1.          0.          0.33333333]
print(p_bar)      # [0.33333333  0.33333333  0.33333333]
print(q_final.sum())  # Approximately 1.0