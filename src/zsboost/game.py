import numpy as np

def run_game(M, eta, T):
    """
    Play the repeated game on M with multiplicative weights for T rounds.

    Each round the tester has weights q over the examples. The voter picks the
    stump with the best payoff against q, then the tester moves weight towards
    the examples that stump got wrong (so the next stump has to fix them).

    M    : (n_images, n_stumps) game matrix with entries +1 (right) / -1 (wrong)
    eta  : learning rate of the tester; the experiments use sqrt(2 ln n / T)
    T    : number of rounds

    Returns (margin_history, p_bar, q):
      margin_history : length T, entry t = minimum margin of the vote after t rounds
      p_bar          : the final vote, how often each stump was picked / T
      q              : the tester's final weights on the examples
    """
    # T must be a whole number of at least 1, and eta must be a positive, finite number.
    if not isinstance(T, (int, np.integer)) or T < 1:
        raise ValueError("T must be a positive integer.")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite.")

    # STEP 1 OF ALGO: Initialise
    n_images, n_stumps = M.shape
    q = np.full(n_images, 1.0 / n_images) # uniform weights on the examples
    pick_counts = np.zeros(n_stumps, dtype=int) # count: how many times each stump was chosen
    cumulative_scores = np.zeros(n_images) # S, the scoreboard, one entry per example
    margin_history = [] #Margin_history is a list with one number per round. 
                        #Entry t is the minimum margin of the vote after t rounds, which is min S / t.

    # STEP 2: Play the rounds
    for round_number in range(1, T + 1):
        # Find the stump index j with largest value of (qᵀM).
        stump_scores = q @ M
        stump = int(np.argmax(stump_scores))

        # Increment the count array by +1 for chosen stump
        pick_counts[stump] += 1

        image_scores = M[:, stump]
        # Update the array S 
        cumulative_scores += image_scores
        worst_score = cumulative_scores.min()
        margin_history.append(worst_score / round_number)

        # Update q
        q=q*np.exp(-eta*image_scores)
        q/=q.sum()

    # STEP 3: Finally assigning the probabilities to stumps after playing t rounds
    p_bar = pick_counts / T
    
    return np.array(margin_history), p_bar, q
