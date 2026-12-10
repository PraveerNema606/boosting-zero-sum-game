import numpy as np
from zsboost.stumps import stump_predictions

def margins(M,p):
    """Margin of every example under the vote p: (M p)_i. Positive means classified correctly."""
    return M@p

def vote_predict(X,p):
    """
    Turn images X and a vote p into predicted labels (+1 or -1).

    Each of the 128 stumps votes +1 or -1 on every image, the votes are added
    up using the weights p, and the sign of the total is the prediction
    (a total of exactly 0 is counted as +1).
    """
    s=stump_predictions(X)@p
    return np.where(s>=0,1,-1)

def accuracy(X,y,p):
    """Fraction of images where the vote's prediction matches the label y."""
    return (vote_predict(X,p)==y).mean()
