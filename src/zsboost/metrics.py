import numpy as np
from zsboost.stumps import stump_predictions

def margins(M,p):
    return M@p

def vote_predict(X,p): # turns any images X and a vote p into predicted labels (+1 or −1)
                       # by taking the weighted sum of the 128 stump predictions and looking at its sign.
    s=stump_predictions(X)@p
    return np.where(s>=0,1,-1)

def accuracy(X,y,p):  # is the fraction of images where the predicted label equals the true label.
    return (vote_predict(X,p)==y).mean()
