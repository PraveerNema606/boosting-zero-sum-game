import numpy as np
from zsboost.stumps import stump_predictions

def margins(M,p):
    return M@p

def vote_predict(X,p):
    s=stump_predictions(X)@p
    return np.where(s>=0,1,-1)

def accuracy(X,y,p):
    return (vote_predict(X,p)==y).mean()