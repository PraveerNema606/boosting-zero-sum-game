import numpy as np
from zsboost.stumps import stump_predictions

def margins(M,p):
    return M@p

def vote_predict(X,p): # turns any images X and a vote p into predicted labels (+1 or −1)
                       # by taking the weighted sum of the 128 stump predictions and looking at its sign.
    s=stump_predictions(X)@p
    return np.where(s>=0,1,-1)

def accuracy(X,y,p):#lets the vote predict each image. Each stump votes +1 or −1 on every image, the votes are added up using the weights p, and the sign of the total is the prediction.
                    #It returns the fraction of images where the prediction matches the label.
    return (vote_predict(X,p)==y).mean()
