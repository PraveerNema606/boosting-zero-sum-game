import numpy as np

def stump_predictions(X,thr=8):
    S=np.where(X>=thr,1,-1)
    return np.hstack([S,-S])

def build_M(X,y):
    return (y[:,None]*stump_predictions(X)).astype(float)