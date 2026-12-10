import numpy as np

def stump_predictions(X,thr=8):
    """
    Predictions of all decision stumps on the images X.

    A stump looks at ONE pixel and says +1 if that pixel is >= thr, else -1.
    The digits pixels go from 0 to 16, so thr=8 is the middle of the range.

    X is (n_images, 64): one row per image, one column per pixel.
    Returns an (n_images, 128) array of +1/-1:
      columns 0..63    stump "pixel j >= thr  ->  +1"
      columns 64..127  the twin of each stump, which predicts the opposite
    Having both a stump and its twin lets the vote use a pixel in either
    direction (a bright pixel can point to 8, or to 3).
    """
    S=np.where(X>=thr,1,-1)   # S[i,j] = prediction of stump j on image i
    return np.hstack([S,-S])  # append the twins

def build_M(X,y):
    """
    Build the game matrix M used by the LP and by the repeated game.

    M[i,j] = y_i * (prediction of stump j on image i)
           = +1 if stump j is correct on image i, -1 if it is wrong.
    So row i is an image (the tester's choice) and column j is a stump
    (the voter's choice). y must hold the labels -1 (digit 3) and +1 (digit 8).
    Returned as floats so that it can be passed straight to linprog.
    """
    return (y[:,None]*stump_predictions(X)).astype(float)
