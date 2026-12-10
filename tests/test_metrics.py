import numpy as np
from zsboost.metrics import margins,vote_predict,accuracy

# Saved data (run pytest from the repo's main folder)
Xtr=np.load("results/data/X_train.npy")   # 249 training images
Xte=np.load("results/data/X_test.npy")    # 108 test images
ytr=np.load("results/data/y_train.npy")
yte=np.load("results/data/y_test.npy")
M=np.load("results/data/M_train.npy")     # 249 x 128 game matrix

BEST=42     # the best single stump (pixel 42 >= 8)
TWIN=106    # its twin, the opposite prediction (42+64)

def onehot(j):
    # a vote with all the weight on stump j
    return np.eye(128)[j] #is the 128×128 identity matrix (1s on the diagonal, 0s elsewhere). 
                          # Row j of it is all 0s with a single 1 in position j.

def test_uniform_vote_has_zero_margins():
    # every stump is cancelled by its twin, so all margins are 0
    p=np.ones(128)/128
    assert np.abs(margins(M,p)).max()<1e-12

def test_single_stump_margins_are_its_column():
    # M@p with a one-hot p just picks out one column of M
    np.testing.assert_array_equal(margins(M,onehot(BEST)),M[:,BEST])

def test_predictions_are_plus_or_minus_one():
    pred=vote_predict(Xte,onehot(BEST))
    assert pred.shape==(108,)
    assert set(np.unique(pred))<={-1,1}

def test_best_stump_accuracy():
    # the "best single stump" row of the accuracy table
    assert np.isclose(accuracy(Xtr,ytr,onehot(BEST)),209/249)
    assert np.isclose(accuracy(Xte,yte,onehot(BEST)),96/108)

def test_twin_is_wrong_exactly_where_stump_is_right():
    a=accuracy(Xtr,ytr,onehot(BEST))
    b=accuracy(Xtr,ytr,onehot(TWIN))
    assert np.isclose(a+b,1)

def test_mean_margin_is_two_accuracy_minus_one():
    # margins of one stump are +1 or -1, so mean = a-(1-a) = 2a-1
    a=accuracy(Xtr,ytr,onehot(BEST))
    assert np.isclose(margins(M,onehot(BEST)).mean(),2*a-1)
    """ For a single stump, each margin is +1 (correct) or −1 (wrong). If a is the fraction correct, then
    mean margin = a·(+1) + (1−a)·(−1) = 2a − 1
    For stump 42: a = 0.8394, so the mean margin is 2×0.8394 − 1 = 0.6787. """
