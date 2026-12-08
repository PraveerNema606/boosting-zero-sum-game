import numpy as np
from zsboost.data import load_digits_38
from zsboost.stumps import stump_predictions,build_M

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)

def test_split_sizes():
    assert Xtr.shape==(249,64) and Xte.shape==(108,64)
    assert ytr.shape==(249,) and yte.shape==(108,)
    assert set(np.unique(ytr))=={-1,1}

def test_shape_and_values():
    assert M.shape==(249,128)
    assert set(np.unique(M))=={-1.0,1.0}

def test_twins_are_opposites():
    np.testing.assert_array_equal(M[:,:64],-M[:,64:])

def test_matches_saved_matrix():
    np.testing.assert_array_equal(M,np.load("results/data/M_train.npy"))

def test_uniform_vote_margin_zero():
    p=np.ones(128)/128
    assert np.abs(M@p).max()<1e-12
