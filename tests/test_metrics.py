import numpy as np
from zsboost.data import load_digits_38
from zsboost.stumps import build_M
from zsboost.metrics import margins,vote_predict,accuracy

Xtr,Xte,ytr,yte=load_digits_38()
M=build_M(Xtr,ytr)

def onehot(j):
    p=np.zeros(128)
    p[j]=1
    return p

def test_margins_uniform_vote():
    p=np.ones(128)/128
    assert np.abs(margins(M,p)).max()<1e-12

def test_margins_single_stump_is_its_column():
    np.testing.assert_array_equal(margins(M,onehot(42)),M[:,42])

def test_vote_predict_gives_only_plus_minus_one():
    pred=vote_predict(Xte,onehot(42))
    assert pred.shape==(108,)
    assert set(np.unique(pred))<={-1,1}

def test_accuracy_of_best_stump():
    assert abs(accuracy(Xtr,ytr,onehot(42))-209/249)<1e-12
    assert abs(accuracy(Xte,yte,onehot(42))-96/108)<1e-12

def test_twin_accuracy_is_one_minus():
    assert abs(accuracy(Xtr,ytr,onehot(42))+accuracy(Xtr,ytr,onehot(106))-1)<1e-12

def test_average_margin_is_two_acc_minus_one():
    a=accuracy(Xtr,ytr,onehot(42))
    assert abs(margins(M,onehot(42)).mean()-(2*a-1))<1e-12