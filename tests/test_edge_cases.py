import numpy as np
import pytest
from zsboost.stumps import stump_predictions,build_M
from zsboost.game import run_game
from zsboost.lp import solve_lp

def test_stump_threshold_by_hand():
    # one image with pixels (0, 8, 16): a stump says +1 when pixel >= 8
    X=np.array([[0,8,16]])
    P=stump_predictions(X)
    np.testing.assert_array_equal(P,[[-1,1,1,1,-1,-1]])   # stumps, then their twins

def test_build_M_marks_correct_and_wrong():
    X=np.array([[0,16]])
    y=np.array([1])                       # the image is an 8
    M=build_M(X,y)
    # stump 0 says -1 (wrong), stump 1 says +1 (right), twins are the opposite
    np.testing.assert_array_equal(M,[[-1,1,1,-1]])

@pytest.mark.parametrize("T",[0,-3,2.5])
def test_run_game_rejects_bad_T(T):
    with pytest.raises(ValueError):
        run_game(np.ones((2,2)),eta=0.5,T=T)

@pytest.mark.parametrize("eta",[0,-1,np.nan,np.inf])
def test_run_game_rejects_bad_eta(eta):
    with pytest.raises(ValueError):
        run_game(np.ones((2,2)),eta=eta,T=3)

def test_solve_lp_rejects_bad_matrix():
    with pytest.raises(ValueError):
        solve_lp(np.array([1.0,2.0]))              # not 2D
    with pytest.raises(ValueError):
        solve_lp(np.array([[1.0,np.nan]]))         # not finite

def test_game_value_of_always_right_stump_is_one():
    # a stump that is right on every example gives margin 1, and nothing can beat that
    M=np.array([[1,-1],[1,1]])
    gamma,p,q=solve_lp(M)
    assert np.isclose(gamma,1)
    np.testing.assert_allclose(p,[1,0],atol=1e-9)
