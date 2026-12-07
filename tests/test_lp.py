import numpy as np
from zsboost.lp import solve_primal,solve_dual,solve_lp

M=np.array([[-1,1,1],[1,-1,1],[1,1,-1]])

def test_primal_hand_example():
    gamma,p=solve_primal(M)
    assert np.isclose(gamma,1/3)
    assert np.allclose(p,[1/3,1/3,1/3])

def test_dual_hand_example():
    t,q=solve_dual(M)
    assert np.isclose(t,1/3)
    assert np.allclose(q,[1/3,1/3,1/3])

def test_solve_lp_hand_example():
    gamma,p,q=solve_lp(M)
    assert np.isclose(gamma,1/3)
    assert np.isclose(p.sum(),1)
    assert np.isclose(q.sum(),1)
    assert np.all(p>=-1e-9)
    assert np.all(q>=-1e-9)
