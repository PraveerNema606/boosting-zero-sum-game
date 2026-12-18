import numpy as np
import pytest
from zsboost.lp import solve_primal,solve_dual,solve_lp

# 3x3 toy matrix and saved digits matrix (run pytest from the repo's main folder)
M_TOY=np.array([[-1,1,1],[1,-1,1],[1,1,-1]])
M=np.load("results/data/M_train.npy")

@pytest.mark.parametrize("i",[0,1,2])
def test_toy_matrix_flipped_copy_gives_zero(i):
    # adding a flipped copy of row i drops the LP value from 1/3 to 0
    M2=np.vstack([M_TOY,-M_TOY[i]])
    gamma,p,q=solve_lp(M2)
    assert np.isclose(gamma,0,atol=1e-9)
    assert np.isclose(p.sum(),1)
    assert np.isclose(q.sum(),1)
    assert np.all(p>=-1e-9)
    assert np.all(q>=-1e-9)
    assert np.isclose((M2@p).min(),0,atol=1e-9)

def test_digits_matrix_flipped_copy_gives_zero():
    # copy image 0 with the opposite label: new row is minus row 0
    i=0
    M2=np.vstack([M,-M[i]])
    gamma_clean,_=solve_primal(M)
    assert gamma_clean>0            # clean matrix has positive margin
    gamma,p=solve_primal(M2)        # voter LP
    t,q=solve_dual(M2)              # tester LP
    assert np.isclose(gamma,0,atol=1e-8)
    assert np.isclose(t,0,atol=1e-8)
    assert np.isclose(gamma,t,atol=1e-8)
    assert np.isclose(p.sum(),1)
    assert np.isclose(q.sum(),1)
    assert np.all(p>=-1e-9)
    assert np.all(q>=-1e-9)

def test_contradictory_pair_bounds_on_digits():
    # Theorem 6 check on the digits matrix with a flipped copy:
    # - tester puts 1/2 on each copy -> every stump has payoff 0 (so gamma* <= 0)
    # - uniform vote over stumps and twins -> every image has margin 0 (so gamma* >= 0)
    i=0
    M2=np.vstack([M,-M[i]])
    n,m=M2.shape
    q_pair=np.zeros(n)
    q_pair[i]=0.5
    q_pair[-1]=0.5
    assert np.abs(M2.T@q_pair).max()<1e-12
    p_unif=np.ones(m)/m
    assert np.abs(M2@p_unif).max()<1e-12