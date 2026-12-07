from scipy.optimize import linprog
import numpy as np 

## gamma is the optimal game value , p is over columns (stumps), q is over rows (examples)

def solve_primal(M):
    M = np.asarray(M, dtype=float) #This turns whatever you pass in (a list, an array) into a numpy array of decimal numbers.
    if M.ndim != 2 or min(M.shape) == 0:
        raise ValueError("M must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values.")
    n, m = M.shape

    """ linprog wants one list of unknowns, so the code uses x = [p₁, …, pₘ, γ], which is m+1 numbers.
    c says which unknowns matter in the objective. It is all zeros (the p's don't matter by themselves) except the last entry, γ, which gets −1. 
    Scipy only minimises, and minimising −γ is the same as maximising γ. """
    c = np.zeros(m + 1)
    c[-1] = -1

    # These are the rules of the form A_ub @ x ≤ b_ub. 
    # The matrix is −M with a column of ones added on the right, so each row says −(Mp)ᵢ + γ ≤ 0, which is the same as (Mp)ᵢ ≥ γ.
    A_ub = np.column_stack((-M, np.ones(n))) 
    b_ub = np.zeros(n)

    # This is the one equality rule: 1·p₁ + … + 1·pₘ + 0·γ = 1.
    A_eq = np.array([[1.0] * m + [0.0]])
    b_eq = np.array([1.0])

    # p >= 0, gamma is unrestricted
    bounds = [(0, None)] * m + [(None, None)]

    # This result hands everything to the solver, "highs" is the fast modern algorithm.
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Primal LP failed: {result.message}")
    p = result.x[:m]
    gamma = result.x[-1]
    return gamma, p
    
def solve_dual(M):
# It has the same structure with the roles flipped. Now the unknowns are [q₁, …, qₙ, t]
    M = np.asarray(M, dtype=float)
    if M.ndim != 2 or min(M.shape) == 0:
        raise ValueError("M must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values.")
    n, m = M.shape

    # Variables: [q1, q2, ..., qn, t], Minimise t
    c = np.zeros(n + 1)
    c[-1] = 1

    # Each row says (Mᵀq)ⱼ − t ≤ 0, so for every stump j, its average payoff under q is at most t
    A_ub = np.column_stack((M.T, -np.ones(m)))
    b_ub = np.zeros(m)

    # sum(q) = 1
    A_eq = np.array([[1.0] * n + [0.0]])
    b_eq = np.array([1.0])

    # q >= 0, t is unrestricted
    bounds = [(0, None)] * n + [(None, None)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Dual LP failed: {result.message}")
    q = result.x[:n]
    t = result.x[-1]
    return t, q


def solve_lp(M, tol=1e-8):
    gamma, p = solve_primal(M)
    t, q = solve_dual(M)

    # Verify strong duality
    """ Theory says the voter's best guarantee γ* and the tester's best cap t are equal. 
    np.isclose checks that they agree to within 1e-8. If they don't, there is a bug, so it raises an error. """
    if not np.isclose(gamma, t, atol=tol, rtol=0):
        raise RuntimeError(f"Strong duality check failed: " f"Primal = {gamma}, Dual = {t}")
    return gamma, p, q



