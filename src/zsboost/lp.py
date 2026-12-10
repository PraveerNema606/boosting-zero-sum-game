from scipy.optimize import linprog
import numpy as np

# Notation used in this file:
#   M is the game matrix, n rows (examples) by m columns (stumps)
#   p is the voter's mixed strategy over the columns (stump weights)
#   q is the tester's mixed strategy over the rows (example weights)
#   gamma is the optimal game value (the best worst-case margin)

def _check_matrix(M):
    """Turn M into a float numpy array and reject empty or non-finite input."""
    M = np.asarray(M, dtype=float)  # accepts a list or an array
    if M.ndim != 2 or min(M.shape) == 0:
        raise ValueError("M must be a non-empty 2D matrix.")
    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values.")
    return M

def solve_primal(M):
    """
    Voter's LP: choose stump weights p to maximise the worst-case margin gamma.

        maximise gamma   subject to   (M p)_i >= gamma for every example i,
                                      sum(p) = 1,  p >= 0.

    Returns (gamma, p).
    """
    M = _check_matrix(M)
    n, m = M.shape

    # linprog wants one list of unknowns, so we use x = [p_1, ..., p_m, gamma],
    # which is m+1 numbers.
    # c says which unknowns matter in the objective: all zeros (the p's do not
    # matter by themselves) except the last entry, gamma, which gets -1.
    # Scipy only minimises, and minimising -gamma is the same as maximising gamma.
    c = np.zeros(m + 1)
    c[-1] = -1

    # Rules of the form A_ub @ x <= b_ub.
    # The matrix is -M with a column of ones on the right, so each row says
    # -(M p)_i + gamma <= 0, which is the same as (M p)_i >= gamma.
    A_ub = np.column_stack((-M, np.ones(n)))
    b_ub = np.zeros(n)

    # The one equality rule: p_1 + ... + p_m + 0*gamma = 1.
    A_eq = np.array([[1.0] * m + [0.0]])
    b_eq = np.array([1.0])

    # p >= 0, gamma is unrestricted
    bounds = [(0, None)] * m + [(None, None)]

    # "highs" is the fast modern solver inside scipy.
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Primal LP failed: {result.message}")
    p = result.x[:m]
    gamma = result.x[-1]
    return gamma, p

def solve_dual(M):
    """
    Tester's LP: choose example weights q to minimise the best stump's payoff t.

        minimise t   subject to   (M^T q)_j <= t for every stump j,
                                  sum(q) = 1,  q >= 0.

    Same structure as solve_primal with the roles flipped.
    Returns (t, q).
    """
    M = _check_matrix(M)
    n, m = M.shape

    # Variables: x = [q_1, ..., q_n, t]. Minimise t.
    c = np.zeros(n + 1)
    c[-1] = 1

    # Each row says (M^T q)_j - t <= 0: under q, every stump j has
    # average payoff at most t.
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
    """
    Solve both LPs and check that they agree. Returns (gamma, p, q).

    Strong duality (the minimax theorem) says the voter's best guarantee gamma*
    equals the tester's best cap t*. np.isclose checks that they match to
    within tol. If they do not, there is a bug, so we raise an error.
    """
    gamma, p = solve_primal(M)
    t, q = solve_dual(M)

    if not np.isclose(gamma, t, atol=tol, rtol=0):
        raise RuntimeError(f"Strong duality check failed: Primal = {gamma}, Dual = {t}")
    return gamma, p, q
