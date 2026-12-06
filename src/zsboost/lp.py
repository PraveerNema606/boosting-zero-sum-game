from scipy.optimize import linprog
import numpy as np 
## gamma is the optimal game value , p of rows and q of columns 

def solve_primal(M):

    M = np.asarray(M, dtype=float)

    if M.ndim != 2 or min(M.shape) == 0:
        raise ValueError("M must be a non-empty 2D matrix.")

    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values.")

    n, m = M.shape

    c = np.zeros(m + 1)
    c[-1] = -1
    ## scipy by deft minimizes so we hqave to use -1 for gamma to maximize it 

    A_ub = np.column_stack((-M, np.ones(n)))
    b_ub = np.zeros(n)

    # sum(p) = 1
    A_eq = np.array([[1.0] * m + [0.0]])
    b_eq = np.array([1.0])

    # p >= 0, gamma is unrestricted
    bounds = [(0, None)] * m + [(None, None)]

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not result.success:
        raise RuntimeError(f"Primal LP failed: {result.message}")

    p = result.x[:m]
    gamma = result.x[-1]

    return gamma, p


def solve_dual(M):

    M = np.asarray(M, dtype=float)

    if M.ndim != 2 or min(M.shape) == 0:
        raise ValueError("M must be a non-empty 2D matrix.")

    if not np.all(np.isfinite(M)):
        raise ValueError("M must contain only finite values.")

    n, m = M.shape

    # Variables: [q1, q2, ..., qn, t]

    # Minimise t
    c = np.zeros(n + 1)
    c[-1] = 1

    # M.T @ q <= t
    # Convert to: M.T @ q - t <= 0
    A_ub = np.column_stack((M.T, -np.ones(m)))
    b_ub = np.zeros(m)

    # sum(q) = 1
    A_eq = np.array([[1.0] * n + [0.0]])
    b_eq = np.array([1.0])

    # q >= 0, t is unrestricted
    bounds = [(0, None)] * n + [(None, None)]

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if not result.success:
        raise RuntimeError(f"Dual LP failed: {result.message}")

    q = result.x[:n]
    t = result.x[-1]

    return t, q


def solve_lp(M, tol=1e-8):
   

    gamma, p = solve_primal(M)
    t, q = solve_dual(M)

    # Verify strong duality
    if not np.isclose(gamma, t, atol=tol, rtol=0):
        raise RuntimeError(
            f"Strong duality check failed: "
            f"Primal = {gamma}, Dual = {t}"
        )

    return gamma, p, q



