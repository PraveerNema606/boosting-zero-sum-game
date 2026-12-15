# Experiment 5: add a contradictory copy of one training image and solve the LP again.
# Prediction: the best minimum margin drops from gamma* (clean) to exactly 0.
#   - at most 0: the two copies have opposite margins, so one of them is always 0 or less
#   - at least 0: every stump has a flipped twin, so the uniform vote has margin 0 on every image
# For both matrices we solve the primal LP (voter) and the dual LP (tester) separately
# and check that the two values are equal (Theorem 1).
# Run from the repo root:  PYTHONPATH=src python experiments/05_contradictory_lp_value.py
import numpy as np
from zsboost.lp import solve_primal,solve_dual

M=np.load("results/data/M_train.npy")

# Contradictory matrix: copy image i with the opposite label.
# Same stump predictions, opposite label, so the new row is minus the old row.
i=0
M2=np.vstack([M,-M[i]])

print("clean matrix shape:",M.shape)
print("contradictory matrix shape:",M2.shape,"(image",i,"copied with the opposite label)")
print("rows i and last are opposite:",np.array_equal(M2[i],-M2[-1]))

def report(name,A):
    gamma,p=solve_primal(A)    # voter: best minimum margin
    t,q=solve_dual(A)          # tester: smallest best payoff
    if abs(gamma)<1e-9:
        gamma=0.0              # remove rounding noise such as -1e-17
    if abs(t)<1e-9:
        t=0.0
    print()
    print(name)
    print("  primal LP value gamma*:",gamma)
    print("  dual LP value t*:      ",t)
    print("  equal:",np.isclose(gamma,t,atol=1e-8))

report("clean",M)
report("with the contradictory pair",M2)

print()
print("predicted value with the pair: 0")
