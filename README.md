# Boosting-zero-sum-game
## Some basic definitions used in project:
**Stump:** A very simple classifier. It looks at one yes/no test (for example, "is this pixel bright?") and predicts +1 or -1.

**Vote p:** A weight `p_j` for every stump, with `p_j >= 0` and `p_1 + ... + p_m = 1`. It is a probability vector: it says how much we trust each stump.

**Game matrix M:** One row per example and one column per stump: 
- `M_ij = +1` means stump j is correct on example i.
- `M_ij = -1` means stump j is wrong on example i.
  
**Margin.** The margin of example i under the vote p is

    (Mp)_i = sum over j of M_ij * p_j

It is the weighted total of "correct (+1) or wrong (-1)" for that example.
- Margin > 0: the vote classifies example i correctly.
- Margin < 0: the vote gets example i wrong.
  
**Question of the project.** Is there a vote p for which the minimum margin is positive, so that the vote is correct on every example?

# L.P Formulation as a Max-Min Problem
For a vote p, the worst margin is minᵢ (Mp)ᵢ. We want the vote with the best worst margin:

```
maximise over p     minᵢ (Mp)ᵢ
subject to          pⱼ ≥ 0 for every j
                    p₁ + p₂ + … + pₘ = 1
```
or taking the inner min function as a new variable gamma we get :

**γ** is the guaranteed margin: every example gets margin at least γ.
```
maximise    γ
subject to  Mp ≥ γ·1
            p₁ + … + pₘ = 1
            p ≥ 0,  γ free
```
 This is a linear program: the objective and every constraint are linear in the unknowns (p₁, …, pₘ, γ).
 The optimal value of the LP is called γ*:
```
γ* = max over p of minᵢ (Mp)ᵢ
```
It is the best minimum margin that any vote can achieve. An optimal solution (p*, γ*) gives:
- the best vote p*, and
- a guarantee that every example has margin at least γ* under p*.

What the sign of γ* tells us:

| Value | Meaning |
|---|---|
| γ* > 0 | some vote classifies every example correctly |
| γ* = 0 | the best vote only ties on its worst example |
| γ* < 0 | no vote classifies every example correctly |

The dual of the LP above is the following LP, with a weight qᵢ for every example and one extra number t:

```
minimise    t
subject to  Mᵀq ≤ t·1
            q₁ + … + qₙ = 1
            q ≥ 0,  t free
```

Here Mᵀ is the transpose of M, and 1 is the all-ones vector, so "Mᵀq ≤ t·1" means "every entry of Mᵀq is at most t".
The optimal value of the dual is called t*.

## Theory written as Theorem 1 in our .tex doc 
By LP duality the two optimal values are equal:
```
γ* = t*
```
In src/zsboost, `lp.py`, `solve_primal` solves the first LP and `solve_dual` solves this one, and `solve_lp` checks that the two values agree.

## Hand example: the 3×3 matrix

Take 3 examples and 3 stumps, where every stump makes exactly one mistake, each on a different example:

```
          stump 1   stump 2   stump 3
ex. 1       -1        +1        +1
ex. 2       +1        -1        +1
ex. 3       +1        +1        -1
```

## Tests

The tests live in `tests/` and are run with `pytest`. They check that the code gives the right answer on cases where we already know it.

### `tests/test_lp.py`: LP on the hand example

This file runs the three functions of `src/zsboost/lp.py` on the 3×3 hand-example matrix 
```
M = [[-1,  1,  1],
     [ 1, -1,  1],
     [ 1,  1, -1]]
```

and checks the answer we derived by hand:

| Test | Function | What it checks |
|---|---|---|
| `test_primal_hand_example` | `solve_primal` | γ* = 1/3 and p* = (1/3, 1/3, 1/3) |
| `test_dual_hand_example` | `solve_dual` | t* = 1/3 and q* = (1/3, 1/3, 1/3) |
| `test_solve_lp_hand_example` | `solve_lp` | γ* = 1/3, and p and q are valid weights (not negative, sum to 1) |

If all three pass, the LP code reproduces the hand calculation, and the primal and dual values agree (γ* = t*).

### How to run

From the main folder of the repo:

```
pip install pytest
$env:PYTHONPATH="src"; python -m pytest tests/test_lp.py -v
```

Expected result: `3 passed`.
