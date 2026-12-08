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

By LP duality the two optimal values are equal:
```
γ* = t*
```
In src/zsboost, `lp.py`, `solve_primal` solves the first LP and `solve_dual` solves this one, and `solve_lp` checks that the two values agree.

## Tests

The tests live in `tests/` and are run with `pytest`. They check that the code gives the right answer on cases where we already know it.

### `tests/test_lp.py`: LP on the hand example

This file runs the three functions of `src/zsboost/lp.py` on the **3×3 hand-example** matrix : 
Take 3 examples and 3 stumps, where every stump makes exactly one mistake, each on a different example:

```
          stump 1   stump 2   stump 3
ex. 1       -1        +1        +1
ex. 2       +1        -1        +1
ex. 3       +1        +1        -1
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

# The game behind the LP

## The two players

The matrix M defines a zero-sum game between two players:

- the **voter** chooses a stump j (a column of M) and wants a **high** payoff,
- the **tester** chooses an example i (a row of M) and wants a **low** payoff.
## Mixed strategies

The players may randomise:

- the voter plays a vote p over the stumps (pⱼ ≥ 0, p₁ + … + pₘ = 1),
- the tester plays weights q over the examples (qᵢ ≥ 0, q₁ + … + qₙ = 1).

The expected payoff is the margin of the vote averaged with the tester's weights:

```
qᵀMp = Σᵢ qᵢ (Mp)ᵢ
```

### What each player wants

- The voter wants a vote with a good worst case, whichever example the tester picks:

```
max over p of minᵢ (Mp)ᵢ
```

- The tester wants weights for which even the best stump looks bad:

```
min over q of maxⱼ (qᵀM)ⱼ
```
Till now, we have simulated this by one-shot LP solver in src/zsboost/lp.py and tested it on handwritten example in tests/test_lp.py, Next, we simulate it using a repeated game. 

## The repeated game

### Setup

The game keeps three things from round to round:

- **q**: the tester's weight on each example. It starts uniform, qᵢ = 1/n.
- **S**: a scoreboard with one number per example, starting at 0.
  S[i] = (rounds in which the chosen stump was right on example i) - (rounds in which it was wrong on it).
- **count**: how many times each stump has been chosen, starting at 0.

There is one parameter, the learning rate **η > 0**, and the number of rounds **T**.

### One round

1. **The voter chooses a stump.** For every stump j compute its weighted score (qᵀM)ⱼ.
   The voter picks the stump j with the largest score (the first one if there is a tie).
   These are the stump's average payoffs on the examples the tester currently cares about.
2. **Update the record.** For every example i, add the payoff M[i][j] to S[i], and add 1 to count[j].
3. **The tester reacts.** Multiply every weight by exp(-η · M[i][j]) and divide by the sum so the weights add up to 1:

```
stump right on example i (M = +1):   qᵢ is multiplied by e^(-η)   (weight goes down)
stump wrong on example i (M = -1):   qᵢ is multiplied by e^(+η)   (weight goes up)
```

Examples that the chosen stump gets wrong gain weight, so the next stump is chosen to fix them.

Because the factors multiply up over the rounds, q depends only on the scoreboard:

```
qᵢ  is proportional to  exp(-η · S[i])
```

so a low score means a high weight, and the tester always looks at the examples that are doing worst.

### The vote and its margin

After t rounds the vote is the frequency of each stump:
```
pⱼ = count[j] / t
```
Its margin on example i is
```
(Mp)ᵢ = S[i] / t
```
so the minimum margin of the vote after t rounds is (min over i of S[i]) / t.
The vote is positive on every example exactly when every entry of S is positive.
The game runs for a fixed number of rounds T. There is no stopping rule.

### The learning rate η

η sets how strongly the tester reacts. Each round an example's weight is multiplied by e^(+η) when it was missed and by e^(-η) when it was handled:

| η | weight of a missed example | weight of a handled example | behaviour |
|---|---|---|---|
| 0.1 | × 1.11 | × 0.90 | gentle, weights stay near uniform, slow progress |
| 0.5 | × 1.65 | × 0.61 | moderate |
| 2 | × 7.4 | × 0.14 | aggressive, weights jump to the worst examples, the margin oscillates |

A small η needs many rounds. A large η overreacts. Theorem 4 says that with η = √(2 ln n / T) the gap to γ* is at most √(2 ln n / T).

## Worked example: the 3×3 matrix with η = 0.5

```
          stump 1   stump 2   stump 3
ex. 1       -1        +1        +1
ex. 2       +1        -1        +1
ex. 3       +1        +1        -1
```

| Round | q at the start | Stump chosen | S after the round | Minimum margin = min S / t |
|---|---|---|---|---|
| 1 | (0.333, 0.333, 0.333) | stump 1 (tie, first one) | (-1, +1, +1) | -1 |
| 2 | (0.576, 0.212, 0.212) | stump 2 (tie with stump 3) | (0, 0, +2) | 0 |
| 3 | (0.422, 0.422, 0.155) | stump 3 | (+1, +1, +1) | 1/3 |

Each stump was chosen once, so the vote is (1/3, 1/3, 1/3) and its minimum margin is 1/3.
That is exactly the LP optimum γ* = 1/3.

