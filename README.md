# Boosting-zero-sum-game
## Repository structure

```
boosting-zero-sum-game/
├── README.md                              explanation of the whole project
├── src/zsboost/                           the code (a small Python package)
│   ├── data.py                            loads digits 3 and 8, train/test split
│   ├── stumps.py                          pixel stumps, twins, builds matrix M
│   ├── lp.py                              primal and dual LP solvers
│   ├── game.py                            the repeated game (multiplicative weights)
│   └── metrics.py                         margins, predictions, accuracy
├── tests/                                 checks that the code is correct (pytest)
│   ├── test_lp.py                         LP on the 3×3 hand example
│   ├── test_game.py                       repeated game on the 3×3 example
│   ├── test_data_stumps.py                data split, stumps and matrix M
│   ├── test_metrics.py                    margins and accuracy
│   ├── test_edge_cases.py                 hand checks and bad inputs
│   └── test_contradictory.py              LP value with a contradictory image
├── experiments/                           scripts that produce the results
│   ├── 01_toy_lp_vs_game.py               LP vs game on the 3×3 example
│   ├── 02_digits_lp_value.py              LP value on the digits matrix
│   ├── 03_digits_lp_vs_game_plotting.py   game vs LP optimum, plot
│   ├── 04_test_accuracy.py                accuracy table and plot
│   ├── 05_contradictory_lp_value.py       LP value with a flipped copy
│   └── 06_contradictory_game.py           game on contradictory data, plot
├── results/
│   ├── data/                              saved matrix M and train/test arrays
│   └── figures/                           plots and tables made by the experiments
└── theorems/                              proofs (PDF) and their statements
```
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
The optimal value of the LP is called γ\*:

```
γ* = max over p of minᵢ (Mp)ᵢ
```

It is the best minimum margin that any vote can achieve. An optimal solution (p*, γ*) gives:

- the best vote p\*, and
- a guarantee that every example has margin at least γ* under p*.

What the sign of γ\* tells us:

| Value   | Meaning                                      |
| ------- | -------------------------------------------- |
| γ\* > 0 | some vote classifies every example correctly |
| γ\* = 0 | the best vote only ties on its worst example |
| γ\* < 0 | no vote classifies every example correctly   |

The dual of the LP above is the following LP, with a weight qᵢ for every example and one extra number t:

```
minimise    t
subject to  Mᵀq ≤ t·1
            q₁ + … + qₙ = 1
            q ≥ 0,  t free
```

Here Mᵀ is the transpose of M, and 1 is the all-ones vector, so "Mᵀq ≤ t·1" means "every entry of Mᵀq is at most t".
The optimal value of the dual is called t\*.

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

| Test                         | Function       | What it checks                                                    |
| ---------------------------- | -------------- | ----------------------------------------------------------------- |
| `test_primal_hand_example`   | `solve_primal` | γ* = 1/3 and p* = (1/3, 1/3, 1/3)                                 |
| `test_dual_hand_example`     | `solve_dual`   | t* = 1/3 and q* = (1/3, 1/3, 1/3)                                 |
| `test_solve_lp_hand_example` | `solve_lp`     | γ\* = 1/3, and p and q are valid weights (not negative, sum to 1) |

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

### Algorithm for playing one round

**Input:** the matrix M (n examples × m stumps), the learning rate η > 0, the number of rounds T.

**Initialise**

1. q = (1/n, …, 1/n) (uniform weights on the examples)
2. S = (0, …, 0) (one score per example)
3. count = (0, …, 0) (one counter per stump)

**For each round t = 1, 2, …, T:**

1. Compute the weighted score of every stump: s = qᵀM, so sⱼ = Σᵢ qᵢ M[i][j].
2. Choose the best stump: j\* = argmaxⱼ sⱼ (the smallest index if there is a tie).
3. Update the scoreboard: S[i] = S[i] + M[i][j*] for every example i.
4. Update the counter: count[j*] = count[j*] + 1.
5. Record the minimum margin of the current vote: margin_t = (min over i of S[i]) / t.
6. Update the tester's weights: qᵢ = qᵢ · exp(-η · M[i][j*]) for every i, then divide by the sum so that q₁ + … + qₙ = 1.
7. Go back to step 1 for the next round.

**Output**

- the vote p, with pⱼ = count[j] / T,
- the list margin₁, …, margin_T,
- the final weights q.

### The learning rate η

η sets how strongly the tester reacts. Each round an example's weight is multiplied by e^(+η) when it was missed and by e^(-η) when it was handled:

| η   | weight of a missed example | weight of a handled example | behaviour                                                             |
| --- | -------------------------- | --------------------------- | --------------------------------------------------------------------- |
| 0.1 | × 1.11                     | × 0.90                      | gentle, weights stay near uniform, slow progress                      |
| 0.5 | × 1.65                     | × 0.61                      | moderate                                                              |
| 2   | × 7.4                      | × 0.14                      | aggressive, weights jump to the worst examples, the margin oscillates |

A small η needs many rounds. A large η overreacts. Theorem 4 says that with η = √(2 ln n / T) the gap to γ\* is at most √(2 ln n / T).

### Worked example by hand: the 3×3 matrix, η = 0.5, T=3 rounds

This example is tested by running the code from src/zsboost/game.py on tests/test_game.py
**Run the game tests:** `$env:PYTHONPATH="src"; python -m pytest tests/test_game.py -v`

```
          stump 1   stump 2   stump 3
ex. 1       -1        +1        +1
ex. 2       +1        -1        +1
ex. 3       +1        +1        -1
```

**Initialise:** q = (1/3, 1/3, 1/3), S = (0, 0, 0), count = (0, 0, 0).

#### Round 1

1. Weighted scores s = qᵀM:
   - stump 1: (-1 + 1 + 1)/3 = 0.3333
   - stump 2: (+1 - 1 + 1)/3 = 0.3333
   - stump 3: (+1 + 1 - 1)/3 = 0.3333
2. All three tie, so we take the smallest index: **j\* = 1**.
3. Stump 1's column is (-1, +1, +1), so S = (0, 0, 0) + (-1, +1, +1) = **(-1, +1, +1)**.
4. count = (1, 0, 0).
5. Minimum margin: min S / 1 = **-1**.
6. Update q. The factors exp(-η · M[i][1]) are (e^0.5, e^-0.5, e^-0.5) = (1.6487, 0.6065, 0.6065):

|                   | ex. 1      | ex. 2      | ex. 3      | sum    |
| ----------------- | ---------- | ---------- | ---------- | ------ |
| old q             | 0.3333     | 0.3333     | 0.3333     |        |
| factor            | 1.6487     | 0.6065     | 0.6065     |        |
| old q × factor    | 0.5496     | 0.2022     | 0.2022     | 0.9539 |
| **new q** (÷ sum) | **0.5761** | **0.2119** | **0.2119** | 1      |

Example 1 was missed, so it now has more than half of the weight.

#### Round 2

1. Weighted scores with q = (0.5761, 0.2119, 0.2119):
   - stump 1: -0.5761 + 0.2119 + 0.2119 = -0.1522
   - stump 2: 0.5761 - 0.2119 + 0.2119 = 0.5761
   - stump 3: 0.5761 + 0.2119 - 0.2119 = 0.5761
2. Stumps 2 and 3 tie, so we take the smaller index: **j\* = 2**. (Stump 2 gets example 1 right.)
3. Stump 2's column is (+1, -1, +1), so S = (-1, +1, +1) + (+1, -1, +1) = **(0, 0, +2)**.
4. count = (1, 1, 0).
5. Minimum margin: min S / 2 = 0 / 2 = **0**.
6. Update q. The factors are (e^-0.5, e^0.5, e^-0.5) = (0.6065, 1.6487, 0.6065):

|                   | ex. 1      | ex. 2      | ex. 3      | sum    |
| ----------------- | ---------- | ---------- | ---------- | ------ |
| old q             | 0.5761     | 0.2119     | 0.2119     |        |
| factor            | 0.6065     | 1.6487     | 0.6065     |        |
| old q × factor    | 0.3494     | 0.3494     | 0.1285     | 0.8274 |
| **new q** (÷ sum) | **0.4223** | **0.4223** | **0.1554** | 1      |

Example 3 has the highest score (S = 2), so it has the lowest weight.

#### Round 3

1. Weighted scores with q = (0.4223, 0.4223, 0.1554):
   - stump 1: -0.4223 + 0.4223 + 0.1554 = 0.1554
   - stump 2: 0.4223 - 0.4223 + 0.1554 = 0.1554
   - stump 3: 0.4223 + 0.4223 - 0.1554 = 0.6893
2. The largest score is stump 3: **j\* = 3**.
3. Stump 3's column is (+1, +1, -1), so S = (0, 0, 2) + (+1, +1, -1) = **(1, 1, 1)**.
4. count = (1, 1, 1).
5. Minimum margin: min S / 3 = **1/3**.
6. Update q. The factors are (0.6065, 0.6065, 1.6487):

|                   | ex. 1      | ex. 2      | ex. 3      | sum    |
| ----------------- | ---------- | ---------- | ---------- | ------ |
| old q             | 0.4223     | 0.4223     | 0.1554     |        |
| factor            | 0.6065     | 0.6065     | 1.6487     |        |
| old q × factor    | 0.2561     | 0.2561     | 0.2561     | 0.7684 |
| **new q** (÷ sum) | **0.3333** | **0.3333** | **0.3333** | 1      |

Every example has the same score, so q is uniform again. The game ends here because T = 3.

#### Result

| Round | Stump chosen | S after the round | Minimum margin |
| ----- | ------------ | ----------------- | -------------- |
| 1     | stump 1      | (-1, +1, +1)      | -1             |
| 2     | stump 2      | (0, 0, +2)        | 0              |
| 3     | stump 3      | (+1, +1, +1)      | 1/3            |

The vote is count / T = (1/3, 1/3, 1/3), with minimum margin 1/3. This equals the LP optimum γ* = 1/3 and the LP's p*.
Check: (Mp)ᵢ = S[i] / 3 = 1/3 for every example.

**To see the LP and the repeated game side by side on the 3×3 example, run `experiments/01_toy_lp_vs_game.py`: the LP gives γ\* = 1/3 directly, and the game's minimum margin reaches 1/3 after 3 rounds.**
**Run the toy experiment:** `$env:PYTHONPATH="src"; python experiments/01_toy_lp_vs_game.py`

# The digits data

## The images

We use the digits dataset from scikit-learn. Each image is an 8×8 grid of pixels,
and each pixel is a brightness number from 0 (blank) to 16 (darkest ink). An image is therefore a list of 64 numbers.

We keep only the digits 3 and 8, which gives 357 images (183 threes and 174 eights).
The labels are y = +1 for the digit 8 and y = -1 for the digit 3.

The images are split randomly into 249 training images and 108 test images,
with the same proportion of 3s and 8s in both groups (`load_digits_38` in `src/zsboost/data.py`).
The training images are used to build the game matrix and to play the game.
The test images are held out: they are used only to measure accuracy on images that the vote has never seen.

## The stumps

A stump looks at a single pixel and asks: is its brightness at least 8?
If yes it predicts +1 (the digit 8), otherwise -1 (the digit 3).
The 64 pixels give 64 stumps.

We also include the opposite of every stump (it predicts -1 where the original predicts +1, and the other way round).
So there are 64 × 2 = 128 stumps:

- stumps 0 to 63: "pixel ≥ 8 means 8",
- stumps 64 to 127: the twins, "pixel ≥ 8 means 3".

On every image exactly one of a stump and its twin is correct, so their entries in M are always opposite (+1 and -1).
This is built by `stump_predictions` in `src/zsboost/stumps.py`.

## The game matrix M

For a training image x_i with label y_i and a stump h_j, the entry of the matrix is

```
M[i][j] = y_i * h_j(x_i)
```

so it is +1 if the stump classifies the image correctly and -1 otherwise.
The rows of M are the 249 training images and the columns are the 128 stumps, so M is a 249 × 128 matrix with entries +1 and -1.

**It is built by `build_M` in `src/zsboost/stumps.py`. The matrix used by the experiments is stored in `results/data/M_train.npy`, and `tests/test_data_stumps.py` checks that it is exactly what `build_M` produces.**

Two facts about this matrix:

- The best single stump (stump 42, "pixel 42 ≥ 8") is correct on 83.9% of the training images.
- Every stump has a twin with exactly opposite entries, so the uniform vote has margin exactly 0 on every image.
  The best worst-case margin γ\* is therefore at least 0.

To get the one-shot LP value on the digits matrix, run `experiments/02_digits_lp_value.py`: it solves the LP on `results/data/M_train.npy` and prints γ\*, which should be about 0.0729.

### Experiment 3: the repeated game against the LP value (`experiments/03_digits_lp_vs_game_plotting.py`)

This script plays the repeated game on the 249 × 128 digits training matrix for T = 1000 rounds,
records the minimum margin of the vote after every round, and plots it against the LP optimum γ\* = 0.0729 (computed with `solve_lp`).

Run it with `$env:PYTHONPATH="src"; python experiments/03_digits_lp_vs_game_plotting.py`.
It prints the learning rate (0.1050), the final minimum training margin (0.0640) and the gap to the LP value (0.0089).

**The learning rate.** We use η = √(2 ln n / T) ≈ 0.105, with n = 249 images and T = 1000 rounds.
It comes from Theorem 4, which bounds the gap between the game's minimum margin and γ\* by

```
(ln n) / (η T)  +  η / 2
```

The first term shrinks when η is larger (the tester reacts faster); the second grows with η (the tester overreacts).
The two terms are equal when η = √(2 ln n / T), which minimises the sum, and then the gap is at most √(2 ln n / T) ≈ 0.105.

**The plot** is saved as `results/figures/digits_convergence.png`: the game's minimum training margin against the round number,
with the LP optimum as a red dashed line.

The margin starts at -1, becomes positive after about 150 rounds, approaches γ\* from below, and ends at 0.064, only 0.009 below it.
This is far smaller than the worst-case bound of 0.105.

## Experiment 4: Accuracy of the vote

**File:** `experiments/04_test_accuracy.py`
**Run:** `python experiments/04_test_accuracy.py` (with `PYTHONPATH=src`)

This experiment checks if the vote is really good at telling 3 from 8, not only on the training images but also on new ones.

It loads the saved data from `results/data/`, plays a fresh repeated game for each number of rounds T in 10, 20, 50, 100, 200, 500, 1000, 2000, 5000 (with η = √(2 ln n / T)), and measures each final vote on the 249 training images and the 108 test images. It saves a table and a plot in `results/figures/`.

### The table (`results/figures/accuracy_table.txt`)

Each row is one vote. The columns are:

- **min_margin**: the margin of the worst training image (positive means every training image is correct)
- **train_acc**: fraction of the 249 training images classified correctly
- **test_acc**: fraction of the 108 test images classified correctly
- **stumps**: how many of the 128 stumps have nonzero weight

The table is in results/figures/accuracy_table.txt

**Results:**

- Voting beats a single stump: test accuracy goes from 0.889 to about 0.96–0.98.
- The uniform vote is a coin flip (0.49), because each stump is cancelled by its twin.
- The game's minimum margin climbs from −0.20 to 0.0688, close to the LP value γ\* = 0.0729, which no vote can beat.
- Once the minimum margin is above 0, every training image is correct (train_acc = 1.0000).

**_<ins>So the answer to the project's first question is yes: a vote can be positive on every example.</ins>_**

### The plot (`results/figures/accuracy_vs_rounds.png`)

The x-axis is the number of rounds T (log scale).

**Left panel:** minimum training margin of the game's vote. It rises toward the red dashed line (the LP optimum γ\*) and crosses 0 between T=20 and T=50, the point from which every training image is classified correctly. This repeats the curve of experiment 3, using a separate run for each T.

**Right panel:** training accuracy (blue) and test accuracy (orange).

- Training accuracy reaches 1.0 from T=50 and stays there.
- Test accuracy settles at 0.963 (104 of 108 images) from T=200, the same as the LP vote.
- The early ups and downs of the test line are 1 to 3 images out of 108 (one image is about 0.9%), so they are noise and should not be used to choose T.

**Takeaway:** more rounds make the _margin_ better, which is what the game optimises. Accuracy is a side effect, and it is already good after about 50 rounds.

## Optional investigation: a contradictory image

### The question

What happens if the training set contains the **same image twice with opposite labels**? We copy one training image, give the copy the opposite label, and ask three things:

1. What must happen to the best minimum margin γ\*?
2. Can we predict the LP value before computing it?
3. Where does the repeated game put its weight?

The copy has the same stump predictions but the opposite label, so its row in M is minus the original row. For every stump, one of the two copies is right and the other is wrong, so no vote can be right on both.

### The prediction

**γ\* = 0 exactly** (Theorem 6).

- **At most 0:** the two copies have opposite margins, so for any vote one of them is 0 or less.
- **At least 0:** every stump has a flipped twin, so the uniform vote has margin 0 on every image (Theorem 3).

So the best minimum margin drops from 0.0729 (clean) to 0. By Theorem 2 this is the case where the tester wins: putting weight ½ on each copy makes every stump's payoff 0. We therefore expect the repeated game to put almost all of the tester's weight on the two copies, and its minimum margin to approach 0 from below without ever becoming positive.

### Files for this part

| File                                       | What it does                                                                                                                                                                                          |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `theorems/Theorem6.pdf`                    | proof that a contradictory pair makes γ\* = 0                                                                                                                                                         |
| `tests/test_contradictory.py`              | checks on the 3×3 matrix (and on the digits matrix) that adding a flipped copy of a row makes the LP value exactly 0                                                                                  |
| `experiments/05_contradictory_lp_value.py` | adds the flipped copy of one training image, solves the primal LP (voter) and the dual LP (tester) for the clean and the contradictory matrix, and checks that the two values are equal in both cases |
| `experiments/06_contradictory_game.py`     | plays the repeated game on the clean and on the contradictory matrix and draws the plot: minimum margin against the rounds for both, and the tester's weight on the two copies                        |
| `results/figures/contradictory_game.png`   | the plot made by experiment 6                                                                                                                                                                         |

### How to run

```
PYTHONPATH=src python experiments/05_contradictory_lp_value.py
PYTHONPATH=src python experiments/06_contradictory_game.py
pytest tests/test_contradictory.py
```

### Experiment 6: the repeated game on the contradictory matrix

**File:** `experiments/06_contradictory_game.py`
**Run:** `PYTHONPATH=src python experiments/06_contradictory_game.py`

This experiment checks the prediction above by playing the repeated game, not by solving the LP.

It copies image 0 with the opposite label (a new row equal to minus row 0 of M), which gives a 250 × 128 matrix. It then plays the game for T = 1000 rounds on both the clean and the contradictory matrix, with η = √(2 ln n / T) in each case. It saves the plot in `results/figures/contradictory_game.png` and the numbers in `results/figures/contradictory_game_summary.txt`.

**Results:**

|                                 | clean  | contradictory |
| ------------------------------- | ------ | ------------- |
| LP value γ\*                    | 0.0729 | 0.0000        |
| game minimum margin at T = 1000 | 0.0640 | 0.0000        |
| gap to the LP value             | 0.0089 | 0.0000        |
| test accuracy of the final vote | 0.9630 | 0.9722        |

- The Theorem 4 bound on the gap is 0.1051, so the game stays far inside it.
- The tester puts 0.9933 of its weight on the two copies (0.4967 each). A uniform weight would give them 0.0080 together. The other 248 images share the remaining 0.0067.
- In the clean run the largest single weight is 0.1112.
- The test accuracy differs by 1 image out of 108, so that difference is noise.

### The plot (`results/figures/contradictory_game.png`)

**Left panel:** minimum training margin against the round, for the clean data (blue) and the contradictory data (orange). The dashed lines are the two LP values, 0.0729 and 0.

- Both curves start at −1 and rise together for the first 100 rounds or so.
- The blue curve then keeps rising towards 0.0729.
- The orange curve flattens at 0 from about round 150 to 200, and never becomes positive. The two copies always have margins that add up to 0, so the smaller one is at most 0.

**Right panel:** the tester's final weight on each of the 250 rows of the contradictory matrix. The two copies are red.

- Almost all of the weight sits on the two red bars.
- No stump can be right on both copies, so the tester keeps pushing on them, and the other images are almost ignored.

**Takeaway:** one contradictory pair is enough to remove the guarantee that some vote is correct on every training image (γ\* = 0), and the game puts almost all its attention on that pair. It barely changes the test accuracy. This confirms the prediction and Theorem 6.
## Extension: guess a handwritten 3 or 8 (Experiment 7)

This is an extra beyond the project brief. It takes **one photo or scan of a handwritten 3 or 8** and guesses which digit it is, using the best vote from the LP (the one with the largest minimum margin, γ* = 0.0729).

### How it works

1. **Photo to 8x8 numbers** (`src/zsboost/preprocess.py`). The scikit-learn digits are 8x8 grids with values 0 to 16, where ink is high and paper is 0. The code does the same to any picture: it puts a transparent background on white paper, flips the colours if the ink is dark, crops to the digit, centres it in a square, shrinks it to 8x8 and scales the strongest pixel to 16.
2. **Vote** (`experiments/07_predict_my_digit.py`). The 128 stumps (64 pixels, both directions, threshold 8) vote with the LP weights p. The score is the weighted vote, between -1 and +1.
3. **Answer.** A positive score means **8** and a negative score means **3**. The further from 0, the more the stumps agree. A score of exactly 0 counts as 8, the same rule as in `metrics.py`.

### How to run

Needs Pillow (once): `pip install pillow`

1. Make a folder `my_digits/` at the top of the repo and put your pictures in it (`.jpg`, `.jpeg` or `.png`; any file name works). The folder is in `.gitignore`, so photos are not pushed.
2. Run from the repo root (PowerShell):

```
$env:PYTHONPATH="src"; python experiments/07_predict_my_digit.py
```

It prints, for each picture, the 8x8 grid the stumps see (`#` = pixel at least 8), the score and the prediction, then a summary list at the end.

To check the pipeline without any photo:

```
$env:PYTHONPATH="src"; python experiments/07_predict_my_digit.py --demo
```

This draws each of the 108 test digits as a 200x200 picture and sends it through the same steps. It gives **0.963**, the same as the direct test accuracy, so the photo step loses nothing on clean pictures.
### Limits

- The model has only ever seen **3 and 8**. Any other digit will still be labelled 3 or 8.
- Each stump looks at one fixed pixel, so a digit that is off-centre, tilted or very small can fail.
- For best results: thick dark pen, plain white paper, one digit per picture, digit filling most of the frame.
