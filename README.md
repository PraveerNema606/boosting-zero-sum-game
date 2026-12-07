# Boosting-zero-sum-game
## Some basic definitions used in project:
**Stump:** A very simple classifier. It looks at one yes/no test (for example, "is this pixel bright?") and predicts +1 or -1.

**Vote p:** A weight `p_j` for every stump, with `p_j >= 0` and `p_1 + ... + p_m = 1`. It is a probability vector: it says how much we trust each stump.

**Game matrix M:** One row per example and one column per stump: 
- `M_ij = +1` means stump j is correct on example i.
- `M_ij = -1` means stump j is wrong on example i.
- 
**Margin.** The margin of example i under the vote p is

    (Mp)_i = sum over j of M_ij * p_j

It is the weighted total of "correct (+1) or wrong (-1)" for that example.
- Margin > 0: the vote classifies example i correctly.
- Margin < 0: the vote gets example i wrong.
  
**Question of the project.** Is there a vote p for which the minimum margin is positive, so that the vote is correct on every example?
