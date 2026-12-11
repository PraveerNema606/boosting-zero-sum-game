**Theorem 1 (minimax duality):** The γ LP and its dual have the same optimal value: γ* = t*, i.e. max over p of minᵢ (Mp)ᵢ = min over q of maxⱼ (Mᵀq)ⱼ.

**Theorem 2 (the alternative):** Exactly one of these is true: either some vote is positive on every example, or some weighting of the examples makes every stump's payoff 0 or less. The first case holds exactly when γ\* > 0. 

**Theorem 3 (game value is at least 0):** If every stump's flip is also in the pool, then γ ≥ 0, because the uniform vote gives every image margin exactly 0.

**Theorem 4 (convergence of the repeated game).** With η = √(2 ln n / T), the vote p̄ after T rounds has minimum margin at least γ\* − √(2 ln n / T), where n is the number of examples; so the gap to the LP value shrinks like 1/√T.

**Theorem 5 (complementary slackness):** For optimal p\* and q\*, an image with margin above γ gets weight q\*ᵢ = 0, and a stump with p\*ⱼ > 0 has edge exactly γ. So only the minimum-margin images (support examples) carry weight. 
