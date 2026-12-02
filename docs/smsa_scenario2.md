# SMSA for scenario 2

We use the String-Model-based Simulated Annealing (SMSA) of Xiao et al. (2012), *Computers & Operations Research* 39(7), 1419–1431, doi:10.1016/j.cor.2011.08.013.

Code: `src/solver/scenario2/simulated_annealing.py`, function `smsa`.

## Model

The left column is the paper's model (eq. 14–17). The right column is our version for scenario 2. The exchange rules are at the bottom.

![String model, objective and exchange rules](formulation_SA.png)

## What we had to interpret

1. **No fixed vehicle cost.** We drop $F$, as the paper does in its experiments. The tare is included in the cost of every arc.
2. **End of a trip $u_k$.** The paper defines it with $g_i = 1$, but that does not exist after the last trip. We use the next position with $S_i = 0$ instead.
3. **Initial solution.** We use one trip per client: $S_0 = [0, 1, 0, 2, \dots, n, 0]$. This is always feasible, but it adds many spare zeros (m = n vehicles).
4. **Initial temperature (heating).** We make a random walk of 1000 moves in which every neighbour becomes the new current solution. $T_0$ is the largest $|\Delta H|$ between two consecutive solutions; we read "maximum cost deviation" as an absolute value. The cooling phase continues from the end of the walk.
5. **"Success" in the hybrid rule (eq. 18).** We count every move accepted by Metropolis (eq. 19), including the worse moves that are accepted. The paper defines success as *"accepted by the Metropolis algorithm"*.
6. **A level with no successes.** Eq. 18 would divide by 0, so we keep the probabilities of the previous level.
7. **Best solution.** We only store feasible solutions (no trip above capacity), instead of relying on $\omega$ being large enough.
8. **$\omega$.** The paper gives no value. We use, by default, 999 g CO₂ per kg above capacity.
