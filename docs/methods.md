# Methods

## 1. The trial

$n$ plots with errors $e \sim N(0, I)$ (the plot standard deviation is the unit), $v$ treatments, and blocks $Z$ that the analysis removes. $Q = I - P_Z$. Least squares gives the centred effects

$$\hat\tau = A y, \qquad A = (X^\top Q X)^{+} X^\top Q .$$

Suppose there is a trend $f$ in the field that the analysis does not know: $y = X\tau + Z\beta + f + e$. The effects are then wrong by $A f$, whatever $\tau$ and $\beta$ are.

## 2. The worst smooth trend

**Budget.** Let $G$ be the Matérn 5/2 kernel over the plots, $G_{ij} = (1 + d + d^2/3)e^{-d}$ with $d = \sqrt5\thinspace |x_i - x_j|/\rho$. The opponent may use every trend with

$$f^\top G^{-1} f \le s^2 .$$

$\rho$ (`reach`) says how smooth trends must be. Because $G_{ii} = 1$, no plot deviates by more than $s$: $|f_i| = |\langle f, G_{\cdot i}\rangle| \le s\sqrt{G_{ii}}$.

**Solution.** For the difference $a^\top f$ with $a = A^\top(e_i - e_j)$, the Cauchy–Schwarz inequality gives

$$\max_f a^\top f = s\sqrt{a^\top G a} \quad\text{at}\quad f = \frac{s\thinspace  G a}{\sqrt{a^\top G a}} .$$

The attack takes the pair for which this is largest relative to the standard error of the difference. So a neural network is not needed as an opponent: for every linear analysis the worst case is a formula.

*Two readings.* $s^2 a^\top G a$ is also the variance of $a^\top f$ if $f$ is a random field with covariance $s^2G$. The worst case over the ball with radius $s$ is as large as one standard deviation of this random field, in the direction that hurts most.

**False alarms.** With the worst trend added and no treatment effects, the usual F test is simulated 20 000 times.

## 3. The other attacks

- *Known trouble:* slopes, border plots, every second to sixth row or column, and spots, each with a range from $-s/2$ to $s/2$. They need not be smooth.
- *Lost plots:* all sets of $m$ plots, or greedy if there are more than 20 000. *Lost patch:* all positions of a rectangle. Harm: how much wider the interval of the worst difference becomes. Infinite, if a difference can no longer be estimated.
- *Correlated errors:* AR(1) along rows and columns, both between 0 and 0.9. Harm: true standard error divided by the average stated one, minus 1.

The harms are put on one list for convenience. A bias of one standard error and an interval that is twice as wide are not the same thing.

**Any analysis.** `black_box` attacks a function that returns one effect per treatment. It sees nothing but these numbers and improves its trend by an evolution strategy. On a linear analysis it reaches the exact solution to within a few percent, which is tested.

## 4. The game

The designer wants a small mean squared bias over all pairs. With centred effects,

$$\frac{1}{\binom v2} \sum_{i<j} (\hat\tau_i - \hat\tau_j)^2 = f^\top M f, \qquad M = \frac{2}{v-1} A^\top A .$$

For one layout $d$ that the opponent knows, the worst case is $\lambda_{\max}(G^{1/2} M_d G^{1/2})$. `harden` lowers it by exchanging plots within blocks.

If the designer draws the layout from a distribution $p$ and the opponent only knows $p$, the expected harm is $f^\top (\sum_d p_d M_d) f$, with worst case $\lambda_{\max}(G^{1/2} \sum_d p_d M_d\thinspace  G^{1/2})$. This is a two-player zero-sum game, and since the largest eigenvalue is convex, drawing from several layouts is never worse than the best single one.

- *Uniform random blocks:* $\mathrm E(M) = \tfrac{2}{(v-1) b^2}\thinspace  Q$, because $\mathrm{E}(X X^\top)$ within a block is exchangeable. (Trace: $\mathrm{tr}\thinspace A^\top A = (v-1)/b$ and $\mathrm{tr}\thinspace Q = b(v-1)$.)
- *Best mixture:* both sides play in turns. The opponent holds a density matrix $S \succeq 0$, $\mathrm{tr}\thinspace S = 1$, updated by matrix multiplicative weights, $S \propto \exp(\eta \sum_t G^{1/2} M_{d_t} G^{1/2})$. The designer answers with a layout that minimises $\mathrm{tr}(G^{1/2} M_d G^{1/2} S)$. The average of the designer's layouts gives an upper bound for the value of the game. The best answer to the opponent's average $\bar S$ gives a lower bound. That answer is found by exchanges, not by trying all layouts, so the lower bound is numerical, not proven.
