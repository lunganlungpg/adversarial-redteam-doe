![adversarial-redteam-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/adversarial-redteam-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/adversarial-redteam-doe/actions/workflows/tests.yml)

Layouts are usually tested on simulated friendly noise. This package gives them an opponent. It takes your layout and your analysis and finds the smooth field trend, the lost plots and the error correlation that hurt most, and shows them on a map of the field. Then the designer may answer.

**[Attack your layout in the browser](https://lunganlungpg.github.io/adversarial-redteam-doe/)** · [Maths](docs/methods.md)

![The worst trend for three layouts with the same treatments](assets/attack.svg)

The worst smooth trend for three layouts of six treatments in four blocks. Bold: the two equal treatments that then look most different.

## Quick start

```bash
git clone https://github.com/lunganlungpg/adversarial-redteam-doe
cd adversarial-redteam-doe
pip install -e ".[dev]"
pytest
redteam examples/layout.csv --html report.html     # your layout: a CSV file that looks like the field
redteam examples/layout.csv --harden better.csv    # and a layout that is harder to attack
python examples/run.py                             # rebuilds results/ and assets/, a few seconds
```

```python
import redteam as R

trial = R.Trial.of(["ABCDEF", "DAFBCE", "CEBFAD", "FDAEBC"], blocks="rows")
for a in R.red_team(trial, strength=2, reach=3, lost=2):
    print(f"{a.harm:.2f}  {a.name}: {a.words}")

worst = R.trend(trial)
print("false alarms with this trend:", trial.false_alarms(worst.field))
print(R.harden(trial).grid)  # exchange plots within blocks until the worst trend is small
```

## What came out

Six treatments, four blocks, trends up to 2 plot standard deviations. Averages for the random and the hardened layouts.

| Layout | Worst smooth trend, standard errors | False alarms of the F test | Worst known pattern, standard errors | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Same order in all blocks | 3.2 | 75 % | 2.8 | 55 % |
| Shifted by two in each block | 1.2 | 1 % | 2.8 | 91 % |
| Random blocks | 1.8 | 7 % | 2.4 | 11 % |
| Hardened | 0.7 | 3 % | 2.5 | 14 % |

- **Friendly noise hides most of the danger.** A typical random trend of the same strength does 22 % of the possible harm. The worst of 10 000 random ones still reaches only 71 %.
- **No neural network is needed as an opponent.** For every least-squares analysis the worst trend has an exact formula. An opponent that learns by trial and error finds the same trend, only slower. It is included for analyses without a formula: adjusting for neighbouring plots lowered the worst bias that it could find by about 40 %.
- **Hardening works, but only against what you prepared for.** It cuts the harm of smooth trends to a third. Against rough trends that change from plot to plot it is only 28 % better than random blocks, and against a tractor lane it gives no protection at all.
- **The best defence is a random draw from good layouts.** Against an opponent who knows how you design, but not which layout you drew, a mixture of hardened layouts does 4 to 32 % better than the best single one.
- **Plain random blocks are not that mixture.** They leave about 3 to 4 times as much smooth trend in the treatment differences. What they protect is something else: with random blocks the trend also raises the error estimate, so the test stays honest for every pattern, on average.

The game in numbers (root mean squared wrong difference for a trend of strength 1):

| Treatments × blocks | Random blocks | Best single layout | Best mixture | The opponent can force |
| --- | ---: | ---: | ---: | ---: |
| 4 × 4 | 0.27 | 0.097 | 0.069 | 0.066 |
| 6 × 4 | 0.32 | 0.103 | 0.081 | 0.078 |
| 5 × 5 | 0.26 | 0.091 | 0.062 | 0.059 |
| 8 × 4 | 0.35 | 0.127 | 0.090 | 0.086 |
| 12 × 3 | 0.43 | 0.164 | 0.157 | 0.149 |

```mermaid
flowchart LR
  L[Layout and analysis] --> O[Opponent]
  O --> T[Worst smooth trend] & K[Known patterns] & P[Lost plots] & C[Correlated errors]
  T & K & P & C --> R[Attack report with maps]
  T --> D[Designer exchanges plots] --> L
```

## Limits

- The worst case is a warning, not a forecast. Use a strength and a smoothness that fit your fields.
- The opponent's attacks come one at a time, not combined.
- The last column of the game is found by a search. It is a very good lower bound, but not proven.
- `harden` and `play` need complete blocks in rows. The attacks work for any rectangular layout, also with missing plots.
- A hardened layout is no longer a random one. For a test with exact validity, randomise.

## References

- Fan, K. (1953). Minimax theorems. *Proceedings of the National Academy of Sciences* 39, 42–47.
- Li, K.-C. (1983). Minimaxity for randomized designs: some general results. *Annals of Statistics* 11, 225–239.
- Wu, C. F. (1981). On the robustness and efficiency of some randomized designs. *Annals of Statistics* 9, 1168–1177.
- Papadakis, J. S. (1937). Méthode statistique pour des expériences sur champ. *Bulletin de l'Institut d'Amélioration des Plantes à Salonique* 23.
- Arora, S., Hazan, E. and Kale, S. (2012). The multiplicative weights update method. *Theory of Computing* 8, 121–164.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
