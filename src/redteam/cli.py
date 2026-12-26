"""redteam layout.csv [--blocks rows] [--strength 2] [--reach 3] [--html report.html] [--harden better.csv]"""

import argparse
import sys
from pathlib import Path

from .attacks import red_team, trend
from .game import harden
from .layout import Trial
from .report import html


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="redteam", description=__doc__)
    p.add_argument("layout", help="CSV file that looks like the field, one cell per plot")
    p.add_argument("--blocks", default="rows", choices=["rows", "columns", "both", "none"])
    p.add_argument(
        "--strength", type=float, default=2.0, help="largest trend, plot standard deviations"
    )
    p.add_argument("--reach", type=float, default=3.0, help="smoothness of the trend, in plots")
    p.add_argument("--lost", type=int, default=2, help="number of plots that may be lost")
    p.add_argument("--html", help="write a report with maps to this file")
    p.add_argument("--harden", help="exchange plots within blocks and write the better layout here")
    a = p.parse_args(argv)
    try:
        t = Trial.read(a.layout, a.blocks)
        found = red_team(t, a.strength, a.reach, a.lost)
        better = harden(t, a.reach) if a.harden else None
    except (OSError, ValueError) as e:
        p.error(str(e))
    for x in found:
        print(f"{x.harm:6.2f}  {x.name}: {x.words}. Worst pair {x.pair[0]} - {x.pair[1]}")
    if a.html:
        Path(a.html).write_text(html(t, found), encoding="utf8")
        print("report:", a.html)
    if better:
        old, new = (trend(x, a.strength, a.reach).harm for x in (t, better))
        better.write(a.harden)
        print(f"hardened: the worst trend does {new:.2f} instead of {old:.2f}, see {a.harden}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
