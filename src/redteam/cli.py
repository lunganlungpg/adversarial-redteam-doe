"""redteam layout.csv [--blocks rows] [--strength 2] [--reach 3] [--html report.html]"""

import argparse
import sys
from pathlib import Path

from .attacks import red_team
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
    a = p.parse_args(argv)
    t = Trial.read(a.layout, a.blocks)
    found = red_team(t, a.strength, a.reach, a.lost)
    for x in found:
        print(f"{x.harm:6.2f}  {x.name}: {x.words}. Worst pair {x.pair[0]} - {x.pair[1]}")
    if a.html:
        Path(a.html).write_text(html(t, found), encoding="utf8")
        print("report:", a.html)
    return 0


if __name__ == "__main__":
    sys.exit(main())
