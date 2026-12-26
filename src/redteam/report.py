"""The attack report as one HTML page."""

from html import escape

import numpy as np

from .attacks import Attack
from .layout import Trial

BLUE, ORANGE = "#257de0", "#e0601f"


def map_svg(t: Trial, a: Attack, cell: int = 44) -> str:
    """The layout with the trend as colour (orange up, blue down) or the lost plots crossed out."""
    R, C = t.shape
    top = np.abs(a.field).max() if a.field is not None else 1
    s = ""
    for i, (r, c) in enumerate(t.places):
        x, y = c * cell, r * cell
        name = escape(t.grid[r][c])
        s += f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="#ecebe6"/>'
        if a.field is not None and top > 0:
            z = a.field[i] / top
            s += (
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="3" '
                f'fill="{ORANGE if z > 0 else BLUE}" opacity="{abs(z) * 0.9:.2f}"/>'
            )
        bold = ' font-weight="700"' if t.grid[r][c] in a.pair else ' opacity="0.65"'
        s += f'<text x="{x + cell / 2}" y="{y + cell / 2 + 5}" text-anchor="middle"{bold}>{name}</text>'
        if i in a.plots:
            s += f'<path d="M{x + 8} {y + 8}l{cell - 16} {cell - 16}m0 -{cell - 16}l-{cell - 16} {cell - 16}" stroke="{ORANGE}" stroke-width="3"/>'
    return f'<svg viewBox="0 0 {C * cell} {R * cell}" style="max-width:{C * cell}px" role="img" aria-label="{escape(a.name)}">{s}</svg>'


def html(t: Trial, attacks: list[Attack]) -> str:
    parts = []
    for a in attacks:
        shown = "breaks the trial" if np.isinf(a.harm) else f"{a.harm:.2f} standard errors"
        extra = ""
        if a.field is not None:
            extra = f" The F test then finds effects that do not exist in {100 * t.false_alarms(a.field):.0f} % of the trials, instead of 5 %."
        parts.append(
            f"<section><h2>{escape(a.name.capitalize())}: {shown}</h2>"
            f"<p>{escape(a.words[0].upper() + a.words[1:])}. Most affected: "
            f"{escape(a.pair[0])} against {escape(a.pair[1])}.{extra}</p>{map_svg(t, a)}</section>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Attack report</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#191919}}
svg{{width:100%;display:block}}h2{{font-size:1.1rem;margin-top:2em}}</style></head><body>
<h1>Attack report</h1><p>{len(t.names)} treatments, {len(t.places)} plots, analysis with blocks: {t.blocks}.
The worst attack comes first. One standard error is the uncertainty that the trial reports anyway.</p>
{"".join(parts)}</body></html>
"""
