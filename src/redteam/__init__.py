"""What would break this layout?"""

from .attacks import (
    Attack,
    black_box,
    correlation,
    describe,
    lost_patch,
    lost_plots,
    named_trend,
    patterns,
    red_team,
    smooth_kernel,
    trend,
)
from .game import bias_matrix, exposure, harden, play
from .layout import Trial
from .report import html, map_svg

__version__ = "0.1.0"
__all__ = [
    "Attack",
    "Trial",
    "bias_matrix",
    "black_box",
    "correlation",
    "describe",
    "exposure",
    "harden",
    "html",
    "lost_patch",
    "lost_plots",
    "map_svg",
    "named_trend",
    "patterns",
    "play",
    "red_team",
    "smooth_kernel",
    "trend",
]
