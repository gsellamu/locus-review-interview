"""Dependency-free charting: ASCII (for Markdown/terminal) + inline SVG (for HTML).

No matplotlib/numpy required, so the harness runs anywhere the app runs. If you
*want* PNGs, matplotlib is detected and used by report.py as an optional extra.
"""

from __future__ import annotations

_BLOCKS = " ▁▂▃▄▅▆▇█"


def ascii_bar(value: float, width: int = 40, vmax: float = 1.0) -> str:
    """A horizontal bar like ``████████░░░░`` scaled to ``vmax``."""
    if vmax <= 0:
        return "░" * width
    filled = int(round((value / vmax) * width))
    filled = max(0, min(width, filled))
    return "█" * filled + "░" * (width - filled)


def ascii_histogram(counts: list[int], n_bins: int | None = None) -> str:
    """Vertical-ish ASCII histogram of confidence-bin counts over [0, 1]."""
    n_bins = n_bins or len(counts)
    vmax = max(counts) if counts else 0
    lines = []
    for i, c in enumerate(counts):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        bar = ascii_bar(c, width=40, vmax=vmax or 1)
        lines.append(f"  [{lo:.1f}-{hi:.1f}) {bar} {c}")
    return "\n".join(lines)


def sparkline(values: list[float]) -> str:
    """Compact unicode sparkline for a trend series."""
    nums = [v for v in values if v is not None]
    if not nums:
        return ""
    lo, hi = min(nums), max(nums)
    span = (hi - lo) or 1.0
    out = []
    for v in values:
        idx = int(round((v - lo) / span * (len(_BLOCKS) - 1)))
        out.append(_BLOCKS[max(0, min(len(_BLOCKS) - 1, idx))])
    return "".join(out)


# --------------------------------------------------------------------------- #
# Inline SVG (self-contained, embeds directly in the HTML report)
# --------------------------------------------------------------------------- #
def svg_bar_chart(
    counts: list[int], title: str, width: int = 520, height: int = 220
) -> str:
    n = len(counts)
    if n == 0:
        return f"<svg width='{width}' height='40'><text x='8' y='24'>{title}: no data</text></svg>"
    pad = 30
    plot_w = width - 2 * pad
    plot_h = height - 2 * pad
    vmax = max(counts) or 1
    bar_w = plot_w / n
    rects = []
    for i, c in enumerate(counts):
        h = (c / vmax) * plot_h
        x = pad + i * bar_w
        y = pad + (plot_h - h)
        label = f"{i / n:.1f}"
        rects.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w * 0.85:.1f}' height='{h:.1f}' "
            f"fill='#4c78a8'></rect>"
            f"<text x='{x + bar_w * 0.42:.1f}' y='{height - pad + 14:.0f}' font-size='9' "
            f"text-anchor='middle'>{label}</text>"
            f"<text x='{x + bar_w * 0.42:.1f}' y='{y - 3:.1f}' font-size='9' "
            f"text-anchor='middle'>{c}</text>"
        )
    return (
        f"<svg width='{width}' height='{height}' xmlns='http://www.w3.org/2000/svg'>"
        f"<text x='{pad}' y='18' font-size='13' font-weight='bold'>{title}</text>"
        f"<line x1='{pad}' y1='{height - pad}' x2='{width - pad}' y2='{height - pad}' "
        f"stroke='#888'></line>"
        + "".join(rects)
        + "</svg>"
    )


def svg_line_chart(
    series: dict[str, list[float]], title: str, width: int = 520, height: int = 240
) -> str:
    """Overlaid line series (e.g. accuracy, mean-confidence, ECE across runs)."""
    pad = 36
    plot_w = width - 2 * pad
    plot_h = height - 2 * pad
    all_vals = [v for s in series.values() for v in s if v is not None]
    if not all_vals:
        return f"<svg width='{width}' height='40'><text x='8' y='24'>{title}: no data</text></svg>"
    lo, hi = min(all_vals), max(all_vals)
    span = (hi - lo) or 1.0
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2"]
    paths = []
    legend = []
    for idx, (name, vals) in enumerate(series.items()):
        clean = [v for v in vals if v is not None]
        if len(clean) < 1:
            continue
        n = len(vals)
        step = plot_w / max(1, n - 1)
        pts = []
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = pad + i * step
            y = pad + plot_h - ((v - lo) / span) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        color = colors[idx % len(colors)]
        if len(pts) >= 2:
            paths.append(
                f"<polyline fill='none' stroke='{color}' stroke-width='2' "
                f"points='{' '.join(pts)}'></polyline>"
            )
        elif pts:
            x, y = pts[0].split(",")
            paths.append(f"<circle cx='{x}' cy='{y}' r='3' fill='{color}'></circle>")
        legend.append(
            f"<text x='{pad + idx * 130}' y='{height - 6}' font-size='10' fill='{color}'>"
            f"■ {name}</text>"
        )
    return (
        f"<svg width='{width}' height='{height}' xmlns='http://www.w3.org/2000/svg'>"
        f"<text x='{pad}' y='18' font-size='13' font-weight='bold'>{title}</text>"
        f"<text x='6' y='{pad}' font-size='9'>{hi:.2f}</text>"
        f"<text x='6' y='{pad + plot_h}' font-size='9'>{lo:.2f}</text>"
        f"<line x1='{pad}' y1='{pad + plot_h}' x2='{width - pad}' y2='{pad + plot_h}' "
        f"stroke='#888'></line>"
        + "".join(paths)
        + "".join(legend)
        + "</svg>"
    )
