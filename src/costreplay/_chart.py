"""Draw the demo chart as an SVG file, without a plotting library."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

from .forecasts import ReliabilityBin

_WIDTH, _HEIGHT = 980, 480
_TEXT, _MUTED, _GRID, _SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
_FORECAST_COLOURS = ("#257de0", "#f47230")
_EQUITY_COLOURS = ("#00806a", "#b06f00", "#6a4ce2")


@dataclass(frozen=True, slots=True)
class _Panel:
    """A plot area on the page, and the data range it shows."""

    left: float
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    top: float = 104
    width: float = 360
    height: float = 300

    def x(self, value: float) -> float:
        low, high = self.x_range
        return self.left + self.width * (value - low) / (high - low)

    def y(self, value: float) -> float:
        low, high = self.y_range
        return self.top + self.height * (high - value) / (high - low)


def draw(
    reliability: Mapping[str, Sequence[ReliabilityBin]],
    equity: Mapping[str, Sequence[float]],
    note: str,
) -> str:
    """Return one SVG: reliability of two forecasts, and account value at three cost levels."""
    body = [
        f'<rect width="{_WIDTH}" height="{_HEIGHT}" rx="8" fill="{_SURFACE}"/>',
        *_draw_reliability(reliability),
        *_draw_equity(equity),
        _text(_WIDTH / 2, _HEIGHT - 14, note, colour=_MUTED, anchor="middle", size=12),
    ]
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {_HEIGHT}" '
            f'width="{_WIDTH}" height="{_HEIGHT}" role="img" '
            'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif">',
            f"<title>{escape(note)}</title>",
            *body,
            "</svg>\n",
        ]
    )


def _draw_reliability(series: Mapping[str, Sequence[ReliabilityBin]]) -> list[str]:
    panel = _Panel(left=72, x_range=(0.0, 1.0), y_range=(0.0, 1.0))
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    parts = _frame(panel, "What was said, and what happened", list(series), _FORECAST_COLOURS)
    parts += _y_axis(panel, [(t, f"{t:.0%}") for t in ticks], "how often the price rose")
    parts += _x_axis(panel, [(t, f"{t:.0%}") for t in ticks], "what the forecast said")
    parts.append(_line([(panel.x(0), panel.y(0)), (panel.x(1), panel.y(1))], _MUTED, dashed=True))
    parts.append(
        _text(panel.x(0.9), panel.y(0.94), "well calibrated", colour=_MUTED, anchor="end", size=12)
    )
    largest = max(b.count for table in series.values() for b in table)
    for table, colour in zip(series.values(), _FORECAST_COLOURS, strict=True):
        points = [(panel.x(b.mean_forecast), panel.y(b.observed_rate)) for b in table]
        parts.append(_line(points, colour))
        for (x, y), row in zip(points, table, strict=True):
            radius = 4 + 5 * math.sqrt(row.count / largest)
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{colour}" '
                f'stroke="{_SURFACE}" stroke-width="2"/>'
            )
    return parts


def _draw_equity(series: Mapping[str, Sequence[float]]) -> list[str]:
    values = [v for curve in series.values() for v in curve]
    ticks = _round_ticks(min(values), max(values))
    days = len(next(iter(series.values()))) - 1
    panel = _Panel(left=540, x_range=(0.0, days), y_range=(ticks[0], ticks[-1]))
    parts = _frame(panel, "The same trades at different costs", list(series), _EQUITY_COLOURS)
    parts += _y_axis(panel, [(t, _dollars(t)) for t in ticks], "account value")
    parts += _x_axis(panel, [(d, f"{d:,.0f}") for d in (0, days / 2, days)], "simulated days")

    start = next(iter(series.values()))[0]
    parts.append(
        _line([(panel.x(0), panel.y(start)), (panel.x(days), panel.y(start))], _MUTED, dashed=True)
    )
    step = max(1, days // 400)
    ends: list[float] = []
    for curve, colour in zip(series.values(), _EQUITY_COLOURS, strict=True):
        shown = [*range(0, days, step), days]
        parts.append(_line([(panel.x(d), panel.y(curve[d])) for d in shown], colour))
        ends.append(panel.y(curve[-1]))
    label_y = -math.inf
    for y, curve in sorted(zip(ends, series.values(), strict=True), key=lambda end: end[0]):
        label_y = max(y, label_y + 16)
        parts.append(_text(panel.left + panel.width + 6, label_y + 4, _dollars(curve[-1]), size=12))
    return parts


def _frame(panel: _Panel, title: str, names: Sequence[str], colours: Sequence[str]) -> list[str]:
    parts = [_text(panel.left, 36, title, size=16, weight=600)]
    x = panel.left
    for name, colour in zip(names, colours, strict=True):
        parts.append(f'<rect x="{x:.1f}" y="56" width="14" height="4" rx="2" fill="{colour}"/>')
        parts.append(_text(x + 20, 63, name, size=13))
        x += 40 + 6.5 * len(name)
    return parts


def _y_axis(panel: _Panel, ticks: Sequence[tuple[float, str]], title: str) -> list[str]:
    parts = [_text(panel.left, panel.top - 9, title, colour=_MUTED, size=12)]
    for value, label in ticks:
        y = panel.y(value)
        parts.append(
            f'<line x1="{panel.left:.1f}" x2="{panel.left + panel.width:.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}" stroke="{_GRID}"/>'
        )
        parts.append(_text(panel.left - 8, y + 4, label, colour=_MUTED, anchor="end", size=12))
    return parts


def _x_axis(panel: _Panel, ticks: Sequence[tuple[float, str]], title: str) -> list[str]:
    bottom = panel.top + panel.height
    parts = [
        _text(panel.x(value), bottom + 18, label, colour=_MUTED, anchor="middle", size=12)
        for value, label in ticks
    ]
    middle = panel.left + panel.width / 2
    return [*parts, _text(middle, bottom + 38, title, colour=_MUTED, anchor="middle", size=12)]


def _line(points: Sequence[tuple[float, float]], colour: str, *, dashed: bool = False) -> str:
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    style = 'stroke-width="1.5" stroke-dasharray="6 4"' if dashed else 'stroke-width="2"'
    return (
        f'<polyline points="{path}" fill="none" stroke="{colour}" {style} '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: int,
    colour: str = _TEXT,
    anchor: str = "start",
    weight: int = 400,
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{colour}" text-anchor="{anchor}">{escape(content)}</text>'
    )


def _dollars(value: float) -> str:
    return f"-${-value:,.0f}" if round(value) < 0 else f"${value:,.0f}"


def _round_ticks(low: float, high: float) -> list[float]:
    """About five evenly spaced round numbers that cover the range from low to high."""
    rough = (high - low) / 4 or 1.0
    scale = 10.0 ** math.floor(math.log10(rough))
    step = next(m * scale for m in (1, 2, 5, 10) if m * scale >= rough)
    first, last = math.floor(low / step), math.ceil(high / step)
    return [i * step for i in range(first, last + 1)]
