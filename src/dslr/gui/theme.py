from dataclasses import dataclass, field
from functools import cached_property

import plotly.graph_objects as go


@dataclass(frozen=True)
class SeriesStyle:
    """Black & white identity of a series: grey level + dash + marker + bar pattern."""

    color: str
    dash: str
    symbol: str
    pattern: str


def _run_styles() -> tuple[SeriesStyle, ...]:
    return (
        SeriesStyle("#ffffff", "solid", "circle", ""),
        SeriesStyle("#bdbdbd", "dash", "square", "/"),
        SeriesStyle("#8a8a8a", "dot", "diamond", "\\"),
        SeriesStyle("#ffffff", "dashdot", "triangle-up", "x"),
        SeriesStyle("#bdbdbd", "longdash", "cross", "+"),
        SeriesStyle("#8a8a8a", "solid", "star", "."),
        SeriesStyle("#ffffff", "dot", "hexagon", "-"),
        SeriesStyle("#bdbdbd", "dashdot", "x", "|"),
    )


def _house_styles() -> tuple[SeriesStyle, ...]:
    return (
        SeriesStyle("#ffffff", "solid", "circle", ""),
        SeriesStyle("#bdbdbd", "dash", "square", "/"),
        SeriesStyle("#8a8a8a", "dot", "diamond", "\\"),
        SeriesStyle("#5e5e5e", "dashdot", "triangle-up", "x"),
    )


@dataclass(frozen=True)
class Theme:
    font: str = "Inter, ui-sans-serif, system-ui, sans-serif"
    background: str = "#000000"
    surface: str = "#0a0a0a"
    text: str = "#ffffff"
    muted: str = "#a3a3a3"
    faint: str = "#525252"
    grid: str = "#1c1c1c"
    neutral: str = "#333333"
    runs: tuple[SeriesStyle, ...] = field(default_factory=_run_styles)
    houses: tuple[SeriesStyle, ...] = field(default_factory=_house_styles)

    def run_style(self, slot: int) -> SeriesStyle:
        return self.runs[slot % len(self.runs)]

    def house_style(self, index: int) -> SeriesStyle:
        return self.houses[index % len(self.houses)]

    @property
    def grayscale(self) -> list[list]:
        return [[0, self.surface], [0.5, "#5e5e5e"], [1, self.text]]

    def ramp(self, n: int) -> list[str]:
        """n ordered grey levels, dark to light, all visible on the background."""
        if n == 1:
            return [self.text]
        low, high = 0x45, 0xFF
        return ["#" + f"{round(low + (high - low) * i / (n - 1)):02x}" * 3 for i in range(n)]

    @cached_property
    def template(self) -> go.layout.Template:
        axis = dict(gridcolor=self.grid, zerolinecolor=self.neutral, linecolor=self.neutral,
                    ticks="", automargin=True)
        return go.layout.Template(layout=go.Layout(
            font=dict(family=self.font, color=self.muted, size=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            colorway=[s.color for s in self.runs],
            margin=dict(l=56, r=16, t=40, b=80),
            title=dict(font=dict(color=self.text, size=14), x=0, xanchor="left", y=0.98),
            xaxis=axis,
            yaxis=axis,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=self.muted), orientation="h",
                        yanchor="top", y=-0.24, x=0),
            hoverlabel=dict(bgcolor="#141414", bordercolor=self.neutral, font=dict(color=self.text)),
            hovermode="closest",
        ))
