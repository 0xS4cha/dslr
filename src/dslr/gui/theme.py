from dataclasses import dataclass, field
from functools import cached_property

import plotly.graph_objects as go


@dataclass(frozen=True)
class SeriesStyle:
    """Identity of a series: colour + dash + marker + bar pattern."""

    color: str
    dash: str
    symbol: str
    pattern: str


def _run_styles() -> tuple[SeriesStyle, ...]:
    """Styles assigned to runs, in order."""
    return (
        SeriesStyle("#338ced", "solid", "circle", ""),
        SeriesStyle("#e76624", "dash", "square", "/"),
        SeriesStyle("#00a888", "dot", "diamond", "\\"),
        SeriesStyle("#d28e05", "dashdot", "triangle-up", "x"),
        SeriesStyle("#e24d8b", "longdash", "cross", "+"),
        SeriesStyle("#0aac23", "solid", "star", "."), 
        SeriesStyle("#9887ef", "dot", "hexagon", "-"),
        SeriesStyle("#eb6263", "dashdot", "x", "|"),
    )


def _house_styles() -> tuple[SeriesStyle, ...]:
    """Styles assigned to the four houses."""
    return (
        SeriesStyle("#eb6263", "solid", "circle", ""),
        SeriesStyle("#d28e05", "dash", "square", "/"),
        SeriesStyle("#338ced", "dot", "diamond", "\\"),
        SeriesStyle("#0aac23", "dashdot", "triangle-up", "x"),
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
    accent: str = "#338ced"
    contrast: str = "#e76624"
    blues: tuple[str, ...] = ("#0f4a96", "#1b64be", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd")
    runs: tuple[SeriesStyle, ...] = field(default_factory=_run_styles)
    houses: tuple[SeriesStyle, ...] = field(default_factory=_house_styles)

    def run_style(self, slot: int) -> SeriesStyle:
        """Style of the run in `slot` (wraps around)."""
        return self.runs[slot % len(self.runs)]

    def house_style(self, index: int) -> SeriesStyle:
        """Style of the house at `index` (wraps around)."""
        return self.houses[index % len(self.houses)]

    @property
    def sequential(self) -> list[list]:
        """Plotly colorscale from the surface colour to light blue."""
        return [[0, self.surface], [0.15, self.blues[0]], [0.55, self.blues[2]], [1, self.blues[-1]]]

    def ramp(self, n: int) -> list[str]:
        """n ordered blues, dark to light, all visible on the background."""
        if n == 1:
            return [self.accent]
        stops = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in self.blues]
        out = []
        for k in range(n):
            pos = k / (n - 1) * (len(stops) - 1)
            i = min(int(pos), len(stops) - 2)
            t = pos - i
            rgb = (round(a + (b - a) * t) for a, b in zip(stops[i], stops[i + 1]))
            out.append("#" + "".join(f"{v:02x}" for v in rgb))
        return out

    @cached_property
    def template(self) -> go.layout.Template:
        """Plotly template matching the dashboard theme."""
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
