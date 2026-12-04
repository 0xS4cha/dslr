from dataclasses import dataclass, field

import numpy as np
import plotly.graph_objects as go
import polars as pl

from ..experiment import RunResult
from ..preprocess_data import HOUSE_COL
from .runs import Run
from .theme import Theme

@dataclass(frozen=True)
class Figures:
    theme: Theme = field(default_factory=Theme)
    log_params: frozenset[str] = frozenset({"learning_rate", "iterations", "batch_size", "epochs"})

    def empty(self, message: str, height: int = 320) -> go.Figure:
        """Blank figure showing a message."""
        fig = go.Figure()
        fig.add_annotation(text=message, showarrow=False, font=dict(color=self.theme.muted, size=13))
        fig.update_layout(template=self.theme.template, xaxis_visible=False, yaxis_visible=False,
                          height=height)
        return fig

    def _style(self, fig: go.Figure, title: str, height: int = 340, **layout) -> go.Figure:
        """Apply the theme, a title and extra layout options."""
        fig.update_layout(template=self.theme.template, title_text=title, height=height, **layout)
        return fig

    @staticmethod
    def _x(run: RunResult, x_axis: str, log_x: bool) -> tuple[slice, list]:
        """Slice and x values of a run's curves (skips x=0 on a log axis)."""
        k = slice(1 if log_x else 0, None)
        return k, (run.epochs if x_axis == "epochs" else run.updates)[k].tolist()

    @staticmethod
    def _x_title(x_axis: str) -> str:
        """Axis title for the chosen x axis."""
        return "epochs (passes over the train set)" if x_axis == "epochs" else "weight updates"

    def _house_styles(self, houses: list[str]):
        """Pair each house with its series style."""
        return [(h, self.theme.house_style(i)) for i, h in enumerate(houses)]

    def cost_curves(self, runs: list[Run], x_axis: str, split: str, house: str, log_x: bool) -> go.Figure:
        """Cost curves of every run, for one house or the mean."""
        if not runs:
            return self.empty("Train a run to see its cost curve")
        fig = go.Figure()
        for run in runs:
            r, s = run.result, run.style
            k, x = self._x(r, x_axis, log_x)
            for part in (["train", "val"] if split == "both" else [split]):
                costs = r.train_cost if part == "train" else r.val_cost
                if costs is None:
                    continue
                y = r.mean_cost(part) if house == "mean" else costs[house]
                fig.add_trace(go.Scatter(
                    x=x, y=y[k].tolist(), mode="lines", name=f"{run.name} · {part}",
                    legendgroup=run.id,
                    line=dict(color=s.color, width=2 if part == "train" else 1.5,
                              dash=s.dash if part == "train" else "dot"),
                    opacity=1 if part == "train" else 0.7,
                    hovertemplate=f"<b>{run.name}</b> {part}<br>%{{x:.3g}} → J=%{{y:.4f}}<extra></extra>",
                ))
        who = "mean over houses" if house == "mean" else house
        return self._style(
            fig, f"Log-loss J(θ) during optimisation — {who}", 380,
            xaxis_title=self._x_title(x_axis), yaxis_title="cost", hovermode="x unified",
            xaxis_type="log" if log_x else "linear",
        )

    def accuracy_curves(self, runs: list[Run], x_axis: str, log_x: bool) -> go.Figure:
        """Accuracy curves of every run (validation when available)."""
        if not runs:
            return self.empty("Train a run to see its accuracy curve")
        fig = go.Figure()
        for run in runs:
            r, s = run.result, run.style
            k, x = self._x(r, x_axis, log_x)
            acc, part = (r.val_acc, "val") if r.val_acc is not None else (r.train_acc, "train")
            fig.add_trace(go.Scatter(
                x=x, y=(acc[k] * 100).tolist(), mode="lines", name=f"{run.name} · {part}",
                line=dict(color=s.color, width=2, dash=s.dash),
                hovertemplate=f"<b>{run.name}</b><br>%{{x:.3g}} → %{{y:.2f}}%<extra></extra>",
            ))
        return self._style(
            fig, "Accuracy during optimisation", 380, xaxis_title=self._x_title(x_axis),
            yaxis_title="accuracy (%)", hovermode="x unified", xaxis_type="log" if log_x else "linear",
        )

    def final_accuracy(self, runs: list[Run]) -> go.Figure:
        """Grouped bars of final train and validation accuracy per run."""
        if not runs:
            return self.empty("No run yet", 300)
        t = self.theme
        names = [run.name for run in runs]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=names, y=[run.result.train_accuracy * 100 for run in runs], name="train",
            marker=dict(color=[run.style.color for run in runs], opacity=0.4, cornerradius=4),
            hovertemplate="%{x}<br>train %{y:.2f}%<extra></extra>",
        ))
        fig.add_trace(go.Bar(
            x=names, y=[(run.result.val_accuracy or 0) * 100 for run in runs], name="validation",
            marker=dict(
                color=[run.style.color for run in runs], cornerradius=4,
                pattern=dict(shape=[run.style.pattern for run in runs], fgcolor=t.background,
                             solidity=0.25),
            ),
            text=[f"{run.result.val_accuracy * 100:.2f}%" if run.result.val_accuracy is not None
                  else "—" for run in runs],
            textposition="outside", textfont=dict(color=t.text, size=11),
            hovertemplate="%{x}<br>validation %{y:.2f}%<extra></extra>",
        ))
        low = min(min(run.result.train_accuracy, run.result.score) for run in runs) * 100
        return self._style(
            fig, "Final accuracy per run (faded = train, solid = validation)", 300, showlegend=False,
            barmode="group", bargap=0.35, bargroupgap=0.08,
            yaxis=dict(range=[max(0, low - 3), 100.5], title="accuracy (%)"),
        )

    def time_vs_score(self, runs: list[Run]) -> go.Figure:
        """Scatter of training time against accuracy, one point per run."""
        if not runs:
            return self.empty("No run yet", 300)
        t = self.theme
        fig = go.Figure()
        for run in runs:
            r = run.result
            fig.add_trace(go.Scatter(
                x=[r.duration], y=[r.score * 100], mode="markers+text", name=run.name,
                text=[run.name], textposition="top center", textfont=dict(color=t.muted, size=11),
                marker=dict(color=run.style.color, symbol=run.style.symbol, size=13,
                            line=dict(color=t.background, width=2)),
                hovertemplate=(f"<b>{run.name}</b><br>time %{{x:.2f}}s<br>score %{{y:.2f}}%"
                               f"<br>{r.total_updates:,} updates / house<extra></extra>"),
            ))
        return self._style(
            fig, "Training time vs accuracy", 300, showlegend=False,
            xaxis_title="training time (s, log)", xaxis_type="log", yaxis_title="accuracy (%)",
        )

    def _sweep_x(self, param: str, values: list) -> tuple[list, dict]:
        """X values and axis type for a sweep (log for scale-like params)."""
        if param == "optimizer":
            return [str(v) for v in values], dict(type="category")
        log = param in self.log_params and min(values) > 0
        return values, dict(type="log" if log else "linear")

    def sweep_accuracy(self, param: str, values: list, results: list[RunResult]) -> go.Figure:
        """Train and validation accuracy against the swept parameter."""
        t = self.theme
        x, axis = self._sweep_x(param, values)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=[r.train_accuracy * 100 for r in results], name="train", mode="lines+markers",
            line=dict(color=t.contrast, width=2, dash="dot"), marker=dict(size=8, symbol="square"),
        ))
        if any(r.val_accuracy is not None for r in results):
            fig.add_trace(go.Scatter(
                x=x, y=[(r.val_accuracy or np.nan) * 100 for r in results], name="validation",
                mode="lines+markers", line=dict(color=t.accent, width=2),
                marker=dict(size=9, line=dict(color=t.background, width=2)),
            ))
        return self._style(
            fig, f"Accuracy vs {param}", 320, xaxis=dict(title=param, **axis),
            yaxis_title="accuracy (%)", hovermode="x unified",
        )

    def sweep_metric(self, param: str, values: list, ys: list[float], title: str, y_title: str) -> go.Figure:
        """Generic line chart of one metric against the swept parameter."""
        t = self.theme
        x, axis = self._sweep_x(param, values)
        fig = go.Figure(go.Scatter(
            x=x, y=ys, mode="lines+markers", line=dict(color=t.accent, width=2),
            marker=dict(size=9, line=dict(color=t.background, width=2)),
            hovertemplate=f"{param}=%{{x}}<br>%{{y:.4g}}<extra></extra>",
        ))
        return self._style(fig, title, 300, xaxis=dict(title=param, **axis), yaxis_title=y_title,
                           showlegend=False)

    def sweep_curves(self, param: str, values: list, results: list[RunResult], x_axis: str) -> go.Figure:
        """Train cost curves, one per swept value."""
        ordered = param not in ("optimizer", "seed")
        ramp = self.theme.ramp(len(values))
        fig = go.Figure()
        for i, (v, r) in enumerate(zip(values, results)):
            style = self.theme.run_style(i)
            fig.add_trace(go.Scatter(
                x=self._x(r, x_axis, True)[1], y=r.mean_cost("train")[1:].tolist(), mode="lines",
                name=f"{param}={v}",
                line=dict(color=ramp[i] if ordered else style.color, width=2,
                          dash="solid" if ordered else style.dash),
                hovertemplate=f"{param}={v}<br>%{{x:.3g}} → J=%{{y:.4f}}<extra></extra>",
            ))
        return self._style(
            fig, "Train cost curves for each value" + (" (darker = smaller)" if ordered else ""), 360,
            xaxis=dict(title=self._x_title(x_axis), type="log"), yaxis_title="mean cost",
            legend=dict(orientation="v", yanchor="top", y=1, x=1.02, xanchor="left"),
            margin=dict(l=56, r=16, t=40, b=50),
        )

    def ablation_drop(self, baseline: RunResult, dropped: dict[str, RunResult]) -> go.Figure:
        """Accuracy change when each feature is removed."""
        if not dropped:
            return self.empty("Needs at least 2 features in the config", 360)
        t = self.theme
        base = baseline.score * 100
        items = sorted(((f, r.score * 100 - base) for f, r in dropped.items()), key=lambda i: i[1])
        fig = go.Figure(go.Bar(
            y=[f for f, _ in items], x=[d for _, d in items], orientation="h",
            marker=dict(color=[t.accent if d < 0 else t.contrast for _, d in items], cornerradius=4),
            text=[f"{d:+.2f} pt" for _, d in items], textposition="outside",
            textfont=dict(color=t.muted), cliponaxis=False,
            hovertemplate="without %{y}<br>Δ accuracy %{x:+.3f} pt<extra></extra>",
        ))
        fig.add_vline(x=0, line=dict(color=t.faint, width=1))
        lim = max(abs(d) for _, d in items) or 0.1
        return self._style(
            fig, f"Removing one feature (baseline {base:.2f}%, blue = feature helps, orange = useless)",
            80 + 34 * len(items),
            xaxis=dict(title="Δ accuracy vs baseline (points)", range=[-lim * 1.6, lim * 1.6]),
            yaxis=dict(ticksuffix="  "), margin=dict(l=200, r=40, t=40, b=60),
        )

    def ablation_solo(self, solo: dict[str, RunResult], selected: tuple[str, ...]) -> go.Figure:
        """Accuracy of each feature used alone."""
        t = self.theme
        items = sorted(((f, r.score * 100) for f, r in solo.items()), key=lambda i: i[1])
        fig = go.Figure(go.Bar(
            y=[f for f, _ in items], x=[a for _, a in items], orientation="h",
            marker=dict(color=[t.accent if f in selected else t.contrast for f, _ in items], cornerradius=4),
            text=[f"{a:.1f}%" for _, a in items], textposition="outside",
            textfont=dict(color=t.muted), cliponaxis=False,
            hovertemplate="%{y} alone<br>%{x:.2f}%<extra></extra>",
        ))
        fig.add_vline(x=25, line=dict(color=t.faint, width=1, dash="dot"))
        return self._style(
            fig, "Each feature used alone (blue = in current config, dotted = 25% chance)",
            80 + 32 * len(items), xaxis=dict(title="accuracy (%)", range=[0, 105]),
            yaxis=dict(ticksuffix="  "), margin=dict(l=200, r=40, t=40, b=60),
        )

    def separability_bars(self, scores: dict[str, float], selected: str | None) -> go.Figure:
        """Max pairwise KS statistic per course."""
        t = self.theme
        items = sorted(scores.items(), key=lambda i: i[1])
        fig = go.Figure(go.Bar(
            y=[c for c, _ in items], x=[s for _, s in items], orientation="h",
            marker=dict(
                color=[t.contrast if c == selected else t.accent for c, _ in items], cornerradius=4,
            ),
            hovertemplate="%{y}<br>max KS between houses = %{x:.3f}<extra></extra>",
        ))
        return self._style(
            fig, "Separability per course (max KS) — click a bar", 460,
            xaxis=dict(title="max KS (0 → 1 = separated)", range=[0, 1]),
            margin=dict(l=200, r=20, t=40, b=44),
        )

    def _heatmap(self, z, x, y, text, hover: str, **kw) -> go.Heatmap:
        """Grayscale heatmap trace shared by the matrix figures."""
        return go.Heatmap(
            z=z, x=x, y=y, text=text, texttemplate="%{text}", colorscale=self.theme.sequential,
            xgap=2, ygap=2, hovertemplate=hover, showscale=False, **kw,
        )

    def weights_heatmap(self, run: RunResult) -> go.Figure:
        """Learned weights per house and feature."""
        Z = np.stack([run.weights[h] for h in run.houses])
        fig = go.Figure(self._heatmap(
            np.abs(Z), run.weight_names, run.houses, np.round(Z, 2),
            "%{y} · %{x}<br>θ = %{text}<extra></extra>", textfont=dict(size=10),
        ))
        return self._style(fig, "Learned weights θ (brightness = |θ|, standardised features)", 330,
                           xaxis_tickangle=-30)

    def confusion(self, run: RunResult) -> go.Figure:
        """Confusion matrix of a run."""
        fig = go.Figure(self._heatmap(
            run.confusion, run.houses, run.houses, run.confusion,
            "true %{y}<br>predicted %{x}<br>%{z} students<extra></extra>", textfont=dict(size=13),
        ))
        return self._style(
            fig, f"Confusion matrix ({run.confusion_on})", 330, xaxis_title="predicted",
            yaxis=dict(title=dict(text="true", standoff=14), autorange="reversed", ticksuffix="  "),
        )

    def house_costs(self, run: RunResult, x_axis: str) -> go.Figure:
        """Train and validation cost curves of each one-vs-rest classifier."""
        fig = go.Figure()
        x = (run.epochs if x_axis == "epochs" else run.updates).tolist()
        for h, s in self._house_styles(run.houses):
            fig.add_trace(go.Scatter(x=x, y=run.train_cost[h].tolist(), name=f"{h} · train",
                                     legendgroup=h, line=dict(color=s.color, width=2, dash=s.dash)))
            if run.val_cost is not None:
                fig.add_trace(go.Scatter(x=x, y=run.val_cost[h].tolist(), name=f"{h} · val",
                                         legendgroup=h, opacity=0.6,
                                         line=dict(color=s.color, width=1.5, dash="dot")))
        return self._style(fig, "One-vs-rest cost per house", 360, hovermode="x unified",
                           xaxis_title=self._x_title(x_axis), yaxis_title="cost")

    def _by_house(self, df: pl.DataFrame):
        """Yield (house, style, rows of that house)."""
        houses = sorted(df[HOUSE_COL].cast(pl.String).unique().to_list())
        for h, s in self._house_styles(houses):
            yield h, s, df.filter(pl.col(HOUSE_COL).cast(pl.String) == h)

    def histogram(self, df: pl.DataFrame, course: str, bins: int = 40) -> go.Figure:
        """Score distribution of a course, per house."""
        edges = np.histogram_bin_edges(df[course].drop_nulls().to_numpy(), bins=bins)
        centers = ((edges[:-1] + edges[1:]) / 2).tolist()
        fig = go.Figure()
        for h, s, sub in self._by_house(df):
            values = sub[course].drop_nulls().to_numpy()
            counts, _ = np.histogram(values, bins=edges)
            fig.add_trace(go.Scatter(
                x=centers, y=(counts / max(len(values), 1) * 100).tolist(), name=h, mode="lines",
                line=dict(color=s.color, width=2, dash=s.dash, shape="hvh"),
                hovertemplate=f"{h}<br>%{{x:.3g}} → %{{y:.1f}}%<extra></extra>",
            ))
        return self._style(fig, f"{course} — score distribution per house", 460,
                           xaxis_title="score", yaxis_title="% of house", hovermode="x unified")

    def correlation(self, df: pl.DataFrame, courses: list[str]) -> go.Figure:
        """Pearson correlation heatmap between courses."""
        corr = df.select(courses).drop_nulls().corr().to_numpy()
        fig = go.Figure(self._heatmap(
            np.abs(corr), courses, courses, np.round(corr, 2),
            "%{y} × %{x}<br>r = %{text}<extra></extra>", textfont=dict(size=9),
        ))
        return self._style(
            fig, "Pearson correlation (brightness = |r|) — click a cell", 480,
            xaxis=dict(tickangle=-40, showgrid=False),
            yaxis=dict(autorange="reversed", showgrid=False), margin=dict(l=180, r=16, t=40, b=140),
        )

    def scatter(self, df: pl.DataFrame, x: str, y: str) -> go.Figure:
        """Scatter plot of two courses, coloured by house."""
        fig = go.Figure()
        for h, s, sub in self._by_house(df):
            fig.add_trace(go.Scattergl(
                x=sub[x].to_numpy(), y=sub[y].to_numpy(), mode="markers", name=h,
                marker=dict(color=s.color, symbol=s.symbol, size=6, opacity=0.7),
            ))
        r = df.select(x, y).drop_nulls().select(pl.corr(x, y)).item()
        return self._style(fig, f"{x} vs {y}  (r = {r:.3f})", 480, xaxis_title=x, yaxis_title=y)

    def pair_plot(self, df: pl.DataFrame, features: list[str]) -> go.Figure:
        """Scatter matrix (lower triangle) of the chosen features."""
        if len(features) < 2:
            return self.empty("Pick at least 2 features", 500)
        t = self.theme
        fig = go.Figure()
        for h, s, sub in self._by_house(df):
            fig.add_trace(go.Splom(
                dimensions=[dict(label=f, values=sub[f].to_numpy()) for f in features],
                name=h, marker=dict(color=s.color, symbol=s.symbol, size=3.5, opacity=0.6),
                diagonal_visible=False, showupperhalf=False,
            ))
        n = len(features)
        axes = {}
        for i in range(1, n + 1):
            suffix = i if i > 1 else ""
            axes[f"xaxis{suffix}"] = dict(showticklabels=False, gridcolor=t.grid)
            axes[f"yaxis{suffix}"] = dict(showticklabels=False, gridcolor=t.grid)
        return self._style(fig, "Pair plot", max(520, 115 * n), dragmode="select",
                           font=dict(size=10), margin=dict(l=60, r=16, t=40, b=40),
                           legend=dict(y=-0.04), **axes)
