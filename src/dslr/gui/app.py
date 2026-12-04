import argparse
import logging
import webbrowser
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import polars as pl
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from ..config import DEFAULT_CONFIG_PATH, Config, load_config
from ..experiment import (
    RunParams,
    feature_ablation,
    load_dataset,
    run_experiment,
    separability,
    sweep,
)
from ..preprocess_data import COURSE_COLS, HAND_COL, HOUSE_COL, SELECTABLE_FEATURES
from ..train import OPTIMIZERS
from ..utils import pick
from .figures import Figures
from .runs import Run, RunStore
from .theme import Theme

logger = logging.getLogger(__name__)

def label(param: str) -> str:
    """Human-readable name of a parameter."""
    return param.replace("_", " ")


def fmt(value) -> str:
    """Format a value for display in the UI."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def ui_field(text: str, component, hint: str | None = None, id_: str | None = None) -> html.Div:
    """Labelled form field with an optional hint."""
    children = [html.Label(text, className="field-label"), component]
    if hint:
        children.append(html.Div(hint, className="field-hint"))
    return html.Div(children, className="field", id=id_ or "")


def card(title: str | None, *children) -> html.Div:
    """Panel container with an optional title."""
    head = [html.Div(title, className="card-title")] if title else []
    return html.Div(head + list(children), className="card")


def graph(id_: str) -> dcc.Graph:
    """Plotly graph component with the default toolbar settings."""
    return dcc.Graph(id=id_, config={"displaylogo": False, "responsive": True})


def segmented(id_: str, options: list, value, small: bool = True) -> dcc.RadioItems:
    """Radio items styled as a segmented control."""
    return dcc.RadioItems(id=id_, options=options, value=value,
                          className="segmented small" if small else "segmented",
                          inputClassName="seg-input", labelClassName="seg")


def pills(id_: str, options: list, value: list) -> dcc.Checklist:
    """Checklist styled as toggleable pills."""
    return dcc.Checklist(id=id_, options=options, value=value, className="pills",
                         inputClassName="pill-input", labelClassName="pill")


def number(id_: str, value, step="1") -> dcc.Input:
    """Numeric input; `step='any'` allows floats."""
    return dcc.Input(id=id_, type="number", min=0 if step == "any" else 1, step=step,
                     value=value, className="input")


def x_axis_toggle(id_: str) -> html.Div:
    """Epochs / updates toggle for the x axis of curves."""
    return ui_field("X axis", segmented(id_, [
        {"label": "epochs", "value": "epochs"}, {"label": "updates", "value": "updates"},
    ], "epochs"))


def dot(color: str) -> html.Span:
    """Small coloured dot identifying a run."""
    return html.Span(className="dot", style={"background": color})


@dataclass
class Dashboard:
    config_path: Path
    theme: Theme = field(default_factory=Theme)
    inputs: tuple[str, ...] = ("features", "optimizer", "learning_rate", "iterations", "epochs",
                               "batch_size", "val_split", "hand_default", "seed")
    config: Config = field(init=False)
    base: RunParams = field(init=False)
    df: pl.DataFrame = field(init=False)
    figures: Figures = field(init=False)
    store: RunStore = field(init=False)
    scores: dict[str, float] = field(init=False)

    def __post_init__(self) -> None:
        """Load the config and dataset, and precompute course separability."""
        self.config = load_config(self.config_path)
        self.base = RunParams.from_training(self.config.training)
        self.df = load_dataset(self.config.path.dataset_path)
        self.figures = Figures(self.theme)
        self.store = RunStore(self.theme, self.config.gui.max_runs)
        self.scores = separability(self.df)

    @property
    def houses(self) -> list[str]:
        """Sorted list of houses in the dataset."""
        return sorted(self.df[HOUSE_COL].cast(pl.String).unique().to_list())

    @property
    def presets(self) -> list[str]:
        """YAML configs available in `config/`, the current one included."""
        presets = sorted(str(p) for p in Path("config").glob("*.yaml"))
        if str(self.config_path) not in presets:
            presets.insert(0, str(self.config_path))
        return presets

    @property
    def homogeneous_course(self) -> str:
        """Course whose score distribution varies least between houses."""
        return min(self.scores, key=self.scores.get)

    @property
    def most_correlated(self) -> tuple[str, str]:
        """Pair of courses with the strongest absolute correlation."""
        corr = self.df.select(COURSE_COLS).drop_nulls().corr().to_numpy()
        i, j = max(combinations(range(len(COURSE_COLS)), 2), key=lambda ij: abs(corr[ij]))
        return COURSE_COLS[i], COURSE_COLS[j]

    def loading(self, child) -> dcc.Loading:
        """Wrap a component in a loading spinner."""
        return dcc.Loading(type="dot", color=self.theme.text, children=child)

    def params_from(self, features, optimizer, lr, iterations, epochs, batch, val_split, hand, seed) -> RunParams:
        """Build validated RunParams from the sidebar values."""
        for name, v in (("learning rate", lr), ("iterations", iterations), ("epochs", epochs),
                        ("batch size", batch), ("seed", seed)):
            if v is None:
                raise ValueError(f"{name} is empty or invalid")
        return RunParams(
            features=tuple(f for f in SELECTABLE_FEATURES if f in (features or [])),
            optimizer=optimizer, learning_rate=float(lr), iterations=int(iterations),
            epochs=int(epochs), batch_size=int(batch), val_split=float(val_split or 0),
            hand_default=float(hand), seed=int(seed),
        ).validate()

    def sidebar(self) -> html.Aside:
        """Sidebar: preset, features, optimisation settings and run list."""
        p = self.base
        return html.Aside(className="sidebar", children=[
            html.Div(className="sidebar-section", children=[
                html.Div("Configuration", className="section-title"),
                ui_field("Preset", dcc.Dropdown(id="preset", options=self.presets,
                                                value=str(self.config_path), clearable=False,
                                                className="dd")),
            ]),
            html.Div(className="sidebar-section", children=[
                html.Div(className="row-between", children=[
                    html.Div("Features", className="section-title"),
                    html.Div([html.Button("all", id="feat-all", className="link-btn"),
                              html.Button("none", id="feat-none", className="link-btn")]),
                ]),
                pills("features", list(SELECTABLE_FEATURES), list(p.features)),
            ]),
            html.Div(className="sidebar-section", children=[
                html.Div("Optimisation", className="section-title"),
                segmented("optimizer", list(OPTIMIZERS), p.optimizer, small=False),
                html.Div(className="grid-2", children=[
                    ui_field("Learning rate", number("learning_rate", p.learning_rate, "any")),
                    ui_field("Seed", number("seed", p.seed)),
                    ui_field("Iterations", number("iterations", p.iterations), "batch only", "f-iterations"),
                    ui_field("Epochs", number("epochs", p.epochs), "sgd / minibatch", "f-epochs"),
                    ui_field("Batch size", number("batch_size", p.batch_size), "minibatch only", "f-batch"),
                ]),
                ui_field("Validation split", dcc.Slider(
                    id="val_split", min=0, max=0.5, step=0.05, value=p.val_split, className="slider",
                    marks={v / 10: f"{v * 10}%" for v in range(0, 6)},
                )),
                ui_field("Hand default", dcc.Slider(
                    id="hand_default", min=0, max=1, step=0.05, value=p.hand_default, className="slider",
                    marks={0: "Left", 0.5: "0.5", 1: "Right"},
                ), "value for a missing Best Hand", "f-hand"),
            ]),
            html.Div(className="sidebar-section", children=[
                dcc.Input(id="run-name", placeholder="Run name (optional)", className="input", debounce=True),
                self.loading(html.Button("Train run", id="train-btn", className="primary-btn")),
                html.Div(id="toast", className="toast"),
            ]),
            html.Div(className="sidebar-section", children=[
                html.Div(className="row-between", children=[
                    html.Div("Runs", className="section-title"),
                    html.Button("clear", id="clear-runs", className="link-btn"),
                ]),
                html.Div(id="run-list", className="run-list"),
            ]),
        ])

    def training_tab(self) -> html.Div:
        """Training tab: KPIs, curves and run comparison table."""
        return html.Div(className="tab-body", children=[
            html.Div(id="kpis", className="kpis"),
            html.Div(className="toolbar", children=[
                x_axis_toggle("x-axis"),
                ui_field("Split", segmented("split", ["train", "val", "both"], "both")),
                ui_field("House", dcc.Dropdown(id="house", value="mean", clearable=False, className="dd",
                                               options=["mean", *self.houses])),
                ui_field("Scale", pills("log-x", [{"label": "log x", "value": "log"}], ["log"])),
            ]),
            html.Div(className="grid-2", children=[card(None, graph("cost-graph")),
                                                   card(None, graph("acc-graph"))]),
            html.Div(className="grid-2", children=[card(None, graph("final-graph")),
                                                   card(None, graph("time-graph"))]),
            card("Run comparison — highlighted cells differ between runs",
                 html.Div(id="run-table", className="table-wrap")),
        ])

    def sensitivity_tab(self) -> html.Div:
        """Sensitivity tab: sweep one parameter over a list of values."""
        default = "learning_rate"
        return html.Div(className="tab-body", children=[
            card(None, html.P(
                "Sweeps one parameter over a list of values while keeping the rest of the sidebar "
                "configuration fixed. Shows what each entry does to accuracy, final cost and speed. "
                "Default values come from the gui.sweeps section of the config.",
                className="muted",
            ), html.Div(className="toolbar", children=[
                ui_field("Parameter", dcc.Dropdown(
                    id="sweep-param", value=default, clearable=False, className="dd",
                    options=[{"label": label(p), "value": p} for p in RunParams.tunable()],
                )),
                html.Div(ui_field("Values", dcc.Input(
                    id="sweep-values", className="input", value=getattr(self.config.gui.sweeps, default),
                )), className="grow"),
                x_axis_toggle("sweep-x"),
                html.Button("Run sweep", id="sweep-btn", className="primary-btn inline"),
            ])),
            self.loading(html.Div([
                html.Div(id="sweep-insight", className="insight"),
                html.Div(className="grid-2", children=[card(None, graph("sweep-acc")),
                                                       card(None, graph("sweep-curves"))]),
                html.Div(className="grid-2", children=[card(None, graph("sweep-cost")),
                                                       card(None, graph("sweep-time"))]),
            ])),
        ])

    def features_tab(self) -> html.Div:
        """Features tab: feature ablation study."""
        return html.Div(className="tab-body", children=[
            card(None, html.P(
                "Feature ablation on the sidebar configuration: retrain without each selected feature, "
                "then with each feature alone. Δ < 0 means the feature helps; Δ ≥ 0 means it is useless "
                "or harmful. Slow with sgd (≈ 25 trainings).",
                className="muted",
            ), html.Button("Run ablation", id="ablation-btn", className="primary-btn inline")),
            self.loading(html.Div([
                html.Div(id="ablation-insight", className="insight"),
                html.Div(className="grid-2", children=[card(None, graph("ablation-drop")),
                                                       card(None, graph("ablation-solo"))]),
            ])),
        ])

    def model_tab(self) -> html.Div:
        """Model tab: weights, confusion matrix and per-house costs of a run."""
        return html.Div(className="tab-body", children=[
            html.Div(className="toolbar", children=[
                ui_field("Run", dcc.Dropdown(id="model-run", clearable=False, className="dd wide")),
            ]),
            html.Div(className="grid-2-1", children=[card(None, graph("weights-graph")),
                                                     card(None, graph("confusion-graph"))]),
            card(None, graph("house-cost-graph")),
        ])

    def data_tab(self) -> html.Div:
        """Data tab: histogram, scatter plot and pair plot of the dataset."""
        courses = list(COURSE_COLS)
        x, y = self.most_correlated
        return html.Div(className="tab-body", children=[
            html.Div("Histogram — which course is homogeneous across houses?", className="section-head"),
            html.Div(className="grid-1-2", children=[
                card(None, graph("sep-graph")),
                card(None, ui_field("Course", dcc.Dropdown(
                    id="hist-course", options=courses, value=self.homogeneous_course,
                    clearable=False, className="dd")), graph("hist-graph")),
            ]),
            html.Div("Scatter plot — which two features are similar?", className="section-head"),
            html.Div(className="grid-1-1", children=[
                card(None, graph("corr-graph")),
                card(None, html.Div(className="toolbar", children=[
                    ui_field("X", dcc.Dropdown(id="sc-x", options=courses, value=x, clearable=False,
                                               className="dd")),
                    ui_field("Y", dcc.Dropdown(id="sc-y", options=courses, value=y, clearable=False,
                                               className="dd")),
                ]), graph("scatter-graph")),
            ]),
            html.Div("Pair plot — which features to pick?", className="section-head"),
            card(None, ui_field("Features", dcc.Dropdown(
                id="pair-features", options=courses, multi=True, className="dd",
                value=[f for f in self.base.features if f in courses],
            )), graph("pair-graph")),
        ])

    def layout(self) -> html.Div:
        """Full page layout: header, sidebar and tabs."""
        tabs = [("Training", "training", self.training_tab), ("Sensitivity", "sensitivity", self.sensitivity_tab),
                ("Features", "features", self.features_tab), ("Model", "model", self.model_tab),
                ("Data", "data", self.data_tab)]
        return html.Div(className="app", children=[
            dcc.Store(id="rev", data=0),
            html.Header(className="topbar", children=[
                html.Div(className="brand", children=[
                    html.Div([
                        html.Div("DSLR Model Lab", className="brand-title"),
                        html.Div("One-vs-rest logistic regression · how the config shapes the model",
                                 className="brand-sub"),
                    ]),
                ]),
                html.Div(className="badges", children=[
                    html.Span(self.config.path.dataset_path, className="badge"),
                    html.Span(f"{len(self.df):,} students", className="badge"),
                ]),
            ]),
            html.Div(className="layout", children=[
                self.sidebar(),
                html.Main(className="main", children=[
                    dcc.Tabs(id="tabs", value="training", className="tabs", children=[
                        dcc.Tab(label=text, value=value, className="tab",
                                selected_className="tab--selected", children=build())
                        for text, value, build in tabs
                    ]),
                ]),
            ]),
        ])

    def kpis(self, runs: list[Run]):
        """KPI cards for the latest run, with deltas against the previous one."""
        if not runs:
            return html.Div(className="empty-state", children=[
                html.Div("No run yet", className="empty-title"),
                html.Div("Pick a preset or tweak the sidebar, then press Train run. Each run is kept "
                         "so you can compare how every config entry changes the result.",
                         className="muted"),
            ])
        run = runs[-1]
        r = run.result
        prev = runs[-2].result if len(runs) > 1 else None

        def kpi(text: str, value: str, cur=None, old=None, show=None, higher_better=True) -> html.Div:
            """One KPI card, with a coloured delta when a previous run exists."""
            delta, cls = "", "delta"
            if prev is not None and cur is not None and old is not None:
                d = cur - old
                if abs(d) < 1e-12:
                    delta = "no change"
                else:
                    delta = show(d)
                    cls += " up" if (d > 0) == higher_better else " down"
            return html.Div(className="kpi", children=[
                html.Div(text, className="kpi-label"),
                html.Div(value, className="kpi-value"),
                html.Div(delta, className=cls),
            ])

        diff = self.param_diff(prev.params, r.params) if prev else []
        return html.Div([
            html.Div(className="kpi-head", children=[
                dot(run.style.color), html.Span(run.name, className="kpi-run"),
                *[html.Span(d, className="chip") for d in diff],
            ]),
            html.Div(className="kpi-row", children=[
                kpi("Validation accuracy", f"{r.val_accuracy * 100:.2f}%" if r.val_accuracy is not None else "—",
                    r.val_accuracy, prev and prev.val_accuracy, lambda d: f"{d * 100:+.2f} pt vs previous"),
                kpi("Train accuracy", f"{r.train_accuracy * 100:.2f}%"),
                kpi("Final train cost", f"{r.final_train_cost:.4f}", r.final_train_cost,
                    prev and prev.final_train_cost, lambda d: f"{d:+.4f}", higher_better=False),
                kpi("99% converged at", f"{r.converged_epoch:.3g} ep", r.converged_epoch,
                    prev and prev.converged_epoch, lambda d: f"{d:+.3g} epochs", higher_better=False),
                kpi("Training time", f"{r.duration:.2f}s", r.duration, prev and prev.duration,
                    lambda d: f"{d:+.2f}s", higher_better=False),
                kpi("Updates / house", f"{r.total_updates:,}"),
            ]),
        ])

    @staticmethod
    def param_diff(a: RunParams, b: RunParams) -> list[str]:
        """Readable list of the parameters changed between two runs."""
        out = [f"{label(k)} {fmt(getattr(a, k))} → {fmt(getattr(b, k))}"
               for k in RunParams.tunable() if getattr(a, k) != getattr(b, k)]
        added = [f for f in b.features if f not in a.features]
        removed = [f for f in a.features if f not in b.features]
        if added:
            out.append("+ " + ", ".join(added))
        if removed:
            out.append("− " + ", ".join(removed))
        return out

    @staticmethod
    def table(runs: list[Run]):
        """Comparison table of all runs, highlighting differing parameters."""
        if not runs:
            return html.Div("—", className="muted")
        cols = [*RunParams.tunable(), "features"]
        varying = {c for c in cols if len({str(getattr(run.result.params, c)) for run in runs}) > 1}
        head = html.Tr([html.Th("run"), *[html.Th(label(c)) for c in cols],
                        *[html.Th(h) for h in ("train acc", "val acc", "val cost", "converged", "time")]])
        best = max(run.result.score for run in runs)
        body = []
        for run in runs:
            r = run.result
            active = r.params.active()
            cells = [html.Td([dot(run.style.color), run.name])]
            for c in cols:
                value = getattr(r.params, c)
                cls = " ".join(name for name, on in (("diff", c in varying), ("inactive", c not in active)) if on)
                cells.append(html.Td(fmt(len(value) if c == "features" else value), className=cls,
                                     title=", ".join(value) if c == "features" else None))
            cells += [
                html.Td(f"{r.train_accuracy * 100:.2f}%"),
                html.Td(f"{r.val_accuracy * 100:.2f}%" if r.val_accuracy is not None else "—",
                        className="best" if r.score == best else ""),
                html.Td(fmt(r.final_val_cost)),
                html.Td(f"{r.converged_epoch:.3g} ep"),
                html.Td(f"{r.duration:.2f}s"),
            ]
            body.append(html.Tr(cells))
        return html.Table([html.Thead(head), html.Tbody(body)], className="table")

    def run_list(self):
        """Sidebar list of trained runs, most recent first."""
        if not self.store.runs:
            return html.Div("Trained runs appear here.", className="muted small")
        return [
            html.Div(className="run-item", children=[
                dot(run.style.color),
                html.Div([
                    html.Div(run.name, className="run-name"),
                    html.Div(f"{run.result.params.optimizer} · lr {run.result.params.learning_rate:g} · "
                             f"{len(run.result.params.features)} feat.", className="run-meta"),
                ], className="grow"),
                html.Span(f"{run.result.score * 100:.2f}%", className="run-score"),
                html.Button("×", id={"type": "del-run", "id": run.id}, className="icon-btn", title="delete"),
            ])
            for run in reversed(self.store.ordered())
        ]

    def register(self, app: Dash) -> None:
        """Register all Dash callbacks on the app."""
        F, store, df, gui = self.figures, self.store, self.df, self.config.gui
        sidebar_state = [State(i, "value") for i in self.inputs]

        @app.callback([Output(i, "value") for i in self.inputs], Input("preset", "value"),
                      prevent_initial_call=True)
        def load_preset(path):
            """Fill the sidebar with the values of the selected preset."""
            p = RunParams.from_training(load_config(path).training)
            return [list(p.features), *(getattr(p, i) for i in self.inputs[1:])]

        @app.callback(Output("features", "value", allow_duplicate=True),
                      Input("feat-all", "n_clicks"), Input("feat-none", "n_clicks"),
                      prevent_initial_call=True)
        def select_features(_a, _b):
            """Select all or no features."""
            return list(SELECTABLE_FEATURES) if ctx.triggered_id == "feat-all" else []

        @app.callback(Output("f-iterations", "className"), Output("f-epochs", "className"),
                      Output("f-batch", "className"), Output("f-hand", "className"),
                      Input("optimizer", "value"), Input("features", "value"))
        def dim_fields(optimizer, features):
            """Grey out the fields the current optimizer does not use."""
            return tuple("field" if on else "field disabled" for on in (
                optimizer == "batch", optimizer != "batch", optimizer == "minibatch",
                HAND_COL in (features or []),
            ))

        @app.callback(Output("rev", "data"), Output("toast", "children"), Output("toast", "className"),
                      Input("train-btn", "n_clicks"), Input({"type": "del-run", "id": ALL}, "n_clicks"),
                      Input("clear-runs", "n_clicks"),
                      State("run-name", "value"), State("rev", "data"), *sidebar_state,
                      prevent_initial_call=True)
        def mutate_runs(_train, deletes, _clear, name, rev, *values):
            """Train, delete or clear runs, then bump the revision counter."""
            trigger = ctx.triggered_id
            if trigger == "clear-runs":
                store.clear()
                return rev + 1, "", "toast"
            if isinstance(trigger, dict):
                if not any(deletes):
                    return no_update, no_update, no_update
                store.remove(trigger["id"])
                return rev + 1, "", "toast"
            try:
                result = run_experiment(df, self.params_from(*values), gui.curve_points)
                store.add(name or "", result)
            except (ValueError, RuntimeError) as error:
                return no_update, str(error), "toast error"
            return rev + 1, f"Trained in {result.duration:.2f}s", "toast ok"

        @app.callback(Output("run-list", "children"), Input("rev", "data"))
        def run_list(_rev):
            """Refresh the sidebar run list."""
            return self.run_list()

        @app.callback(Output("kpis", "children"), Output("cost-graph", "figure"),
                      Output("acc-graph", "figure"), Output("final-graph", "figure"),
                      Output("time-graph", "figure"), Output("run-table", "children"),
                      Input("rev", "data"), Input("x-axis", "value"), Input("split", "value"),
                      Input("house", "value"), Input("log-x", "value"))
        def training_view(_rev, x_axis, split, house, log_x):
            """Redraw the Training tab."""
            runs = store.ordered()
            log = "log" in (log_x or [])
            return (self.kpis(runs), F.cost_curves(runs, x_axis, split, house, log),
                    F.accuracy_curves(runs, x_axis, log), F.final_accuracy(runs),
                    F.time_vs_score(runs), self.table(runs))

        @app.callback(Output("sweep-values", "value"), Input("sweep-param", "value"),
                      prevent_initial_call=True)
        def sweep_defaults(param):
            """Prefill the sweep values for the selected parameter."""
            return getattr(gui.sweeps, param)

        @app.callback(Output("sweep-acc", "figure"), Output("sweep-curves", "figure"),
                      Output("sweep-cost", "figure"), Output("sweep-time", "figure"),
                      Output("sweep-insight", "children"),
                      Input("sweep-btn", "n_clicks"), Input("sweep-x", "value"),
                      State("sweep-param", "value"), State("sweep-values", "value"), *sidebar_state)
        def run_sweep(clicks, x_axis, param, text, *values):
            """Run the sweep and draw its charts and summary."""
            if not clicks:
                msg = F.empty("Choose a parameter and press Run sweep")
                return msg, msg, msg, msg, ""
            try:
                vals = RunParams.parse_values(param, text)
                results = sweep(df, self.params_from(*values), param, vals, gui.sweep_points)
            except (ValueError, RuntimeError) as error:
                err = F.empty(str(error))
                return err, err, err, err, html.Div(str(error), className="toast error")
            best = max(range(len(results)), key=lambda i: results[i].score)
            worst = min(range(len(results)), key=lambda i: results[i].score)
            spread = (results[best].score - results[worst].score) * 100
            has_val = results[0].final_val_cost is not None
            costs = [r.final_val_cost if has_val else r.final_train_cost for r in results]
            insight = [
                html.Strong(label(param)), " moves accuracy by ", html.Strong(f"{spread:.2f} pt"),
                f" over the tested range. Best: {param} = ", html.Strong(str(vals[best])),
                f" ({results[best].score * 100:.2f}%). Worst: ", html.Strong(str(vals[worst])),
                f" ({results[worst].score * 100:.2f}%).",
            ]
            return (
                F.sweep_accuracy(param, vals, results),
                F.sweep_curves(param, vals, results, x_axis),
                F.sweep_metric(param, vals, costs,
                               f"Final {'validation' if has_val else 'train'} cost vs {param}", "mean cost"),
                F.sweep_metric(param, vals, [r.duration for r in results],
                               f"Training time vs {param}", "seconds"),
                insight,
            )

        @app.callback(Output("ablation-drop", "figure"), Output("ablation-solo", "figure"),
                      Output("ablation-insight", "children"),
                      Input("ablation-btn", "n_clicks"), *sidebar_state)
        def run_ablation(clicks, *values):
            """Run the feature ablation and draw its charts and summary."""
            if not clicks:
                msg = F.empty("Press Run ablation", 360)
                return msg, msg, ""
            try:
                base = self.params_from(*values)
                baseline, dropped, solo = feature_ablation(df, base)
            except (ValueError, RuntimeError) as error:
                err = F.empty(str(error), 360)
                return err, err, html.Div(str(error), className="toast error")
            b = baseline.score
            insight = [f"Baseline {b * 100:.2f}% with {len(base.features)} features. "]
            if dropped:
                key = min(dropped, key=lambda f: dropped[f].score)
                insight += ["Most important: ", html.Strong(key),
                            f" ({(dropped[key].score - b) * 100:+.2f} pt when removed). "]
            useless = [f for f, r in dropped.items() if r.score >= b]
            if useless:
                insight += ["Removing ", html.Strong(", ".join(useless)), " does not hurt: candidates to drop."]
            return F.ablation_drop(baseline, dropped), F.ablation_solo(solo, base.features), insight

        @app.callback(Output("model-run", "options"), Output("model-run", "value"),
                      Input("rev", "data"), State("model-run", "value"))
        def model_options(_rev, current):
            """Update the run picker, keeping the current run if it still exists."""
            options = [{"label": run.name, "value": run.id} for run in store.ordered()]
            if current in store.runs:
                return options, current
            return options, options[-1]["value"] if options else None

        @app.callback(Output("weights-graph", "figure"), Output("confusion-graph", "figure"),
                      Output("house-cost-graph", "figure"),
                      Input("model-run", "value"), Input("rev", "data"), Input("x-axis", "value"))
        def model_view(rid, _rev, x_axis):
            """Redraw the Model tab for the selected run."""
            if rid not in store.runs:
                msg = F.empty("Train a run first")
                return msg, msg, msg
            r = store.runs[rid].result
            return F.weights_heatmap(r), F.confusion(r), F.house_costs(r, x_axis)

        @app.callback(Output("hist-course", "value"), Input("sep-graph", "clickData"),
                      prevent_initial_call=True)
        def pick_course(click):
            """Show the histogram of the clicked course."""
            return click["points"][0]["y"] if click else no_update

        @app.callback(Output("sep-graph", "figure"), Output("hist-graph", "figure"),
                      Input("hist-course", "value"))
        def hist_view(course):
            """Redraw the separability bars and the histogram."""
            return F.separability_bars(self.scores, course), F.histogram(df, course)

        @app.callback(Output("sc-x", "value"), Output("sc-y", "value"), Input("corr-graph", "clickData"),
                      prevent_initial_call=True)
        def pick_pair(click):
            """Show the scatter plot of the clicked correlation cell."""
            p = click["points"][0] if click else None
            if not p or p["x"] == p["y"]:
                return no_update, no_update
            return p["x"], p["y"]

        @app.callback(Output("corr-graph", "figure"), Input("tabs", "value"))
        def corr_view(_tab):
            """Draw the correlation heatmap."""
            return F.correlation(df, list(COURSE_COLS))

        @app.callback(Output("scatter-graph", "figure"), Input("sc-x", "value"), Input("sc-y", "value"))
        def scatter_view(x, y):
            """Draw the scatter plot of the two chosen courses."""
            return F.scatter(df, x, y) if x and y else F.empty("Pick two courses")

        @app.callback(Output("pair-graph", "figure"), Input("pair-features", "value"))
        def pair_view(features):
            """Draw the pair plot of the chosen features."""
            return F.pair_plot(df, features or [])

    def build(self) -> Dash:
        """Create the Dash app with its layout and callbacks."""
        app = Dash(__name__, assets_folder=str(Path(__file__).parent / "assets"),
                   title="DSLR Model Lab", suppress_callback_exceptions=True)
        app.layout = self.layout()
        self.register(app)
        return app


def run_gui(args: argparse.Namespace) -> None:
    """CLI `gui`: start the dashboard server."""
    dashboard = Dashboard(Path(args.config or DEFAULT_CONFIG_PATH))
    host = pick(args.host, dashboard.config.gui.host)
    port = pick(args.port, dashboard.config.gui.port)
    logger.info(f"DSLR Model Lab on http://{host}:{port}")
    webbrowser.open(f"http://{host}:{port}")
    dashboard.build().run(host=host, port=port, debug=args.debug)
