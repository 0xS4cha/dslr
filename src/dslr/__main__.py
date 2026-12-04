import argparse
import sys
import logging
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH
from .predict import run_predict
from .train import run_train
from .describe import run_describe
from .log import setup_logging
from .evaluate import run_evaluate
from .visualize import run_histogram, run_pair_plot, run_scatter_plot

logger = logging.getLogger(__name__)

def _run_gui(args: argparse.Namespace) -> None:
    """Launch the Dash dashboard (imported lazily to keep the CLI fast)."""
    from .gui import run_gui

    run_gui(args)


def _run_subcommand(name: str) -> None:
    """Run the CLI as if `name` had been passed as the subcommand."""
    sys.argv.insert(1, name)
    main()


def describe() -> None:
    """Entry point for the `describe` script."""
    _run_subcommand("describe")


def histogram() -> None:
    """Entry point for the `histogram` script."""
    _run_subcommand("histogram")


def scatter_plot() -> None:
    """Entry point for the `scatter_plot` script."""
    _run_subcommand("scatter_plot")


def pair_plot() -> None:
    """Entry point for the `pair_plot` script."""
    _run_subcommand("pair_plot")

def logreg_train() -> None:
    """Entry point for the `logreg_train` script."""
    _run_subcommand("train")

def logreg_predict() -> None:
    """Entry point for the `logreg_predict` script."""
    _run_subcommand("predict")


def positive_float(raw: str) -> float:
    """Argparse type: a finite float strictly greater than 0."""
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from None
    if not (value > 0 and value != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return value


def positive_int(raw: str) -> int:
    """Argparse type: an integer >= 1."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {raw!r}")
    return value


def ratio(raw: str) -> float:
    """Argparse type: a float in [0, 1[."""
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from None
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1[, got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the `dslr` argument parser with all its subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help=f"YAML config (default: {DEFAULT_CONFIG_PATH})")
    verbosity = common.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="only show warnings and errors")

    parser = argparse.ArgumentParser(prog="dslr")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", parents=[common], help="train the one-vs-rest logistic regression model")
    train.add_argument("--dataset", type=Path, help="dataset CSV")
    train.add_argument("--dest", type=Path, help="where to save the model")
    train.add_argument("--learning-rate", type=positive_float)
    train.add_argument("--iterations", type=positive_int, help="batch GD steps")
    train.add_argument("--epochs", type=positive_int, help="sgd / minibatch passes")
    train.add_argument("--batch-size", type=positive_int, help="minibatch size")
    train.add_argument("--val-split", type=ratio, help="hold-out ratio, 0 to disable")
    train.add_argument("--seed", type=positive_int)
    train.add_argument("--hand_default", type=float)
    train.add_argument("--optimizer", choices=("batch", "sgd", "minibatch"))
    train.set_defaults(func=run_train)

    predict = sub.add_parser("predict", parents=[common], help="predict the Hogwarts house of each student")
    predict.add_argument("--model", type=Path, help="model file to load")
    predict.add_argument("--dataset", type=Path, help="dataset of test")
    predict.add_argument("--dest", type=Path, help="where to save the predictions")
    predict.set_defaults(func=run_predict)

    evaluate = sub.add_parser("evaluate", parents=[common], help="compare the model accuracy with scikit-learn")
    evaluate.add_argument("--model", type=Path, help="model whose training settings are reused")
    evaluate.add_argument("--dataset", type=Path, help="labelled dataset CSV")
    evaluate.set_defaults(func=run_evaluate)

    gui = sub.add_parser("gui", parents=[common], help="interactive dashboard to compare training configs")
    gui.add_argument("--host", help="default: gui.host from the config")
    gui.add_argument("--port", type=positive_int, help="default: gui.port from the config")
    gui.add_argument("--debug", action="store_true", help="enable Dash hot reload / dev tools")
    gui.set_defaults(func=_run_gui)

    commands = (
        ("describe", "display statistics for every numerical feature", run_describe),
        ("histogram", "course with a homogeneous score distribution between houses", run_histogram),
        ("scatter_plot", "the two most similar features", run_scatter_plot),
        ("pair_plot", "scatter plot matrix of all features", run_pair_plot),
    )
    for name, help_text, func in commands:
        command = sub.add_parser(name, parents=[common], help=help_text)
        command.add_argument("--hand_default", type=float)
        command.add_argument("dataset", type=Path, help="dataset CSV")
        command.set_defaults(func=func)
    return parser


def main() -> None:
    """Parse the CLI arguments and run the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args()
    level = logging.DEBUG if args.verbose else logging.WARNING if args.quiet else logging.INFO
    setup_logging(level)
    try:
        args.func(args)
    except (OSError, ValueError, NotImplementedError) as error:
        logger.error("%s", error)
        logger.debug("traceback:", exc_info=True)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
