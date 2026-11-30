import argparse
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH
from .predict import run_predict
from .train import run_train
from .describe import run_describe

def describe():
    import sys
    sys.argv.insert(1, "describe")
    main()

def histogram():
    import sys
    sys.argv.insert(1, "histogram")
    main()

def scatter_plot():
    import sys
    sys.argv.insert(1, "scatter_plot")
    main()

def pair_plot():
    import sys
    sys.argv.insert(1, "pair_plot")
    main()

def positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number: {raw!r}") from None
    if not (value > 0 and value != float("inf")):
        raise argparse.ArgumentTypeError(f"must be a finite number > 0, got {raw!r}")
    return value


def positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ft_linear_regression")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train the one-vs-rest logistic regression model")
    train.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    train.add_argument("--dataset", type=Path, help="dataset CSV")
    train.add_argument("--dest", type=Path, help="where to save the model")
    train.add_argument("--learning-rate", type=positive_float)
    train.add_argument("--iterations", type=positive_int)
    train.add_argument("--seed", type=positive_int)
    train.add_argument("--hand_default", type=float)
    train.add_argument("--optimizer", choices=("batch", "sgd"))
    train.set_defaults(func=run_train)

    predict = sub.add_parser("predict", help="estimate the price for a mileage")
    predict.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    predict.add_argument("--model", type=Path, help="model file to load")
    predict.add_argument("--data", type=Path, help="dataset of test")
    predict.set_defaults(func=run_predict)

    describe = sub.add_parser("describe", help="")
    describe.set_defaults(func=run_describe)

    histogram = sub.add_parser("histogram", help="")
    histogram.set_defaults(func=run_describe)

    scatter_plot = sub.add_parser("scatter_plot", help="")
    scatter_plot.set_defaults(func=run_describe)

    pair_plot = sub.add_parser("pair_plot", help="")
    pair_plot.set_defaults(func=run_describe)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

if __name__ == "__main__":
    main()