# dslr

**Data Science × Logistic Regression**, a 42 post-common-core project.

The goal is to find each student's Hogwarts house from their grades, using a
**one-vs-rest logistic regression** written by hand (numpy only, no scikit-learn for training).
The project contains:

- the analysis tools required by the subject (`describe`, `histogram`, `scatter_plot`, `pair_plot`);
- training and prediction (`logreg_train`, `logreg_predict`) with three optimizers:
  batch, SGD and mini-batch;
- a comparison with scikit-learn (`evaluate`);
- **DSLR Model Lab**, a web dashboard that shows how each config parameter changes the model.

![Dashboard: Training tab](docs/screenshots/01_training.png)

---

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.14.

```bash
make install            # uv sync
```

Put the subject's datasets in `data/datasets/` (`dataset_train.csv`, `dataset_test.csv`).

## Quick start

| Command             | What it does                                                                |
|---------------------|-----------------------------------------------------------------------------|
| `make describe`     | Statistics for every numerical feature (count, mean, std, quartiles, skew…) |
| `make histogram`    | The course whose grade distribution is the most similar across houses      |
| `make scatter_plot` | The two most similar features (strongest correlation)                       |
| `make pair_plot`    | Scatter plot matrix of all features                                         |
| `make train`        | Trains the model with `config/default.yaml` and writes `data/model.json`    |
| `make predict`      | Predicts the houses of the test dataset into `data/houses.csv`              |
| `make evaluate`     | Compares the model's accuracy with scikit-learn on the same split           |
| `make gui`          | Starts the dashboard on <http://127.0.0.1:8050>                             |

You can also call the CLI directly. Command-line options override the config:

```bash
uv run dslr train --config config/sgd.yaml --learning-rate 0.03 --epochs 5
uv run dslr predict --model data/model.json --dataset data/datasets/dataset_test.csv
uv run logreg_train  # subject alias, same as `dslr train`
```

## Configuration

Everything is set in a YAML file (see `config/`). An unknown key makes loading fail,
so a typo never goes unnoticed.

```yaml
path:
  dataset_path: "data/datasets/dataset_train.csv"
  test_dataset_path: "data/datasets/dataset_test.csv"
  model_path: "data/model.json"
  prediction_path: "data/houses.csv"

training:
  features: [Astronomy, Herbology, Divination, ...]  # courses used (+ "Best Hand" allowed)
  optimizer: "batch"     # batch | sgd | minibatch
  learning_rate: 0.1
  iterations: 2000       # batch only
  epochs: 20             # sgd / minibatch
  batch_size: 32         # minibatch only
  val_split: 0.2         # share held out for validation, 0 to disable
  hand_default: 0.5      # value of "Best Hand" when missing (0 = Left, 1 = Right)
  seed: 42

gui:                     # optional
  host: "127.0.0.1"
  port: 8050
  max_runs: 8            # runs kept in memory for comparison
  sweeps:                # default values offered in the Sensitivity tab
    learning_rate: "0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3"
```

Provided presets:

| File                | Optimizer | Features | Purpose                                              |
|---------------------|-----------|----------|------------------------------------------------------|
| `default.yaml`      | batch     | 9        | reference config                                     |
| `batch.yaml`        | batch     | 9        | plain gradient descent                               |
| `sgd.yaml`          | sgd       | 9        | one sample per update, lr 0.01                       |
| `minibatch.yaml`    | minibatch | 9        | batches of 32                                        |
| `all_features.yaml` | minibatch | 13       | every feature, useless ones included                 |
| `minimal.yaml`      | batch     | 3        | only 3 features (Astronomy, Herbology, Ancient Runes) |
| `bad_features.yaml` | batch     | 2        | Arithmancy + Care of Magical Creatures, near random  |

## How the model works

1. **Preprocessing** (`preprocess_data.py`): each grade is standardised (mean and standard deviation
   computed on the training set only). Missing grades are replaced by the mean. `Best Hand` is
   encoded as 0/1.
2. **One-vs-rest** (`train.py`): one logistic classifier per house ("is it Gryffindor or not?").
   Each one minimises the log-loss
   `J(θ) = −1/m · Σ [ y·log(σ(Xθ)) + (1−y)·log(1−σ(Xθ)) ]`.
3. **Prediction** (`model.py`): the predicted house is the one whose classifier gives the highest score.
4. **Validation**: when `val_split > 0`, a stratified split (same house proportions) measures the
   accuracy on students never seen during training. The final model is then retrained on the whole dataset.

The model is saved as JSON (weights, means, standard deviations and training settings), so
`predict` and `evaluate` reproduce exactly the same preprocessing.

The `describe` statistics (`stats.py`) are computed by hand, without `numpy.mean`,
`numpy.std` or any equivalent, as the subject requires.

---

## DSLR Model Lab (dashboard)

```bash
make gui                                    # config/default.yaml
uv run dslr gui --config config/sgd.yaml --port 8060
```

The dashboard is a local tool (Dash + Plotly): runs are kept in server memory, with no database.

Every chart is in colour:

- each **run** gets its own colour (blue, orange, aqua, yellow, magenta, green, violet, red, in that
  order), plus its own dash style, marker and bar pattern, so runs stay distinguishable for colour-blind
  readers too. A run keeps its colour when other runs are deleted;
- each **house** has a fixed colour in every plot: Gryffindor red, Hufflepuff yellow, Ravenclaw blue,
  Slytherin green (each also with its own marker and dash style);
- heatmaps and ordered sweeps use a blue scale (darker = smaller value).

### Sidebar

The sidebar holds the configuration used by every tab:

- **Preset**: loads one of the `config/` files into the form.
- **Features**: white pills are the selected features (`all` / `none` to select or clear everything).
- **Optimisation**: optimizer, learning rate, seed, iterations / epochs / batch size, validation share
  and default value of `Best Hand`. Fields the chosen optimizer does not use are greyed out.
- **Train run**: trains a run with these settings (you can name it). Runs are added to the list
  at the bottom with their score; `×` deletes one, `clear` deletes them all.

### Training: compare runs

![Training tab](docs/screenshots/01_training.png)

- **KPIs** of the latest run, with the change from the previous run (▲ better / ▼ worse) and the
  parameters that changed (`optimizer minibatch → sgd`, `epochs 20 → 5`).
- **Log-loss J(θ)** and **accuracy** during optimisation, for each run. The x axis is in epochs
  (passes over the dataset) or in weight updates, on a linear or log scale. You can show train,
  validation or both, and the mean or a single house.
- **Final accuracy** per run (faded bar = train, solid bar = validation), and **training time vs accuracy**.
- **Comparison table**: highlighted cells differ between runs; struck-through values have no effect
  for that optimizer (e.g. `iterations` with SGD).

In the example, batch, mini-batch and SGD (only 5 epochs) all end around 98.5 % validation accuracy.
SGD converges in a fraction of an epoch, but updating the weights one sample at a time in Python makes it the slowest.

### Sensitivity: sweep one parameter

![Sensitivity tab](docs/screenshots/02_sensitivity.png)
![Sensitivity tab](docs/screenshots/06_pairplot.png)

Pick a parameter and a list of values; the rest of the sidebar stays fixed. For each value you get
train / validation accuracy, the cost curve, the final cost and the training time. A summary gives
the accuracy spread and the best and worst values.

Here, with batch, a learning rate of 0.001 has not finished converging after 2000 iterations
(final cost ≈ 0.28), while from 0.03 upwards the curves meet. Accuracy moves by less than 0.1 point.

### Features: ablation

![Features tab](docs/screenshots/03_features.png)

Two series of trainings based on the sidebar config:

- **left**, one feature is removed at a time. A blue bar (Δ < 0) means the feature helps;
  an orange bar (Δ ≥ 0) means it can be removed without losing anything;
- **right**, each feature is used alone (blue = in the current config, orange = not). The dotted
  line marks chance (25 %).

Arithmancy, Care of Magical Creatures and Best Hand do no better than chance. These are the
features to exclude, as the histograms confirm.

### Model: inside a run

![Model tab](docs/screenshots/04_model.png)

- **Learned weights θ** for each house and each (standardised) feature. The lighter the blue, the
  larger |θ|, so the more the feature weighs in the decision.
- **Confusion matrix** on validation: the diagonal holds the correct predictions.
- **Cost of each one-vs-rest classifier**, train and validation, to spot a house that is harder to separate.

### Data: explore the dataset

![Data tab](docs/screenshots/05_data.png)

Interactive versions of `histogram`, `scatter_plot` and `pair_plot`:

- **Separability per course**: the largest Kolmogorov-Smirnov statistic between two houses.
  Close to 0: the course is homogeneous across houses (the answer to the subject's question:
  *Care of Magical Creatures*). Close to 1: the course separates the houses well. Clicking a bar
  shows that course's histogram.
- **Pearson correlation** between courses. Clicking a cell shows the scatter plot of that pair.
  *Astronomy* and *Defense Against the Dark Arts* have r = −1: they are the two similar features,
  and keeping only one is enough.
- **Pair plot** of the chosen features, to see at a glance which ones separate the houses.

---

## Code layout

```
src/dslr/
├── __main__.py         CLI (argparse) and script entry points
├── config.py           loading and validation of the YAML config
├── dataset.py          CSV reading (polars)
├── preprocess_data.py  schema, standardisation, Best Hand encoding
├── stats.py            hand-written statistics (mean, std, percentiles, skew…)
├── describe.py         describe command (rich tables)
├── visualize.py        histogram / scatter_plot / pair_plot
├── train.py            sigmoid, log-loss, gradient, optimizers, stratified split
├── model.py            one-vs-rest model: prediction, JSON save and load
├── predict.py          predict command
├── evaluate.py         comparison with scikit-learn
├── experiment.py       traced runs (cost and accuracy curves), sweeps, ablation, KS
└── gui/
    ├── app.py          Dash layout and callbacks
    ├── figures.py      every Plotly chart
    ├── runs.py         in-memory run storage
    ├── theme.py        dark theme, run and house colours (+ dash, marker, pattern)
    └── assets/style.css
```

## License

MIT, see [LICENSE](LICENSE).
