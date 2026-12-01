import argparse

from .utils import _pick
from .config import load_config
from .model import Model
from .dataset import Dataset
from .preprocess_data import SCHEMA

def run_predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = _pick(args.model, config.path.model_path)
    dataset_path = _pick(args.dataset, config.path.dataset_path)
    prediction_path = _pick(args.dest, config.path.prediction_path)


    if not model_path.exists():
        print(f"no model found at {model_path}, using weights = mean = 0 (run train first)")
    model = Model.load(model_path)
    df = Dataset.load_data(SCHEMA, dataset_path)
    print(df)
    for i, k in enumerate(df.iter_rows()):
        df['Hogwarts House'][i] = model.predict(k)
    df.write_csv(prediction_path)
