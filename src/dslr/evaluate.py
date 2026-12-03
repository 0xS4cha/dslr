from pathlib import Path
import polars as pl

from sklearn.linear_model import SGDRegressor

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from .preprocess_data import HOUSE_COL, SCHEMA
from .config import load_config
from .utils import _pick
from .model import Model
from .preprocess_data import Preprocessor

def make_model(meta):
    if meta.optimizer == "batch":
        clf = OneVsRestClassifier(LogisticRegression(max_iter=meta.iterations))
    else:
        clf = SGDClassifier(
            loss="log_loss",
            learning_rate="constant", eta0=meta.learning_rate,
            max_iter=meta.epochs, random_state=meta.seed,
        )
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), clf)



def run_evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model_path = Path(_pick(args.model, config.path.model_path))
    
    model = Model.load(model_path)
    
    evaluate_model = make_model(model.metadata)
    df = Preprocessor.load_data(SCHEMA, model.metadata.dataset_path).drop_nulls(HOUSE_COL)
    X = df.select(model.metadata.columns).to_numpy()
    y = df[HOUSE_COL].cast(pl.String).to_numpy()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=model.metadata.val_split, stratify=y, random_state=model.metadata.seed
    )

    evaluate_model = make_model(model.metadata).fit(X_train, y_train)
    print(X_train, X_val, len(X_val), len(X_train))
    print("train:", accuracy_score(y_train, evaluate_model.predict(X_train)))
    print("val:  ", accuracy_score(y_val, evaluate_model.predict(X_val)))