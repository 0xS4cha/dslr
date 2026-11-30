from dataclass import field
from polars import Dataframe

@dataclass
class Model:
    self.df: Dataframe
    self.houses: list = []
    self.columns: list = []
    self.weights: float = 0.0
    self.means: float = 0.0


def load_model(config):
    model = Model()

    model.df = pl.read_csv(
        config.path.dataset_path,
        schema_overrides=SCHEMA,
        try_parse_dates=True
    )

    return model
