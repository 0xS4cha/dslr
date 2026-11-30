import argparse
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def stochastic_gradient_descent(model, epochs=100, learning_rate=0.01, batch_size=32, seed=0):
    rng = np.random.default_rng(seed)
    x = model.df[model.columns]

    mean = X.mean()
    X = X.fill_nan(mean)

def run_train(args: argparse.Namespace) -> None:
    model = load_model()
