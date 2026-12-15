"""A binary-observation BKT filter. Parameters below are demonstration priors."""

from typing import NamedTuple


class Params(NamedTuple):
    prior: float = 0.35
    learn: float = 0.12
    guess: float = 0.25
    slip: float = 0.1


DEFAULT = Params()


def predict(p, params=DEFAULT):
    return p * (1 - params.slip) + (1 - p) * params.guess


def update(p, correct, params=DEFAULT):
    yes = predict(p, params)
    posterior = p * (1 - params.slip) / yes if correct else p * params.slip / (1 - yes)
    return posterior + (1 - posterior) * params.learn


def recommend(p, n):
    if not n:
        return 1, 1, 3
    if p < 0.45:
        return 2, 1, 3
    if p < 0.8:
        return 1, 2, 3
    return 1, 3, 4
