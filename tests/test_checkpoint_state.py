import random

import numpy as np
import torch
from ignite.engine import Engine, Events
from ignite.handlers import EarlyStopping

from kgate.utils import RandomState, set_random_seeds


def _draw():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_random_state_round_trip():
    set_random_seeds(0)
    state = RandomState().state_dict()
    uninterrupted = _draw()
    RandomState().load_state_dict(state)
    resumed = _draw()
    assert uninterrupted == resumed


def test_early_stopping_counter_round_trip():
    scores = iter([1.0, 0.5, 0.4])
    trainer = Engine(lambda e, b: None)
    stopper = EarlyStopping(patience = 3, score_function = lambda e: next(scores), trainer = trainer)
    trainer.add_event_handler(Events.EPOCH_COMPLETED, stopper)
    trainer.run([0], max_epochs = 2)  # best 1.0 then one worse score
    saved = stopper.state_dict()
    assert saved["counter"] == 1 and saved["best_score"] == 1.0

    fresh = EarlyStopping(patience = 3, score_function = lambda e: 0.0, trainer = Engine(lambda e, b: None))
    fresh.load_state_dict(saved)
    assert fresh.counter == 1 and fresh.best_score == 1.0
