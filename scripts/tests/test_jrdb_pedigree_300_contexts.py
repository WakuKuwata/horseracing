import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_300_contexts as experiment


def test_trial_registry_has_300_different_feature_and_context_pairs():
    trials = experiment.definitions()
    assert len(trials) == 300
    assert len({(r['feature'], r['subtract'], r['context']) for r in trials}) == 300


def test_residual_preserves_each_incumbent_race_mass():
    base = np.array([.4, .5, .2, .3, .6])
    starts = np.array([0, 2])
    result = experiment.predict(base, np.array([1., -1., 3., 0., -2.]), starts, .2)
    np.testing.assert_allclose(np.add.reduceat(result, starts), np.add.reduceat(base, starts), rtol=0, atol=1e-14)
    np.testing.assert_allclose(experiment.predict(base, np.zeros(len(base)), starts, .2), base, rtol=0, atol=1e-14)


def test_metrics_use_one_winner_per_race():
    frame = pd.DataFrame({'race_id': ['a', 'a', 'b', 'b'], 'won': [True, False, False, True]})
    values = np.array([.4, .5, .3, .6])
    assert experiment.metrics(frame, values)['nll'] == np.mean(-np.log([.4, .6]))
