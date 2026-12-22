import numpy as np
from scripts import jrdb_pedigree_after41_300 as experiment
from scripts import jrdb_pedigree_300_contexts as previous


def test_registered_proposals_are_new_pedigree_contrasts():
    records = experiment.definitions()
    assert len(records) == 300
    assert len({(r['feature'], r['subtract'], r['context']) for r in records}) == 300
    prior = {(r['feature'], r['subtract']) for r in previous.definitions()}
    assert not any((r['feature'], r['subtract']) in prior for r in records)
    assert all(r['feature'] != r['subtract'] for r in records)


def test_forecast_retains_each_original_race_total():
    base = np.array([.4, .5, .2, .3, .6])
    starts = np.array([0, 2])
    out = experiment.forecast(base, np.array([1., -1., 3., 0., -2.]), starts, .2)
    np.testing.assert_allclose(np.add.reduceat(out, starts), np.add.reduceat(base, starts), atol=1e-14, rtol=0)
