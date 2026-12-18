import json

import numpy as np
import pytest

from scripts import validation_ledger as vl
from scripts.stable_base2007 import build, stage1
from scripts.tests.test_stable_base2007_develop import _probs, _rows

INTERVAL = {"two_sided_level": 1 - 0.05 / 3, "draws": 2000, "seed": 1}


def _protocol(tmp_path, names=("dirt_peer",)):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "receipt.json").write_text(json.dumps({"receipt_sha": "r" * 64}))
    path = tmp_path / "protocol.json"
    stage1.draft(rows_dir, "stable-flat-2013-2015", list(names), path)
    return path


def test_draft_fixes_window_anchors_and_bonferroni(tmp_path):
    protocol = json.loads(_protocol(tmp_path, ("jrdb_sk_dirt_peer", "jrdb_sk", "dirt_peer")).read_text())
    assert protocol["frozen"] is False and protocol["comparisons"] == 3
    assert protocol["anchors"] == ["2013-01-01", "2013-07-01", "2014-01-01", "2014-07-01", "2015-01-01", "2015-07-01"]
    assert protocol["interval"]["two_sided_level"] == pytest.approx(1 - 0.05 / 3)
    assert set(protocol["materials"]) == {"S", "K"}


def test_run_refuses_an_unfrozen_protocol(tmp_path):
    path = _protocol(tmp_path)
    with pytest.raises(build.BuildError, match="NOT_FROZEN"):
        stage1.run(path, tmp_path / "out")


def test_freeze_seals_and_detects_later_changes(tmp_path):
    path = _protocol(tmp_path)
    sha = stage1.freeze(path)
    protocol = json.loads(path.read_text())
    assert protocol["protocol_sha"] == sha and protocol["frozen"] is True
    stage1.check(protocol)
    with pytest.raises(build.BuildError, match="NOT_A_DRAFT"):
        stage1.freeze(path)
    tampered = {**protocol, "anchors": protocol["anchors"][:2]}
    with pytest.raises(build.BuildError, match="PROTOCOL_SHA"):
        stage1.check(tampered)
    moved = {**protocol, "code": {**protocol["code"], "scripts/validation_ledger.py": "0" * 64}}
    resealed = stage1.seal({k: v for k, v in moved.items() if k != "protocol_sha"}, "protocol_sha")
    with pytest.raises(build.BuildError, match="CODE_CHANGED"):
        stage1.check(resealed)


def test_adjusted_interval_is_wider_than_95():
    rows = _rows(days=20)
    noisy = _probs(rows)
    noisy["win_probability"] = np.random.default_rng(3).uniform(0.05, 0.6, len(noisy))
    table = stage1._table(rows, {"h": _probs(rows)}, {"h": noisy})
    losses = stage1.ta.Losses(table)
    strata = np.zeros(len(losses.days), int)
    a = table[stage1.develop.flat.HEADS].to_numpy(float)
    b = table[[f"c_{h}" for h in stage1.develop.flat.HEADS]].to_numpy(float)
    wide = stage1.difference(losses, a, b, strata, INTERVAL)["winner_nll"]["interval"]
    narrow = stage1.difference(losses, a, b, strata, {**INTERVAL, "two_sided_level": 0.95})["winner_nll"]["interval"]
    assert wide[0] < narrow[0] and wide[1] > narrow[1]


def test_verdict_rules():
    ok = {m: {"interval": [-2.0, -1.0]} for m in stage1.METRICS}
    assert stage1.verdict(ok) == "IMPROVES"
    assert stage1.verdict({**ok, "top2_bce": {"interval": [-1.0, 0.5]}}) == "INCONCLUSIVE"
    assert stage1.verdict({**ok, "top3_bce": {"interval": [0.1, 0.5]}}) == "HARM"


def test_registered_bundle_uses_the_window_once(tmp_path):
    path = _protocol(tmp_path, ("jrdb_sk", "dirt_peer"))
    stage1.freeze(path)
    protocol = json.loads(path.read_text())
    ledger = tmp_path / "ledger.json"
    state = vl.read()
    state["entries"] = [e for e in state["entries"] if not e["id"].startswith(("stage1-", "stage2-"))]
    vl.write(state, ledger)
    for entry in stage1._entries(protocol, "2026-12-20"):
        vl.register({**entry, "source": "x"}, ledger)
    item = next(r for r in vl.read(ledger)["reservations"] if r["id"] == "stable-flat-2013-2015")
    assert vl.reservation_uses(vl.read(ledger), item) == [protocol["protocol_sha"]]
    with pytest.raises(build.BuildError, match="ALREADY_USED"):
        stage1.run(path, tmp_path / "out", ledger=ledger)
