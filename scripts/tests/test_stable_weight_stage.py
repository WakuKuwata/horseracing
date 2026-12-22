import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_morning184 import common as c
from scripts.stable_base2007 import body_weight as study
from scripts.stable_weight_stage import bundle, weight

DAY, RACE = dt.date(2026, 12, 20), "202606050601"
FIELD = {"2024100001": 1, "2024100002": 2, "2024100003": 3}


def runs(seed=0, horses=30, days=12):
    rng, rows = np.random.default_rng(seed), []
    for h in range(horses):
        for d in sorted(rng.choice(300, rng.integers(0, days), replace=False)):
            w = float(rng.integers(400, 560)) if rng.random() > 0.05 else np.nan
            rows.append([f"{2020100000 + h}", pd.Timestamp("2026-03-01") + pd.Timedelta(days=int(d)), f"r{d:03d}{h}", w,
                         float(rng.integers(-20, 21)) if np.isfinite(w) and rng.random() > 0.1 else np.nan])
    return pd.DataFrame(rows, columns=weight.FIELDS).sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)


def test_columns_are_the_measured_ones():
    past, rng = runs(), np.random.default_rng(1)
    day = dt.date(2026, 10, 4)
    card = pd.DataFrame({"race_id": np.repeat(["a", "b"], 15), "horse_id": [f"{2020100000 + i}" for i in range(30)],
                         "horse_number": [*range(1, 16)] * 2, "race_date": day.isoformat(), "carried_weight": rng.integers(51, 59, 30).astype(float)})
    now = pd.DataFrame({"weight": rng.integers(400, 560, 30).astype(float), "diff": rng.integers(-10, 11, 30).astype(float)})
    own = card[["race_id", "horse_id", "horse_number"]].assign(day=pd.Timestamp(day), **now)
    everything = pd.concat([past.assign(horse_number=0), own]).sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    want = study.features(card, everything)
    got = weight.columns(card.race_id, card.carried_weight, weight.past(card.horse_id, past, day), now)
    assert list(got) == list(want) and got.bw_last.isna().any() and got.bw_last.notna().sum() > 15
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), rtol=0, atol=1e-5)


def test_a_run_of_the_last_week_and_later_runs_are_not_seen():
    past, day = runs(), dt.date(2026, 10, 4)
    horses = sorted(past.horse_id.unique())
    old = past.loc[past.day <= pd.Timestamp("2026-09-27")]
    pd.testing.assert_frame_equal(weight.past(horses, past, day), weight.past(horses, old, day))
    changed = past.assign(weight=past.weight.where(past.day <= pd.Timestamp("2026-09-27"), 700.0))
    pd.testing.assert_frame_equal(weight.past(horses, changed, day), weight.past(horses, past, day))


def receipt(root, slot, at, values, *, race=RACE, odds=5.0):
    """A committed computation as the automatic slots leave it: an entry page without weights and the odds page with them."""
    rows = [{"horse_id": h, "horse_number": n, "values": {"entry_status": s, "weight": w, "weight_diff": d}} for h, n, s, w, d in values]
    shared = {"source": "jra_official", "race_id": race, "race_date": DAY.isoformat()}
    official = [{**shared, "kind": "changes", "observed_at": "2026-12-20T08:00:00+09:00",
                 "rows": [{**r, "values": {"entry_status": "started"}} for r in rows]},
                {**shared, "kind": "odds", "observed_at": at, "rows": [{"horse_id": r["horse_id"], "values": {"odds": odds}} for r in rows]},
                {**shared, "kind": "changes", "observed_at": at, "rows": rows}]
    body = c.seal({"race_id": race, "race_date": DAY.isoformat(), "official_receipts": official,
                   "official_receipt_shas": [c.digest(r) for r in official]}, "receipt_sha")
    folder = root / DAY.isoformat() / "automatic184" / f"prediction-{race}-0000000000-{slot}"
    folder.mkdir(parents=True)
    (folder / "compute-receipt.json").write_text(json.dumps(body))
    (folder / "compute-receipt.committed.json").write_text(json.dumps({
        "status": "COMMITTED", "race_id": race, "receipt_file_sha": c.file_sha(folder / "compute-receipt.json"),
        "receipt_sha": body["receipt_sha"], "committed_at": at}))
    return folder


GOOD = [("2024100001", 1, "started", 480, -4), ("2024100002", 2, "started", 502, None), ("2024100003", 3, "started", 466, 0)]
LATE = dt.datetime.fromisoformat("2026-12-20T09:59:00+09:00")


def look(root, at=LATE, field=FIELD):
    return weight.published(root, RACE, DAY, field, at)


def test_the_first_complete_receipt_is_used(tmp_path):
    receipt(tmp_path, 60, "2026-12-20T09:00:00+09:00", [(*GOOD[0][:3], None, None), *GOOD[1:]])
    receipt(tmp_path, 30, "2026-12-20T09:20:00+09:00", GOOD)
    receipt(tmp_path, 15, "2026-12-20T09:40:00+09:00", [(*r[:3], r[3] + 2, r[4]) for r in GOOD])
    value, why = look(tmp_path)
    assert why is None and value["path"].endswith("-30") and [r["weight"] for r in value["rows"]] == [480, 502, 466]
    assert look(tmp_path, dt.datetime.fromisoformat("2026-12-20T09:10:00+09:00")) == (None, "WEIGHTS_NOT_PUBLISHED")
    assert look(tmp_path, dt.datetime.fromisoformat("2026-12-20T08:10:00+09:00")) == (None, "NO_RECEIPT")


def test_a_changed_field_or_a_changed_file_is_never_used(tmp_path):
    folder = receipt(tmp_path, 60, "2026-12-20T09:00:00+09:00", [*GOOD[:2], (*GOOD[2][:2], "cancelled", None, None)])
    assert look(tmp_path) == (None, "FIELD_DIFFERS")
    path = folder / "compute-receipt.json"
    path.write_text(path.read_text().replace("cancelled", "started").replace('"weight": null', '"weight": 480'))
    assert look(tmp_path) == (None, "RECEIPT_INVALID")
    receipt(tmp_path, 30, "2026-12-20T09:20:00+09:00", GOOD)
    assert look(tmp_path)[0]["path"].endswith("-30")
    (tmp_path / DAY.isoformat() / "automatic184" / f"prediction-{RACE}-0000000000-30/compute-receipt.committed.json").unlink()
    assert look(tmp_path)[0] is None


def test_a_weight_outside_the_limits_counts_as_not_published(tmp_path):
    receipt(tmp_path, 60, "2026-12-20T09:00:00+09:00", [(*GOOD[0][:3], 0, None), *GOOD[1:]])
    assert look(tmp_path) == (None, "WEIGHTS_NOT_PUBLISHED")


def test_the_odds_of_the_receipt_are_not_part_of_what_is_returned(tmp_path):
    receipt(tmp_path / "a", 60, "2026-12-20T09:00:00+09:00", GOOD, odds=5.0)
    receipt(tmp_path / "b", 60, "2026-12-20T09:00:00+09:00", GOOD, odds=99.0)
    a, b = look(tmp_path / "a")[0], look(tmp_path / "b")[0]
    assert a["rows"] == b["rows"] and "odds" not in json.dumps(a)


HORSES = [{"horse_id": h, "horse_number": n, "win_probability": w, "top2_probability": a, "top3_probability": b}
          for (h, n), w, a, b in zip({**FIELD, "2024100004": 4}.items(), (0.4, 0.3, 0.2, 0.1), (0.7, 0.6, 0.4, 0.3), (0.9, 0.8, 0.7, 0.6), strict=True)]
RECORD = {"weights": bundle.x28_release.WEIGHTS, "mix": bundle.place.MIX, "text_weight": bundle.comments.WEIGHT}
NOTE = {"reason": "COMMENTS_MISSING", "horses": [{"horse_id": h["horse_id"], "win": 0.0, "top3": 0.0} for h in HORSES]}


def test_scores_of_zero_give_the_foundation_and_others_keep_the_sums():
    flat = {h["horse_id"]: {"win": 0.0, "top2": 0.0, "top3": 0.0} for h in HORSES}
    out, _ = bundle.displayed(RECORD, HORSES, flat, NOTE)
    for k in bundle.HEADS:
        np.testing.assert_allclose([h[k] for h in out], [h[k] for h in HORSES], atol=1e-9)
    moved, kept = bundle.displayed(RECORD, HORSES, {h: {"win": 0.1 * i, "top2": 0.05 * i, "top3": 0.02 * i} for i, h in enumerate(flat)}, NOTE)
    assert not any(kept[k] for k in ("win", "place"))
    for n, k in enumerate(bundle.HEADS, 1):
        assert sum(h[k] for h in moved) == pytest.approx(n, abs=1e-8)
    assert moved[3]["win_probability"] > HORSES[3]["win_probability"]
    assert all(h["win_probability"] <= h["top2_probability"] <= h["top3_probability"] for h in moved)
    with pytest.raises(ValueError, match="WEIGHT_STAGE_RUNNERS"):
        bundle.displayed(RECORD, HORSES, {k: v for k, v in list(flat.items())[1:]}, NOTE)
