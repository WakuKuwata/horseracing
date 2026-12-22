"""Build the D-7 reference and conditional conversion ledger for history_simple.

Late 2026 rows are retrospective JRDB reconstructions. The 2026-H2 deployment
coefficients are not fitted here. The outcome labels enter the error history
only AFTER the pre-retention probabilities are produced.
"""

import argparse
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_dirt_documented_exposure_runtime as exposure
from scripts.jrdb_archive200 import stable_dirt_release as surface
from scripts.jrdb_archive200 import stable_dirt_season_release as season
from scripts.jrdb_archive200 import stable_recent_teacher_flat_release as incident
from scripts.rolling_surfaces.retention_inputs import (
    BASE,
    EVENTS,
    H,
    K,
    OUT,
    age_root,
    c,
    cv,
    d,
    g,
)
from scripts.stable_rollover221 import flat_rows as f

s = surface.serving
v23 = exposure.direction
v20 = v23.incumbent.incumbent
root = c.ROOT
anchor = "2026-07-01"
start = date(2026, 11, 7)
folder = OUT.parents[1] / "dirt-production-v30"
RAW = list(dict.fromkeys(K + age_root.RAW))
panel = d.stock.reservoir.StockPanel


def table(path, pins):
    return d.flat.production._doc(path, "release_sha", pins)


def load_history(pins):
    proof = d.flat.production._doc(OUT / "inputs.json", "input_sha", pins)
    raw = d.f.fitting.OUT / "training_full.parquet"
    hist = pd.read_parquet(
        d.flat._checked_file(raw, proof["sources"][str(raw)], pins),
        columns=RAW,
        filters=[("track_code", "=", 2)],
    )
    path = OUT / "inputs.parquet"
    tape = pd.read_parquet(
        d.flat._checked_file(path, proof["sha"], pins), columns=K + EVENTS + BASE
    )
    data = hist.merge(tape, on=K, how="left", validate="one_to_one")
    assert (
        data.race_date.min().startswith("2016") and data.race_date.max() == "2026-11-01"
    )
    np.testing.assert_array_equal(data.race_date.ge("2021"), data.new_win.notna())
    assert data.new_win.count() == len(tape)
    assert proof["odds_invariant"] and proof["parity"]["2026"] == 0
    return data, proof["folds"][anchor]["fit"]


def connection(archive, days, pins):
    # The packaged 365-day ledger starts too late for the November targets.
    # Replay the same signed historical constructor over the full lookback.
    manifest = d.flat.production._doc(
        v20.peer.LONG / "manifest.json", "manifest_sha", pins
    )
    assert manifest["source_inventory"] == archive.release["archive"]
    form = archive.base_form
    old = form.loc[form.race_date.ge("2025-11-01") & form.track_code.eq(2)]
    with (
        patch.object(v20.trial, "FIRST_HISTORY", 2025),
        patch.object(v20.trial, "LAST_HISTORY", 2026),
    ):
        ledger, _ = v20.trial._archive(old, manifest, pins)
    directory = s.flat_connection_history_release_path(root).parent / "dirt"
    signed = d.flat.production._doc(
        directory / "historical-base.json", "history_base_sha", pins
    )
    archived = pd.read_parquet(
        d.flat._checked_file(
            directory / "historical-base.parquet", signed["data_sha"], pins
        )
    )
    pd.testing.assert_frame_equal(
        ledger.loc[ledger.race_date.ge(archived.race_date.min())].reset_index(
            drop=True
        ),
        archived,
        check_dtype=False,
        check_exact=True,
    )
    parts = [ledger]
    for day in days:
        originals = {k: archive._archived(day, k) for k in v20.native.CARD_KINDS}
        each, _ = v20.native._edition_ledger(
            day, originals, archive._archived(day, "SED")
        )
        parts.append(each)
    return f.flat._order(pd.concat(parts, ignore_index=True))


def foundation(archive, rows, form, ledgers, models):
    day = date.fromisoformat(rows.race_date.iloc[0])
    end = (day - timedelta(days=7)).isoformat()
    past = (day - timedelta(days=v20.trial.WIDTH + 6)).isoformat()
    previous = ledgers.loc[ledgers.race_date.between(past, end)]
    history = (
        previous,
        c.seal(
            dict(
                date=str(day),
                history_min_date=past,
                history_max_date=end,
                retrospective=True,
            ),
            "history_sha",
        ),
    )
    ukc = v23.incumbent.ukc
    birthdays, _ = ukc._births(archive._archived(day, "UKC"), set(rows.horse_id))
    card = ukc._features(rows, rows.horse_id.map(birthdays))
    v23model, expert = models
    turns = v23model[2]["venue_dirt_turn"]
    begin = (day - timedelta(days=v23.turn.WINDOW + 6)).isoformat()
    clock = v23.projection._clock_ledger(form, turns, begin, end)
    projected = v23.turn.project(card, clock, turns)

    def raw(x):
        intermediate = v23._mix(
            x,
            s.flat_turn_specialist_release_path(root).parent / "dirt",
            history,
            v23model,
        )[0][v23.CANDIDATE]
        final, _ = exposure.predict(x, intermediate, history=history, loaded=expert)
        pd.testing.assert_frame_equal(
            rows[K], final[K], check_dtype=False, check_exact=True
        )
        return final[H].to_numpy(float)

    pred = raw(projected)
    np.testing.assert_array_equal(pred, raw(projected.assign(**d.f.parent.ODDS_PROBES)))
    return pred


def package(path, pins):
    doc = table(path, pins)
    return {
        name: d.flat._checked_file(path.parent / name, sha, pins)
        for name, sha in doc["files"].items()
    }


def specialized(pins):
    def load(files):
        model = surface.lgb.Booster(model_file=str(files["model.txt"]))
        spec = c.read(files["inputs.json"])
        assert model.feature_name() == spec["numeric"] + spec["categorical"]
        return model, spec

    one = package(s.surface_release_path(root), pins)
    two = package(s.season_release_path(root), pins)
    return load(one), load(two), pd.read_parquet(one["context-rates.parquet"])


def blend(rows, prior, form, base, specialists):
    sizes = rows.groupby("race_id", sort=False).size().to_numpy()
    metres = rows.distance.to_numpy(int)
    one, two, rates = specialists
    enriched = surface._hydrate(
        rows, form, prior.loc[prior.horse_id.isin(rows.horse_id)], rates
    )
    assert enriched[K].equals(rows[K])

    def calculate(card):
        def score(model, spec):
            raw = model.predict(
                surface.design_matrix(card, spec),
                num_iteration=surface.TREES,
                raw_score=True,
                num_threads=1,
            )
            return surface.refinement._marginals(
                raw + surface.refinement._offset(card), sizes, surface.TEMPERATURES
            )

        weight = np.asarray(g.distance.WEIGHTS)[
            np.searchsorted(g.distance.LIMITS, metres), None
        ]
        return season.validated._blend(
            base + weight * (score(*one) - base), base, score(*two), metres
        )

    revised = calculate(enriched)
    np.testing.assert_array_equal(
        revised, calculate(enriched.assign(**d.f.parent.ODDS_PROBES))
    )
    return revised


def ratings(pins, form, horses):
    files = package(s.dirt_opponent_release_path(root), pins)
    states = pd.read_parquet(files["rating-state.parquet"])
    old = pd.read_parquet(
        files["rating-ledger.parquet"], filters=[("horse_id", "in", list(horses))]
    )
    recent = form.loc[form.race_date.gt("2026-11-01")]
    prior = pd.Index(states.horse_id)
    names = prior.append(
        pd.Index(recent.horse_id.unique()).difference(prior, sort=False)
    )
    research = g.product.research
    rating = np.zeros((len(research.PROFILE), len(names)))
    rating[:, : len(prior)] = states[list(research.PROFILE)].to_numpy(float).T
    update = np.zeros(len(names), dtype=np.int64)
    update[: len(prior)] = states.updated_day.to_numpy(np.int64)
    added = research._ledger(recent, pd.Index(horses), names, rating, update)
    return pd.concat([old, added], ignore_index=True)


def incidents(pins, members):
    files = package(incident.release_path(root), pins)
    old = pd.read_parquet(files[incident.ARCHIVE_FILE])
    kernel = incident.increment.parent
    extra = kernel._table(
        [item for member in members for item in kernel._parse_sed(member)]
    )
    assert old.day.max() < extra.day.min()
    return kernel._ledger(pd.concat([old, extra], ignore_index=True))


@threadpool_limits.wrap(limits=1)
@patch.object(g.dirt.parents, "_panel", d.stock._panel)
def build(extension, output):
    pins = {}
    old, fit = load_history(pins)
    report = d.flat.production._doc(extension / "report.json", "report_sha", pins)
    last = date.fromisoformat(report["covered_through"])
    assert report["period"]["start"] == str(start) and last < date(2027, 1, 1)
    path = extension / "flat-rows.parquet"
    data = pd.read_parquet(d.flat._checked_file(path, report["files"][path.name], pins))
    archive = f.Archive(pins, start=start, upper=last)
    official, _ = f.official_days(pins)
    days = f.race_days(archive, start, last, official)
    assert {str(day) for day in days} == set(data.race_date)
    assert all(report["days"][str(day)]["status"] == "FORMAL" for day in days)
    dirt = data.loc[data.track_code.eq(2)].reset_index(drop=True)
    hist = pd.concat([old[RAW], dirt[RAW]], ignore_index=True)
    (whole, _), members = archive.official_history(last)
    print("loaded", len(hist), len(dirt), len(members), flush=True)
    ledger = connection(archive, [m.day for m in members], pins)
    opp = ratings(pins, whole, dirt.horse_id.unique())
    adverse = incidents(pins, members)
    models = (
        v23.load(s.flat_turn_specialist_release_path(root).parent / "dirt"),
        exposure.load(s.flat_exposure_specialist_release_path(root).parent / "dirt"),
    )
    for fn in [
        s.flat_turn_specialist_release_path,
        s.flat_exposure_specialist_release_path,
    ]:
        table(fn(root), pins)
    specialists = specialized(pins)
    prior = pd.read_parquet(
        f.flat._checked_file(f.REFERENCE, pins[str(f.REFERENCE)], pins)
        if str(f.REFERENCE) in pins
        else f.REFERENCE,
        columns=surface.CARD_COLS,
    )
    pins[str(f.REFERENCE)] = c.file_sha(f.REFERENCE)
    prior = pd.concat([prior, data[surface.CARD_COLS]], ignore_index=True)
    weights = d.deployed()
    pins.update(d.pins)
    parts = []
    for stamp, block in dirt.groupby("race_date"):
        end = (date.fromisoformat(stamp) - timedelta(days=7)).isoformat()
        form = whole.loc[whole.race_date.le(end)]
        rows = block.drop(columns=d.labels).reset_index(drop=True)
        assert not set(d.f.parent.ODDS_PROBES).intersection(rows)
        p = foundation(archive, rows, form, ledger, models)
        q = rows[K + ["age"]].assign(**dict(zip(H, p.T, strict=True)))
        x = cv.features(q, hist.loc[hist.race_date.le(end) & hist.finish_order.ge(1)])
        converted = cv.predict(q, x.to_numpy(), 3, False, fit)
        small = rows.field_size.lt(8).to_numpy()
        converted[small] = p[small]
        mixed = blend(
            rows, prior.loc[prior.race_date.le(end)], form, converted, specialists
        )
        controls = panel(rows, mixed)
        values = d.revised(
            controls, weights, rows[d.f.graph.upper.CARD_COLS], opp, adverse
        )["v13"]
        values[small, 2] = values[small, 1]
        part = block[RAW + EVENTS].copy()
        part[BASE] = values
        parts.append(part)
        print(stamp, len(part), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    frame = f.flat._order(pd.concat([old, *parts], ignore_index=True))
    assert not frame.duplicated(["race_date", "horse_id"]).any()
    use = frame.race_date.ge("2021")
    assert frame.loc[use, BASE + EVENTS].notna().all().all()
    assert frame.loc[~use, BASE + EVENTS].isna().all().all()
    file = output / "history.parquet"
    frame.to_parquet(file, index=False)
    record = dict(
        first=frame.race_date.min(),
        last=frame.race_date.max(),
        rows=len(frame),
        races=frame.race_id.nunique(),
        extension_races=dirt.race_id.nunique(),
        extension_rows=len(dirt),
        anchor=anchor,
        cutoff_days=7,
        sha=c.file_sha(file),
        sources=pins,
        code=c.file_sha(__file__),
        members=archive.traces,
        market_prices_used=False,
        prediction_history="2021-01-01",
        source="Retrospective JRDB, flat_rows; July v24 root -> conversion (8+) -> dirt specialists -> draw, pace, opponent, incident; pre-retention paid probabilities.",
    )
    c.write(output / "history.json", c.seal(record, "history_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", type=Path, default=folder / "extension")
    parser.add_argument("--output", type=Path, default=folder / "fit")
    args = parser.parse_args()
    build(args.extension, args.output)
