"""Project the adopted dirt foundation onto every settled card in the audit ledger."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import refine_stable_features as scoring
from . import stable_dirt_campaign as campaign
from . import stable_dirt_finish_margin_2023_replay as early
from . import stable_recent_card_backfill as backfill
from . import stable_three_year_race_ledger as universe

inputs, flat, adopted, c = campaign.inputs, campaign.flat, campaign.adopted, campaign.c
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = inputs.OUT.with_name("stable-dirt-three-year-inputs-20261204-v1")


def _models(pins):
    recent = flat.production._doc(early.study.OUT / "report.json", "report_sha", pins)
    first_margin = flat.production._doc(early.OUT / "report.json", "report_sha", pins)
    first_base = flat.production._doc(early.SOURCE / "report.json", "report_sha", pins)

    def read(folder, files):
        paths = {
            Path(path).name: flat._checked_file(folder / path, sha, pins)
            for path, sha in files.items()
        }
        return lgb.Booster(model_file=str(paths["model.txt"])), c.read(
            paths["model-inputs.json"]
        )

    first = "2023-07-01"
    return {
        first: {
            adopted.CONTROL: read(
                early.SOURCE, first_base["models"][1]["small_leaves"]["files"]
            ),
            adopted.MARGIN: read(
                early.OUT, first_margin["fits"][first][adopted.MARGIN]
            ),
        },
        **{
            anchor: {
                adopted.CONTROL: early.study.prior.reference._lookup(pins, anchor),
                adopted.MARGIN: read(early.study.OUT, record[adopted.MARGIN]),
            }
            for anchor, record in recent["fits"].items()
        },
    }


def _field_sizes(frame):
    return frame.assign(
        field_size=frame.groupby("race_id", sort=False).horse_id.transform("size")
    )


def _project_day(projector, day, starters):
    if day.isoformat() in projector.saved:
        stamp = day.isoformat()
        cutoff = datetime.fromisoformat(projector.morning["days"][stamp]["cutoff"])
        card = backfill.morning.build_features(day, projector.saved[stamp], cutoff)
    else:
        card = projector._retrospective_cards(day)
    selected = flat._join(starters[KEYS], card, card.columns.difference(KEYS))
    c.require(selected.track_code.eq(2).all(), "DIRT_REPLAY_CARD_SURFACE")
    selected = flat._order(_field_sizes(selected))
    enriched, form = projector._enrich_revised(selected, day)
    return scoring._field_context(enriched).assign(
        **dict(zip(flat.CLOCK, flat._clock_history(enriched, form).T, strict=True))
    )


@threadpool_limits.wrap(limits=1)
def run():
    pins = {}
    folder = c.ROOT / universe.OUT
    ledger = flat.production._doc(folder / "report.json", "report_sha", pins)
    truth = flat.production._table(
        folder / "runners.parquet", ledger["files"]["runners.parquet"], pins
    )
    truth = truth.loc[
        truth.track_code.eq(2) & truth.win.notna(), [*KEYS, *flat.production.LABELS]
    ]
    card = flat.production._doc(inputs.OUT / "report.json", "report_sha", pins)
    development = flat.production._table(
        inputs.OUT / "development.parquet",
        card["predictions_sha"]["development.parquet"],
        pins,
    )
    source_columns = development.columns.difference([*flat.production.LABELS, *HEADS])
    valid = development.loc[development.race_date.ge(universe.START.isoformat())]
    usable = valid[KEYS].merge(truth[KEYS], on=KEYS, how="inner", validate="one_to_one")
    observed = usable.groupby("race_id").size()
    complete = observed.index[
        observed.eq(truth.groupby("race_id").size().reindex(observed.index))
        & observed.eq(valid.groupby("race_id").size().reindex(observed.index))
    ]
    dense = valid.loc[valid.race_id.isin(complete), source_columns.tolist() + HEADS]
    missing = truth.loc[~truth.race_id.isin(complete)]
    projector = backfill.Archive(pins)
    # Add signed older cards to the late-2026 projector. Results remain D-7.
    original, origin = universe.archive._inventory(c.ROOT, universe.START, universe.END)
    c.require(
        origin == ledger["source_inventory"], "DIRT_REPLAY_CARD_INVENTORY_CHANGED"
    )
    for day, entries in original.items():
        alternatives = entries.get("BAC", [])
        if len(alternatives) > 1:
            kyi = universe.archive._member(c.ROOT, entries["KYI"][0], day)
            race_keys = universe._by_race(kyi).keys()
            entries["BAC"] = [
                record
                for record in alternatives
                if universe._by_race(
                    universe.archive._member(c.ROOT, record, day)
                ).keys()
                == race_keys
            ]
            c.require(len(entries["BAC"]) == 1, "DIRT_REPLAY_BAC_NOT_RECONCILED")
    projector.inventory.update(original)
    models = _models(pins)
    newer = defaultdict(list)
    for stamp, frame in missing.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        anchor = f"{day.year}-{1 if day.month < 7 else 7:02d}-01"
        newer[anchor].append(_project_day(projector, day, frame))
    for anchor, frames in sorted(newer.items()):
        rows = flat._order(pd.concat(frames, ignore_index=True))
        pred = adopted._predict_blend(rows, models[anchor], 2)
        dense = pd.concat(
            (dense, flat._join(rows[source_columns], pred, HEADS)), ignore_index=True
        )
    result = flat._order(
        flat._join(truth, dense, [*source_columns.difference(KEYS), *HEADS])
    )
    c.require(
        len(result) == len(truth)
        and result.race_id.nunique() == truth.race_id.nunique(),
        "DIRT_REPLAY_OFFICIAL_DENOMINATOR_INCOMPLETE",
    )
    store = ArtifactStore(OUT)
    path = store.write_parquet("historical.parquet", result)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "inputs": pins,
                "ledger_sha": ledger["report_sha"],
                "historical_races": int(result.race_id.nunique()),
                "projected_additional_races": int(missing.race_id.nunique()),
                "historical_prediction_sha": c.file_sha(path),
                "retrospective_starter_roster": True,
                "actual_same_day_market_odds_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
