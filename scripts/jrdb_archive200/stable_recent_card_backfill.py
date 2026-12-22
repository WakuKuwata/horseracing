"""Backfill late JRDB cards from captured originals or strictly lagged archives."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta

import pandas as pd

from . import candidate_sources, long_dataset
from . import stable_flat_walkforward_retrain as flat
from . import stable_forecast as publisher
from . import stable_recent_teacher_deploy as native

c, morning, odds, ability = flat.c, publisher.morning, publisher.odds, publisher.ability
KEYS = flat.KEYS
RELEASE = flat.FOUNDATION.parents[1] / "release/manifest.json"
UPPER = date(2026, 12, 3)
LOWER = date(2026, 11, 7)
KINDS = morning.KINDS | {"CHA", "CYB", "SED"}


def _dates(start):
    inventory, origin = long_dataset._inventory(c.ROOT, start, UPPER)
    captures = defaultdict(list)

    def include(record):
        stamp = record.get("day")
        return (
            stamp is not None
            and LOWER.isoformat() <= stamp <= UPPER.isoformat()
            and record["kind"] in KINDS
            and record["variant"] == "daily"
        )

    for receipt, block in candidate_sources.archive_members(
        c.ROOT, KINDS, lambda _: False, include=include
    ):
        for member in block:
            captures[member.day, member.kind].append((member, receipt))
    return inventory, origin, captures


class Archive:
    def __init__(self, pins, start=LOWER):
        self.pins = pins
        self.inventory, origin, self.later = _dates(start)
        self.pins[str(c.ROOT / origin["path"])] = origin["sha256"]
        base = (
            c.ROOT
            / "artifacts/source-exclusive180/dataset-base/qualification.final.json"
        )
        self.pins[str(base)] = origin["qualification_sha256"]
        self.release = flat.production._doc(RELEASE, "release_sha", pins)
        self.traces = {}
        self.base_form, self.base_prices = [
            pd.read_parquet(
                flat._checked_file(
                    RELEASE.with_name(name), self.release["files"][name], pins
                )
            )
            for name in ("form.parquet", "prices.parquet")
        ]
        prior_path = RELEASE.with_name("previous-runs.json")
        former = flat.production._doc(prior_path, "previous_sha", pins)
        c.require(
            former["release_sha"] == self.release["release_sha"],
            "BACKFILL_PRIOR_FORM_CERTIFICATE",
        )
        prior = former["file"]
        self.previous = pd.read_parquet(
            flat._checked_file(
                prior_path.with_name(prior["path"]), prior["sha256"], pins
            )
        )
        self.morning = publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
        pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
        self.saved = native._morning_raw(self.morning, self.morning["days"])

    def _archived(self, day, kind, *, optional=False):
        old = self.inventory.get(day, {}).get(kind, [])
        captured = self.later.get((day, kind), [])
        if kind == "SED":
            captured = [
                (m, receipt)
                for m, receipt in captured
                if morning.has_formal_details(m)
                and morning.sed_edition(day, datetime.fromisoformat(m.acquired_at))
                == "formal"
            ]
        if old:
            c.require(len(old) == 1, "BACKFILL_AMBIGUOUS_INVENTORY_MEMBER")
            record = old[0]
            member = long_dataset._member(c.ROOT, record, day)
            self.pins[record["path"]] = record["sha256"]
            receipt = "archived raw inventory"
        elif captured:
            member, receipt = max(
                captured, key=lambda item: (item[0].acquired_at, item[1])
            )
        else:
            c.require(optional, f"BACKFILL_{kind}_UNAVAILABLE")
            return None
        self.traces[f"{day}/{kind}"] = {**morning.reference(member), "receipt": receipt}
        return member

    def official_history(self, day):
        last = day - timedelta(days=publisher.ability.LAG)
        ends = tuple(
            date.fromisoformat(table.race_date.max())
            for table in (self.base_form, self.base_prices, self.previous)
        )
        archived_to = min(ends)
        candidates = {stamp for stamp, kind in self.later if kind == "SED"}
        candidates.update(
            stamp for stamp, kinds in self.inventory.items() if "SED" in kinds
        )
        dates = sorted(stamp for stamp in candidates if archived_to < stamp <= last)
        later = [
            m
            for stamp in dates
            if (m := self._archived(stamp, "SED", optional=True)) is not None
        ]
        rows = [publisher._result_fields(m) for m in later]
        old = (self.base_form, self.base_prices)
        corpus = tuple(
            pd.concat(
                [
                    frame.loc[frame.race_date.le(last.isoformat())],
                    *(
                        row[i]
                        for m, row in zip(later, rows, strict=True)
                        if m.day > ends[i]
                    ),
                ],
                ignore_index=True,
            )
            for i, frame in enumerate(old)
        )
        for frame in corpus:
            c.require(
                frame.race_date.max() <= last.isoformat()
                and not frame.duplicated(KEYS).any(),
                "BACKFILL_FUTURE_OR_DUPLICATE_FORM",
            )
        return corpus, later

    def _retrospective_cards(self, day):
        picks = {
            k: self._archived(day, k, optional=k not in morning.KINDS)
            for k in (morning.KINDS | {"CHA", "CYB"})
        }
        roster, comparisons, _, _ = long_dataset._entries(
            day, {name: [value] for name, value in picks.items() if value is not None}
        )
        c.require(bool(roster), "BACKFILL_EMPTY_ENTRY_FILE")
        cards = pd.DataFrame(roster).merge(
            pd.DataFrame(comparisons), how="left", on=KEYS, validate="one_to_one"
        )
        ids = set(cards[["race_id", "horse_number"]].itertuples(index=False, name=None))
        exercise = morning.workout_fields(picks, ids)
        for name in publisher.WORKOUT:
            cards[name] = [
                exercise[rid, number].get(name)
                for rid, number in cards[["race_id", "horse_number"]].itertuples(
                    index=False, name=None
                )
            ]
        return cards.reindex(columns=list(morning.ROW_DTYPES)).astype(
            morning.ROW_DTYPES
        )

    def project(self, day, starters=None):
        """Return one day's full pre-race card and lagged form, with source classification.

        The optional starter keys select an exact official completed field. When the
        contemporaneous snapshot differs, finish labels never enter its features.
        The revised archive card can be replayed as a retrospective field, separately.
        """
        stamp = day.isoformat()
        if stamp in self.saved:
            clock = datetime.fromisoformat(self.morning["days"][stamp]["cutoff"])
            cards = morning.build_features(day, self.saved[stamp], clock)
            role = "saved_morning_original"
        else:
            cards = self._retrospective_cards(day)
            role = "historical_reconstructed"
        cards = cards.loc[
            cards.entry_status.eq("started") & cards.track_code.isin((1, 2))
        ]
        if starters is not None:
            cards = self._select(cards, starters)
        cards = flat._order(cards)
        c.require(
            not cards.empty and not cards.duplicated(KEYS).any(),
            "BACKFILL_CARD_EMPTY_OR_DUPLICATE",
        )
        cards = cards.assign(
            field_size=cards.groupby("race_id", sort=False).horse_id.transform("size")
        )
        if role == "saved_morning_original":
            enriched, receipts, _, form = publisher._history_with_form(
                self.release, RELEASE, cards, day, clock
            )
            self.traces[f"{day}/live_history"] = receipts
        else:
            enriched, form = self._enrich_revised(cards, day)
        return enriched, form, role

    @staticmethod
    def _select(cards, starters):
        cards = cards.loc[cards.race_id.isin(starters.race_id)]
        joined = cards.merge(
            starters[KEYS], on=KEYS, how="inner", validate="one_to_one"
        )
        c.require(len(joined) == len(starters), "BACKFILL_ROSTER_MISSING_RUNNER")
        c.require(
            len(joined) == len(cards),
            "BACKFILL_ROSTER_NEEDS_FINAL_STARTER_RECONSTRUCTION",
        )
        return joined

    def _enrich_revised(self, cards, day):
        (form, prices), later = self.official_history(day)
        last = day - timedelta(days=publisher.ability.LAG)
        entrants = set(cards.horse_id)
        cards_form = form.loc[
            form.race_id.isin(form.loc[form.horse_id.isin(entrants), "race_id"])
        ]
        cards_prices = prices.loc[
            prices.race_id.isin(prices.loc[prices.horse_id.isin(entrants), "race_id"])
        ]
        by_date = defaultdict(dict)
        for stamp, rid, horse, number, status, order in self.previous.loc[
            self.previous.race_date.le(last.isoformat())
            & self.previous.horse_id.isin(entrants)
        ].itertuples(index=False, name=None):
            by_date[date.fromisoformat(stamp)][rid, horse, number] = (
                status,
                int(order) if pd.notna(order) else None,
            )
        for member in later:
            by_date[member.day].update(publisher._previous_rows(member, entrants))
        cards = morning.add_history(cards, by_date.items(), day)
        overall, by_surface = ability.form_history(cards_form)
        cards = ability.attach_form(
            cards,
            overall.loc[overall.horse_id.isin(entrants)],
            by_surface.loc[by_surface.horse_id.isin(entrants)],
        )
        cards = odds._join_history(cards, odds._past_odds(cards_prices))
        for name, col in zip(
            ("ref_win", "ref_place"), publisher.REF_FIELDS, strict=True
        ):
            cards[name] = odds._log_share(cards[col], cards.race_id)
        for name, col in publisher.loop.PEERS.items():
            cards[name] = cards[col] - cards.groupby("race_id", sort=False)[
                col
            ].transform("median")
        return cards, form
