"""Replay JRDB rider continuity and cross-surface transitions against turf v12."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id
from threadpoolctl import threadpool_limits

from . import stable_v12_turf_juvenile_lineage as reference

p, c, live = reference.p, reference.c, reference.v10
H, ROOT, LAG = reference.H, reference.ROOT, reference.LAG
KEYS, HEADS, METRICS = reference.keys, reference.heads, reference.metrics
replay, prior = reference.replay, reference.prior
DECODE = (
    "track_code",
    "distance",
    "finish_order",
    "abnormal_code",
    "corner_4",
    "jockey_code",
)
HISTORY = (
    "track_code",
    "distance",
    "finish_order",
    "abnormal_code",
    "corner_4",
    "jockey_id",
)
CARD = ("track_code", "distance", "jockey_id")
FAMILIES = (
    "rider_continuity",
    "rider_reunion",
    "rider_specific_response",
    "switch_response",
    "dirt_to_turf",
    "dirt_finish_drive",
    "rider_surface_transition",
    "combined",
)
SCOPES = (
    "all",
    "same_rider_fields",
    "switched_rider_fields",
    "mixed_surface_fields",
    "short",
    "middle",
    "long",
)
HOLDOUTS = ("2025", "2026", "morning")


def _formal(member):
    pub = live.publisher
    day = member.day
    fields = {f.name: f for f in pub.LAYOUT.fields}
    records, rejected, _ = pub.split_records(member.raw, pub.LAYOUT.data_length)
    c.require(not rejected, "TURF_TRANSITION_SED_FRAMING")
    stamp = day.strftime("%Y%m%d").encode()
    items = []
    for line, _, row in records:
        rid = pub.race_id_from_key(row[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        c.require(row[18:26] == stamp, "TURF_TRANSITION_SED_DATE")
        track, distance, finish, status, corner, jockey = (
            pub.decode_field(row, fields[name], line) for name in DECODE
        )
        if track not in (1, 2) or not (
            status in (0, 3, 4, 5, 6) or (status is None and (finish or 0) > 0)
        ):
            continue
        horse = pub.horse_id_from_blood_no(
            row[10:18].decode("ascii"), race_year=day.year
        )
        jockey_id = native_person_id("jockey", jockey)
        items.append(
            (
                day.isoformat(),
                rid,
                horse,
                int(row[8:10]),
                track,
                distance,
                finish,
                status,
                corner,
                jockey_id,
            )
        )
    return pd.DataFrame(items, columns=[*KEYS, *HISTORY])


class Runs:
    def __init__(self, history):
        data = history.sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        )
        c.require(
            not data[KEYS].duplicated().any(), "TURF_TRANSITION_DUPLICATE_RESULTS"
        )
        self.days = data.race_date.to_numpy(dtype="datetime64[D]").astype("int64")
        self.track = data.track_code.to_numpy(int)
        self.trip = data.distance.to_numpy(float)
        self.rider = data.jockey_id.astype("string").fillna("").to_numpy(str)
        roster = data.groupby("race_id").horse_number.transform("size").to_numpy(float)
        order = data.finish_order.to_numpy(float)
        abnormal = data.abnormal_code.isin((3, 4)).to_numpy(bool)
        valid = np.isfinite(order) & (order >= 1) & (order <= roster) & ~abnormal
        self.quality = np.where(
            valid, 0.5 - (order - 1) / np.maximum(roster - 1, 1), -0.5
        )
        corner = data.corner_4.to_numpy(float)
        self.drive = np.where(
            valid & (corner >= 1) & (corner <= roster),
            (corner - order) / np.maximum(roster - 1, 1),
            np.nan,
        )
        self.by_horse = data.groupby("horse_id", sort=False).indices

    def project(self, card):
        days = card.race_date.to_numpy(dtype="datetime64[D]").astype("int64")
        riders = card.jockey_id.astype("string").fillna("").to_numpy(str)
        result = np.zeros((len(card), 21))
        for i, (horse, day, rider, trip) in enumerate(
            zip(card.horse_id, days, riders, card.distance, strict=True)
        ):
            sequence = self.by_horse.get(horse)
            if sequence is None:
                continue
            end = np.searchsorted(self.days[sequence], day - LAG, side="right")
            latest = sequence[max(0, end - 16) : end]
            if not len(latest):
                continue
            last = latest[-1]
            weight = np.exp2((self.days[latest] - day) / 220)
            quality = self.quality[latest]
            turf = self.track[latest] == 1
            last_dirt = not turf[-1]
            target_distance = np.exp(-np.abs(self.trip[latest] - trip) / 380)
            own = np.dot(weight, quality) / (weight.sum() + 1.5)
            relative = quality - own

            def contrast(value, mask, regularizer=1.5):
                observed = np.isfinite(value) & (weight > 0)
                w = weight[observed] * mask[observed]
                return np.dot(w, value[observed]) / (w.sum() + regularizer)

            both_known = bool(rider and self.rider[last])
            known = self.rider[latest] != ""
            paired = (self.rider[latest] == rider) & known
            continuity = both_known and paired[-1]
            switched = both_known and not paired[-1]
            reunion = switched and paired.any()
            pair_support = np.dot(weight, paired)
            away = contrast(relative, known & ~paired)
            own_pair = contrast(relative, paired)
            pair_turf = contrast(relative, paired * turf * target_distance)
            pair_dirt = contrast(relative, paired * ~turf)
            turf_out = contrast(relative, turf * target_distance)
            dirt_out = contrast(relative, ~turf)
            dirt_drive = contrast(self.drive[latest], ~turf)
            turf_drive = contrast(self.drive[latest], turf)
            had_dirt = (~turf).any()
            transition = turf[1:] & ~turf[:-1]
            rider_known = known[1:] & known[:-1]
            changed = rider_known & (self.rider[latest][1:] != self.rider[latest][:-1])
            gain = np.r_[0, np.diff(quality)]
            change_response = contrast(gain, np.r_[False, changed] & turf)
            keep_response = contrast(gain, np.r_[False, rider_known & ~changed] & turf)
            dirt_response = contrast(gain, np.r_[False, transition])
            result[i] = [
                continuity,
                switched,
                reunion,
                last_dirt,
                had_dirt,
                pair_support,
                relative[-1],
                continuity * relative[-1],
                switched * relative[-1],
                own_pair,
                own_pair - away,
                pair_turf,
                pair_dirt,
                reunion * own_pair,
                switched * change_response + continuity * keep_response,
                last_dirt * (dirt_out - turf_out),
                last_dirt * (dirt_drive - turf_drive),
                last_dirt * dirt_response,
                continuity * last_dirt * pair_dirt,
                switched * last_dirt * relative[-1],
                last_dirt * relative[-1],
            ]
        return result


def _design(panel, card, data):
    def field(rows):
        return np.add.reduceat(rows, panel.starts) / panel.sizes

    distance = card.distance.to_numpy(float)[panel.starts]
    designs = {
        "rider_continuity": data[:, [0, 1, 7, 8]],
        "rider_reunion": data[:, [2, 5, 10, 13]],
        "rider_specific_response": data[:, [5, 9, 10, 11, 12]],
        "switch_response": data[:, [0, 1, 8, 14]],
        "dirt_to_turf": data[:, [3, 4, 15, 17, 20]],
        "dirt_finish_drive": data[:, [3, 15, 16, 17]],
        "rider_surface_transition": data[:, [2, 3, 11, 12, 18, 19]],
        "combined": data[
            :, [0, 1, 2, 3, 5, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20]
        ],
    }
    gates = {
        "all": np.ones(len(distance), bool),
        "same_rider_fields": field(data[:, 0]) >= 0.25,
        "switched_rider_fields": field(data[:, 1]) >= 0.30,
        "mixed_surface_fields": field(data[:, 4]) >= 0.28,
        "short": distance <= 1400,
        "middle": (distance > 1400) & (distance <= 2000),
        "long": distance > 2000,
    }
    return {
        key: live.research.incumbent.previous.form._standardize(
            pd.DataFrame(value), panel
        )
        for key, value in designs.items()
    }, gates


def _raw_input(pins, cards, saved_cards, signed, receipts):
    archive_manifest = reference._seal(
        reference.serving.artifact_root(ROOT) / "release/manifest.json",
        "release_sha",
        pins,
    )
    raw_path = reference.serving.artifact_root(ROOT) / "release/form.parquet"
    raw = pd.read_parquet(
        reference._checked(raw_path, archive_manifest["files"][raw_path.name], pins),
        columns=[*KEYS, *HISTORY],
    )
    baseline_registration = reference._seal(
        p.ROOT / live.STUDY / "registration.json",
        "registration_sha",
        pins,
    )
    for frame, path in (
        (cards, p.forecast.dirt.t.HISTORY),
        (saved_cards, p.forecast.c.REPLAY.with_name("morning-features.parquet")),
    ):
        pinned = reference._checked(
            path, baseline_registration["code_and_input_sha"][str(path)], pins
        )
        ids = pd.read_parquet(
            pinned, columns=[*KEYS, "jockey_id"], filters=[("track_code", "==", 1)]
        )
        pd.testing.assert_frame_equal(
            frame[KEYS].reset_index(drop=True), ids[KEYS].reset_index(drop=True)
        )
        frame["jockey_id"] = ids.jockey_id.to_numpy()
    capture = live.publisher.rank._manifest(
        p.forecast.c.MORNING, "jrdb-morning-dataset-v1"
    )
    sources = reference._morning_raw(capture, sorted(signed.race_date.unique()))
    observed = []
    by_edition, formal = {}, {}
    for stamp, members in sources.items():
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(capture["days"][stamp]["cutoff"])
        direct = live.publisher.morning.build_features(day, members, cutoff)
        current = signed.loc[signed.race_date.eq(stamp), KEYS].merge(
            direct[[*KEYS, *CARD]],
            on=KEYS,
            validate="one_to_one",
        )
        expected = current[KEYS].merge(
            saved_cards[[*KEYS, *CARD]], on=KEYS, validate="one_to_one"
        )
        pd.testing.assert_frame_equal(
            current, expected, check_dtype=False, check_exact=True
        )
        editions = live.publisher._recent(day - timedelta(days=LAG), cutoff)
        cutoff_refs = [live.publisher.morning.reference(m) for m in editions]
        c.require(
            receipts[stamp]["formal_sed"] == cutoff_refs, "TURF_TRANSITION_SED_PARITY"
        )
        shas = tuple(row["member_sha256"] for row in cutoff_refs)
        for digest, member in zip(shas, editions, strict=True):
            if digest not in formal:
                formal[digest] = _formal(member)
        if shas and shas not in by_edition:
            fresh = pd.concat([formal[digest] for digest in shas], ignore_index=True)
            c.require(
                fresh.race_date.gt(raw.race_date.max()).all(),
                "TURF_TRANSITION_SED_OVERLAP",
            )
            by_edition[shas] = Runs(pd.concat([raw, fresh], ignore_index=True))
        observed.append((stamp, shas))
    old = Runs(raw)
    return old, {stamp: by_edition.get(shas, old) for stamp, shas in observed}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(src)): c.file_sha(Path(src))
        for src in (__file__, reference.__file__, H.__file__)
    }
    active, evidence, signed, cards, saved_cards, _, _, clocks, coef, receipts = (
        reference._inputs(pins)
    )
    archive, snapshots = _raw_input(pins, cards, saved_cards, signed, receipts)
    panels, matrices, gates, coverage = {}, {}, {}, {}
    for (surface, period), panel in p._prepared():
        if surface != "turf":
            continue
        start = period == "morning"
        card = panel.rows[KEYS].merge(
            saved_cards if start else cards, on=KEYS, validate="one_to_one"
        )
        pd.testing.assert_frame_equal(
            card[KEYS], panel.rows[KEYS], check_dtype=False, check_exact=True
        )
        if start:
            pd.testing.assert_frame_equal(
                signed[KEYS], panel.rows[KEYS], check_dtype=False
            )
            values = signed[[f"candidate_{h}" for h in HEADS]].to_numpy(float)
            base = p.Panel(panel.rows.assign(**dict(zip(HEADS, values.T, strict=True))))
            data = np.concatenate(
                [
                    snapshots[stamp].project(block)
                    for stamp, block in card.groupby("race_date", sort=True)
                ]
            )
        else:
            base = replay._incumbent(
                panel, H._design(panel, card, clocks)[0][live.RECIPE["family"]], coef
            )
            data = archive.project(card)
        if period in HOLDOUTS:
            for metric in METRICS:
                num, den = base.base[metric]
                c.require(
                    abs(
                        num.sum() / den.sum()
                        - evidence["holdouts"][period]["candidate"][metric]
                    )
                    < 1e-12,
                    "TURF_TRANSITION_SIGNED_BASELINE",
                )
        X, G = _design(base, card, data)
        if start:
            shock = card.assign(
                win_odds=999.0, place_low=1.01, place_high=100.0, ref_win=99.0
            )
            changed = np.concatenate(
                [
                    snapshots[stamp].project(block)
                    for stamp, block in shock.groupby("race_date", sort=True)
                ]
            )
            np.testing.assert_array_equal(changed, data)
            new_X, new_G = _design(base, shock, changed)
            for key, val in X.items():
                np.testing.assert_array_equal(val, new_X[key])
            for key, val in G.items():
                np.testing.assert_array_equal(val, new_G[key])
        panels[period], matrices[period], gates[period] = base, X, G
        coverage[period] = {
            "races": len(base.sizes),
            "runners": len(card),
            "last_dirt_runners": int(data[:, 3].sum()),
            "rider_switch_runners": int(data[:, 1].sum()),
            "rider_reunion_runners": int(data[:, 2].sum()),
            "scopes": {k: int(v.sum()) for k, v in G.items()},
        }
        print(period, coverage[period], flush=True)
    rules = {
        c.digest(rule): rule
        for rule in (
            dict(family=f, penalty=r, share=w, scope=g)
            for f, r, w, g in product(
                FAMILIES, (0.04, 0.15, 0.4), (0.20, 0.45, 0.70), SCOPES
            )
        )
    }
    registration = c.seal(
        {
            "active_v12_release_sha": active["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "formal_sed_lag_days": LAG,
            "rules": rules,
            "fit": 2023,
            "select": 2024,
            "holdouts": HOLDOUTS,
            "saved_cutoffs": receipts,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fitted = {
        (family, penalty): prior.residual._fit(
            panels["2023"], matrices["2023"][family], penalty
        )
        for family, penalty in sorted(
            {(r["family"], r["penalty"]) for r in rules.values()}
        )
    }
    coeff = store.write_json(
        "coefficients.json",
        {
            f"{family}/{penalty}": val.tolist()
            for (family, penalty), val in fitted.items()
        },
    )
    dev = panels["2024"]
    board = {}
    for key, proposal in prior._forecast(
        dev, matrices["2024"], gates["2024"], fitted, rules
    ):
        gate = gates["2024"][rules[key]["scope"]]
        scores = p.accuracy._events(dev.rows, proposal, dev.labels)
        board[key] = [
            (scores[m][0][gate].sum() / dev.base[m][0][gate].sum()) - 1 for m in METRICS
        ]

    def priority(key):
        return max(board[key]), sum(board[key]), key

    shortlist = {
        min((key for key, rule in rules.items() if rule[field] == option), key=priority)
        for field, group in (("family", FAMILIES), ("scope", SCOPES))
        for option in group
    }
    fixed = {k: rules[k] for k in sorted(shortlist)}
    selection = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "shortlist": fixed,
            "best_2024": min(fixed, key=priority),
            "relative_2024": board,
            "coefficients_sha": c.file_sha(coeff),
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    paired, results, vectors = {}, {}, []
    for period in HOLDOUTS:
        panel = panels[period]
        for key, prob in prior._forecast(
            panel, matrices[period], gates[period], fitted, fixed
        ):
            rule = fixed[key]
            proof, days = replay._outcomes(panel, prob, gates[period], rule, period)
            paired.setdefault(key, {})[period] = days
            results.setdefault(key, {})[period] = proof
            if period == "morning":
                columns = {
                    f"{tag}_{head}": val[:, i]
                    for tag, val in (("v12", panel.p), ("candidate", prob))
                    for i, head in enumerate(HEADS)
                }
                vectors.append(
                    panel.rows[KEYS].assign(
                        candidate=key,
                        applied=gates[period][rule["scope"]][panel.races],
                        **columns,
                    )
                )
    morning_path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    paired_path = store.write_json("paired-days.json", paired)
    passes = [
        key
        for key, row in results.items()
        if all(row[y]["delta"] and max(row[y]["delta"].values()) < 0 for y in HOLDOUTS)
    ]
    limitations = [
        "Archive cards are retrospective, with historical outcomes restricted to D−7.",
        "Saved morning dates have been used in earlier studies.",
        "Prior outcomes include both flat surfaces; hurdle starts are outside this study.",
    ]
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "active_v12_release_sha": active["release_sha"],
                    "selection_sha": selection["selection_sha"],
                    "same_day_odds_used": False,
                    "market_mutation_invariance": True,
                    "v12_morning_exact": True,
                    "rules_screened": len(rules),
                    "rules_fixed": len(fixed),
                    "rules": fixed,
                    "best_2024": selection["best_2024"],
                    "coverage": coverage,
                    "results": results,
                    "passes_every_period": passes,
                    "limitations": limitations,
                    "morning_vectors_sha": c.file_sha(morning_path),
                    "paired_days_sha": c.file_sha(paired_path),
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
