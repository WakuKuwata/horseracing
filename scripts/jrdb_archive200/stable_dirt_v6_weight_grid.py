"""Independently search the outer and inner weights of the deployed dirt mixture."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

import numpy as np

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_dirt_expert_consensus as consensus
from . import stable_dirt_seasonal_update_gates as gates

t, d, a, c, mix, cal, common = (
    gates.t,
    gates.d,
    gates.a,
    gates.c,
    gates.mix,
    gates.cal,
    gates.common,
)
PRED, METRICS = gates.PRED, gates.METRICS
V5, V6 = "v5", "v6"
BANDS = ("short", "middle", "long")
BASE_W = (0.25, 0.5, 0.5)
BASE_Q = (0.125,) * 3
OUTER = ((0.1875, 0.25, 0.3125, 0.375), (0.375, 0.5, 0.625), (0.25, 0.375, 0.5, 0.625))
INNER = (0.0625, 0.125, 0.1875)
ARCHIVE = mix.release.STUDIES / "stable-dirt-archived-adoption-20261201-v1"
FAMILIES = ("outer_only", "inner_only", "both")


def _cases():
    records = []
    for outer, inner in product(product(*OUTER), product(INNER, repeat=3)):
        if outer == BASE_W and len(set(inner)) == 1:
            continue
        family = (
            "inner_only"
            if outer == BASE_W
            else "outer_only"
            if inner == BASE_Q
            else "both"
        )
        records.append({"family": family, "outer": list(outer), "inner": list(inner)})
    return [{**r, "id": common.digest(r)} for r in records]


def _probabilities(base, edge, innovation, sizes, index, outer, inner):
    w = np.repeat(np.asarray(outer)[index], sizes)[:, None]
    q = np.repeat(np.asarray(inner)[index], sizes)[:, None]
    return base + w * (edge + q * innovation)


def _certify(values, starts):
    c.REQUIRE(
        np.isfinite(values).all()
        and values.min() >= -1e-12
        and values.max() <= 1 + 1e-12
        and np.all(np.diff(values, axis=1) >= -1e-12)
        and np.allclose(
            np.add.reduceat(values, starts, axis=0), [1, 2, 3], atol=1e-10, rtol=0
        ),
        "DIRT_V6_WEIGHT_INVALID",
    )


def _cohort(period, rows, base, anchors, expected):
    labels = d.refine.prev._fast_layout(rows)
    sizes = labels[0]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    masks = d._fields(rows, sizes)
    index = np.select([masks["short"], masks["middle"]], [0, 1], default=2)
    days = rows.race_date.to_numpy()[starts]
    v5, v6 = anchors[V5], anchors[V6]
    old_w = np.repeat(np.asarray(BASE_W)[index], sizes)[:, None]
    edge = (v5 - base) / old_w
    innovation = (v6 - v5) / (old_w * BASE_Q[0])
    for candidate in (base + edge, base + edge + innovation):
        _certify(candidate, starts)
    c.REQUIRE(
        np.allclose(
            _probabilities(base, edge, innovation, sizes, index, BASE_W, BASE_Q),
            v6,
            atol=1e-12,
            rtol=0,
        )
        and np.allclose(
            _probabilities(base, edge, innovation, sizes, index, BASE_W, (0.0,) * 3),
            v5,
            atol=1e-12,
            rtol=0,
        ),
        "DIRT_V6_ANCHOR_REPLAY_DIFFERS",
    )
    events = {key: a._events(rows, p, labels) for key, p in anchors.items()}
    scores = {key: d._summaries(ev, masks) for key, ev in events.items()}
    for key, cohort in scores.items():
        c.REQUIRE(
            all(
                row["races"] == expected[key][band]["races"]
                and all(abs(row[m] - expected[key][band][m]) <= 1e-12 for m in METRICS)
                for band, row in cohort.items()
            ),
            "DIRT_V6_ANCHOR_SCORE_DIFFERS",
        )
    return (
        period,
        rows,
        base,
        edge,
        innovation,
        labels,
        sizes,
        starts,
        masks,
        index,
        days,
        events,
        scores,
    )


def _sum_metrics(events, mask):
    return np.asarray(
        [(events[m][0][mask].sum(), events[m][1][mask].sum()) for m in METRICS]
    )


def _score_map(values):
    return {m: float(n / k) for m, (n, k) in zip(METRICS, values, strict=True)}


def _development(batch, grid, store):
    (
        year,
        rows,
        base,
        edge,
        innovation,
        labels,
        sizes,
        starts,
        masks,
        index,
        days,
        _,
        controls,
    ) = batch
    summaries = {}
    for band, outer in enumerate(OUTER):
        region = masks[BANDS[band]]
        for w, q in product(outer, INNER):
            rates = np.asarray(BASE_W).copy()
            shares = np.asarray(BASE_Q).copy()
            rates[band], shares[band] = w, q
            p = _probabilities(base, edge, innovation, sizes, index, rates, shares)
            _certify(p, starts)
            summaries[band, w, q] = _sum_metrics(a._events(rows, p, labels), region)
    board = []
    for rule in grid:
        parts = [
            summaries[i, w, q]
            for i, (w, q) in enumerate(zip(rule["outer"], rule["inner"], strict=True))
        ]
        metrics = {"all_dirt": _score_map(np.sum(parts, axis=0))}
        metrics.update(
            {name: _score_map(v) for name, v in zip(BANDS, parts, strict=True)}
        )
        gaps = {
            key: t.ctx._all_deltas(metrics, reference)
            for key, reference in controls.items()
        }
        relative = {
            band: {m: gaps[V6][band][m] / controls[V6][band][m] for m in METRICS}
            for band in metrics
        }
        overall = max(relative["all_dirt"].values())
        cautious = max(
            overall, *relative["long"].values(), relative["middle"]["top2_brier"]
        )
        board.append(
            {
                **rule,
                "metrics": metrics,
                "delta": gaps,
                "overall": overall,
                "distance_guard": cautious,
            }
        )
    outcome = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": controls,
        "rules": board,
    }
    store.write_json(f"{year}/results.json", outcome)
    print(year, len(sizes), "races", len(board), "independent settings", flush=True)
    return outcome


def _replay(batch, selected, store):
    (
        year,
        rows,
        base,
        edge,
        innovation,
        labels,
        sizes,
        starts,
        masks,
        index,
        days,
        events,
        controls,
    ) = batch
    board = []
    forecasts = {}
    for rule in selected:
        p = _probabilities(
            base, edge, innovation, sizes, index, rule["outer"], rule["inner"]
        )
        _certify(p, starts)
        current = a._events(rows, p, labels)
        metric = d._summaries(current, masks)
        out = {
            **rule,
            "metrics": metric,
            "delta": {
                key: t.ctx._all_deltas(metric, scores)
                for key, scores in controls.items()
            },
            "paired_day95": {
                key: {
                    name: d._paired(current, old, region, days)
                    for name, region in masks.items()
                    if region.any()
                }
                for key, old in events.items()
            },
        }
        if year == "morning":
            out["leave_one_day_out"] = cal._omit_a_day(current, events, days)
        board.append(out)
        forecasts.update(
            {f"{rule['id']}_{pname}": p[:, j] for j, pname in enumerate(PRED)}
        )
    store.write_parquet(f"{year}/predictions.parquet", rows[c.KEYS].assign(**forecasts))
    report = {
        "races": len(sizes),
        "days": len(set(days)),
        "anchors": controls,
        "rules": board,
    }
    store.write_json(f"{year}/results.json", report)
    print(year, len(sizes), "races", len(board), "frozen settings", flush=True)
    return report


def _archival_extra(year, rows, report, refs):
    out = report["outputs"]
    page = f"{year}/predictions.parquet"
    evaluated = mix._read(ARCHIVE / page, out[page], refs)
    anchors = {
        KEY: mix._aligned(
            rows, evaluated.rename(columns={f"{src}_{col}": col for col in PRED})
        )
        for KEY, src in ((V5, "v5"), (V6, "fixed_12_5"))
    }
    path = f"{year}/global/predictions.parquet"
    all_fields = mix._read(ARCHIVE / path, out[path], refs)
    base = mix._aligned(
        rows,
        all_fields.loc[all_fields.race_id.isin(rows.race_id)].reset_index(drop=True),
    )
    scores = report["scored"][year]["scores"]
    return base, anchors, {V5: scores["v5"], V6: scores["fixed_12_5"]}


def run(output):
    store = ArtifactStore(output.resolve())
    refs = {}

    def read(path, seal):
        refs[str(path)] = common.file_sha(path)
        return c._sealed(path, seal)

    old = read(gates.ORIGINAL / "report.json", "report_sha")
    strict = read(gates.STRICT / "report.json", "report_sha")
    original = read(gates.ORIGINAL / "selection.json", "selection_sha")
    context = read(cal.STUDY / "report.json", "report_sha")
    source = read(cal.STUDY / "selection.json", "selection_sha")
    detail = read(mix.release.EVIDENCE / "report.json", "report_sha")
    extra = read(ARCHIVE / "report.json", "report_sha")
    live = read(c.serving.season_release_path(mix.release.ROOT), "release_sha")
    active = c.serving.season_activation(mix.release.ROOT, now=datetime.now(UTC))
    refs[str(Path(__file__))] = common.file_sha(Path(__file__))
    c.REQUIRE(
        active
        and active["release_sha"] == live["release_sha"]
        and live["training_report_sha"] == strict["report_sha"]
        and live["adoption_report_sha"] == extra["report_sha"]
        and live["dirt_weights"] == list(BASE_W)
        and live["replacement_share"] == BASE_Q[0]
        and live["distance_limits_metres"] == [1400, 1800]
        and refs[str(gates.ORIGINAL / "selection.json")]
        == old["outputs"]["selection.json"]
        and refs[str(cal.STUDY / "selection.json")]
        == context["outputs"]["selection.json"],
        "DIRT_V6_FORMULA_PROVENANCE_CHANGED",
    )
    recipe = original["rules"][0]["id"]
    grid = _cases()
    registration = common.seal(
        {
            "v6_release_sha": live["release_sha"],
            "rules": grid,
            "fits": 0,
            "market_prices_at_target_used": False,
            "weights": {
                "outer": OUTER,
                "inner": INNER,
                "v5_outer": BASE_W,
                "v6_inner": BASE_Q,
            },
            "formula": "global + outer * ((old_specialist - global) + inner * (strict_preceding_specialist - old_specialist))",
            "selection": "2024 only. Minimize worst relative proper-score change to v6 and retain the distance guarded alternative and one guarded rule per family.",
            "overlap": "Preceding-share-zero specialist weight controls from v5 are outside the candidates, and constant preceding shares with the v5 outer vector are excluded. Earlier condition- and latent-score-based mixtures are distinct.",
            "existing_evaluation": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    batch, _ = gates._development(refs, context, source, old)
    _, rows, p, e = batch
    name = "2024/predictions.parquet"
    q = mix._read(cal.STUDY / name, context["outputs"][name], refs)
    base = mix._aligned(rows, q.rename(columns={f"base_{col}": col for col in PRED}))
    development = _development(
        _cohort(
            "2024",
            rows,
            base,
            {V5: p[gates.V5], V6: p[gates.FIXED]},
            {V5: e[gates.V5], V6: e[gates.FIXED]},
        ),
        grid,
        store,
    )
    picks = {}
    for group, metric in (
        ("overall", "overall"),
        ("distance_guard", "distance_guard"),
        *((f, "distance_guard") for f in FAMILIES),
    ):
        rules = [
            r
            for r in development["rules"]
            if group in ("overall", "distance_guard") or r["family"] == group
        ]
        picks[group] = min(rules, key=lambda r: (r[metric], r["overall"], r["id"]))[
            "id"
        ]
    finalists = [r for r in grid if r["id"] in picks.values()]
    store.write_json(
        "selection.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "picks": picks,
                "rules": finalists,
                "development_sha": common.file_sha(store.root / "2024/results.json"),
            },
            "selection_sha",
        ),
    )
    past = mix._read(
        t.HISTORY,
        context["source_pins"][str(t.HISTORY)],
        refs,
        list(dict.fromkeys([*c.KEYS, *c.LABELS, "track_code", "distance"])),
    )
    historical = past.loc[past.track_code.eq(2)]
    reports = {}
    for year in ("2020", "2021", "2023", "2025", "2026", "morning"):
        cards = (
            mix._morning(refs, detail)[1]
            if year == "morning"
            else historical.loc[historical.race_date.str.startswith(year)].reset_index(
                drop=True
            )
        )
        if year in ("2020", "2021"):
            base, anchors, expected = _archival_extra(year, cards, extra, refs)
        else:
            pin, source_dir = (
                (strict, gates.STRICT)
                if year in ("2026", "morning")
                else (old, gates.ORIGINAL)
            )
            _, cards, data, expected = gates._cohort(
                year, cards, context, source, pin, source_dir, recipe, refs
            )
            anchors = {V5: data[gates.V5], V6: data[gates.FIXED]}
            expected = {V5: expected[gates.V5], V6: expected[gates.FIXED]}
            if year == "2023":
                earlier, _ = t.ctx._older(
                    refs, read(t.ctx.PRIOR / "report.json", "report_sha")
                )
                base = mix._aligned(
                    cards,
                    earlier[1][c.KEYS].assign(
                        **dict(zip(PRED, earlier[2].T, strict=True))
                    ),
                )
            else:
                base = consensus._base(year, cards, refs, detail)
        reports[year] = _replay(
            _cohort(year, cards, base, anchors, expected), finalists, store
        )
    passes = {
        year: {
            anchor: [
                r["id"]
                for r in doc["rules"]
                if all(x < 0 for x in r["delta"][anchor]["all_dirt"].values())
            ]
            for anchor in (V5, V6)
        }
        for year, doc in reports.items()
    }
    return store.write_json(
        "report.json",
        common.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fresh_future_holdout": False,
                "fits": 0,
                "development_candidates": len(grid),
                "finalists": len(finalists),
                "picks": picks,
                "evidence": reports,
                "passes": passes,
                "all_evaluation_periods": {
                    anchor: [
                        r["id"]
                        for r in finalists
                        if all(r["id"] in row[anchor] for row in passes.values())
                    ]
                    for anchor in (V5, V6)
                },
                "source_pins": refs,
                "outputs": {
                    str(p.relative_to(store.root)): common.file_sha(p)
                    for p in store.root.rglob("*")
                    if p.is_file()
                },
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
