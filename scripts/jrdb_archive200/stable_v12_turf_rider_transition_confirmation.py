"""Check frozen turf rider candidates on earlier vintages and saved odds-free vectors."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_turf_rider_transitions as study
from . import stable_v7_dirt_transfer_replay as old22
from . import stable_v7_probability_candidates_older as old


def _score(panel, values, gate):
    panel.check(values)
    full = study.p.accuracy._events(panel.rows, values, panel.labels)
    truth = panel.rows.win.to_numpy(float)
    win_brier = np.square(values[:, 0] - truth) - np.square(panel.p[:, 0] - truth)
    metrics = {
        name: float((n[gate] - panel.base[name][0][gate]).sum() / den[gate].sum())
        for name, (n, den) in full.items()
    }
    return {**metrics, "winner_brier": float(win_brier[gate[panel.races]].mean())}


@threadpool_limits.wrap(limits=1)
def run(output):
    c, p, live = study.c, study.p, study.live
    keys, heads = study.KEYS, study.HEADS
    pins = {
        str(Path(s)): c.file_sha(Path(s))
        for s in (__file__, study.__file__, old.__file__, old22.__file__)
    }
    store = ArtifactStore(output.resolve())
    report = study.reference._seal(store.path("report.json"), "report_sha", pins)
    active, release, signed, cards, saved_cards, _, _, clocks, coeff, receipts = (
        study.reference._inputs(pins)
    )
    archive, _ = study._raw_input(pins, cards, saved_cards, signed, receipts)
    c.require(
        report["active_v12_release_sha"] == active["release_sha"],
        "TURF_RIDER_CONFIRMATION_RELEASE",
    )
    choices = {k: report["rules"][k] for k in report["passes_every_period"]}
    frozen = {
        (family, float(penalty)): np.asarray(values)
        for key, values in c.read(
            study.reference._checked(
                store.path("coefficients.json"),
                study.reference._seal(
                    store.path("selection.json"), "selection_sha", pins
                )["coefficients_sha"],
                pins,
            )
        ).items()
        for family, penalty in [key.split("/")]
    }
    old_panels, holdout_reports, archive_sha = old._older_panels()
    branch = study.reference._seal(old22.VINTAGE / "report.json", "report_sha", pins)
    latest = p.roi._pinned(old22.VINTAGE, branch, "turf/forecasts.parquet")
    pins[str(latest)] = c.file_sha(latest)
    historical = {
        "2020": old_panels["turf", "2020"],
        "2021": old_panels["turf", "2021"],
        "2022": p.Panel(pd.read_parquet(latest)),
    }
    old_cards, old_designs, old_features = {}, {}, {}
    for year, panel in historical.items():
        card = panel.rows[keys].merge(cards, on=keys, validate="one_to_one")
        pd.testing.assert_frame_equal(
            card[keys], panel.rows[keys], check_dtype=False, check_exact=True
        )
        old_cards[year] = card
        old_designs[year] = study.H._design(panel, card, clocks)[0][
            live.RECIPE["family"]
        ]
        old_features[year] = archive.project(card)
    vintage = {}
    for train, test in (("2020", "2021"), ("2021", "2022")):
        learn, confirm = historical[train], historical[test]
        assert (
            date.fromisoformat(confirm.days.min())
            - date.fromisoformat(learn.days.max())
        ).days > study.LAG
        parent_fit = study.prior.residual._fit(
            learn, old_designs[train], live.RECIPE["penalty"]
        )
        before = study.replay._incumbent(learn, old_designs[train], parent_fit)
        after = study.replay._incumbent(confirm, old_designs[test], parent_fit)
        x, unused = study._design(before, old_cards[train], old_features[train])
        z, gates = study._design(after, old_cards[test], old_features[test])
        fitted = {
            (r["family"], r["penalty"]): study.prior.residual._fit(
                before, x[r["family"]], r["penalty"]
            )
            for r in choices.values()
        }
        values = {}
        for key, probability in study.prior._forecast(after, z, gates, fitted, choices):
            r = choices[key]
            outcome, _ = study.replay._outcomes(after, probability, gates, r, test)
            values[key] = {
                "scoped": outcome,
                "whole_surface": _score(after, probability, gates["all"]),
                "winner_brier_scoped": _score(after, probability, gates[r["scope"]])[
                    "winner_brier"
                ],
            }
        vintage[test] = {
            "coefficients_fit_year": train,
            "races": len(after.sizes),
            "results": values,
        }
        print(
            "Vintage",
            test,
            {k[:8]: v["scoped"]["delta"] for k, v in values.items()},
            flush=True,
        )

    reports = {}
    saved = pd.read_parquet(
        study.reference._checked(
            store.path("morning-vectors.parquet"), report["morning_vectors_sha"], pins
        )
    )
    for (surface, name), baseline in p._prepared():
        if surface != "turf" or name not in study.HOLDOUTS:
            continue
        result = {}
        if name == "morning":
            pd.testing.assert_frame_equal(
                signed[keys], baseline.rows[keys], check_dtype=False
            )
            pp = signed[[f"candidate_{h}" for h in heads]].to_numpy(float)
            panel = p.Panel(baseline.rows.assign(**dict(zip(heads, pp.T, strict=True))))
            predictions = {}
            for key, block in saved.groupby("candidate", sort=False):
                pd.testing.assert_frame_equal(
                    block[keys].reset_index(drop=True),
                    panel.rows[keys],
                    check_dtype=False,
                )
                candidate = block[[f"candidate_{h}" for h in heads]].to_numpy(float)
                baseline_v12 = block[[f"v12_{h}" for h in heads]].to_numpy(float)
                np.testing.assert_array_equal(baseline_v12, panel.p)
                runner_mask = block.applied.to_numpy(bool)
                gate = runner_mask[panel.starts]
                np.testing.assert_array_equal(gate[panel.races], runner_mask)
                np.testing.assert_array_equal(
                    candidate[~runner_mask], baseline_v12[~runner_mask]
                )
                predictions[key] = candidate, gate
        else:
            card = baseline.rows[keys].merge(cards, on=keys, validate="one_to_one")
            panel = study.replay._incumbent(
                baseline,
                study.H._design(baseline, card, clocks)[0][live.RECIPE["family"]],
                coeff,
            )
            x, gates = study._design(panel, card, archive.project(card))
            predictions = {
                k: (prob, gates[choices[k]["scope"]])
                for k, prob in study.prior._forecast(panel, x, gates, frozen, choices)
            }
        for key, (probability, gate) in predictions.items():
            original = report["results"][key][name]
            scoped = _score(panel, probability, gate)
            assert int(gate.sum()) == original["races"]
            for m in study.METRICS:
                assert abs(scoped[m] - original["delta"][m]) <= 1e-12
            result[key] = {
                "scoped_delta": scoped,
                "whole_surface_delta": _score(
                    panel, probability, np.ones(len(panel.sizes), bool)
                ),
            }
        reports[name] = {"races": len(panel.sizes), "results": result}
        print(
            name,
            {k[:8]: reports[name]["results"][k]["scoped_delta"] for k in choices},
            flush=True,
        )

    print(
        store.write_json(
            "confirmation.json",
            c.seal(
                {
                    "primary_report_sha": report["report_sha"],
                    "source_sha": pins,
                    "baseline_release_sha": active["release_sha"],
                    "chronological_older_vintages": vintage,
                    "older_baseline_reports": holdout_reports,
                    "historical_archive_sha": archive_sha,
                    "holdout_rescore": reports,
                    "saved_original_v12_bit_exact": True,
                    "same_day_odds_used": False,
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
