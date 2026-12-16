"""221: H25 の道筋を、後段の補正(年ごとに作り直した v16 のグラフ)まで通して、過去の 1 月の半年で v16 と比べる。

手順は `h25_analogue_protocol.json`(点数を出す前に固定・sha をここに書く)。本番には触らない。

- tape:3 つの腕の補正後の確率を作る(点数は出さない)。
  - 芝:`stable_goal_annual_turf_v16` の内部(年ごとに作り直した v16 のグラフ)に、芝の土台を差し込む。
    H25 = 前の半年の版のまま(`turf_analogue` の I_incumbent)、V17 = 起点で学び直した版(M_matched。
    固定の候補の根とビット一致を確かめる)、V16 = 公開の根(署名済みの v16 の記録と一致を確かめる)。
  - ダート:v17 のダートの証拠のテープ。H25 = V17 = 起点で学び直した着差の混合、V16 = 在来の v16。
- score:手順どおりに比べて判定する。

    live/.venv/bin/python -m scripts.stable_rollover221.h25_analogue tape --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_rollover221.h25_analogue score --tape <tape の出力>/tape.parquet --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_flat_annual_release as v17
from scripts.jrdb_archive200 import stable_goal_annual_turf_v16 as tv16
from scripts.jrdb_morning184.common import file_sha

from . import turf_analogue as ta

c, flat = tv16.c, tv16.flat
KEYS, HEADS = tv16.KEYS, tv16.HEADS
OUTCOMES = ["win", "top2", "top3"]
ARMS = ("H25", "V16", "V17")
PROTOCOL = Path(__file__).with_name("h25_analogue_protocol.json")
PROTOCOL_SHA = "76ec6f2fc53a307f7692ff82d50041ce08a154c8865420e706491688f893168f"  # frozen 2026-12-16 before any score
TURF_TAPE = c.ROOT / "artifacts/stable-rollover221/turf-analogue-v1/analogue-predictions.parquet"
TURF_TAPE_SHA = "83f12c481142ee530dc58753eb2ed7531f4d0002e7796cb79e8435f8eba1d0a7"
DIRT_DIR = c.ROOT / v17.DIRT_REPORT.parent
DIRT_STOCK, DIRT_REFIT = "corrected_stock", "v13_margin_50"
YEARS = tv16.YEARS
JANUARY = ("2024-01-01", "2025-01-01")
JULY = ("2024-07-01", "2025-07-01")
HALVES = (*JANUARY, *JULY)
CODE = ("h25_analogue", "turf_analogue", "stable_goal_annual_turf_v16", "stable_flat_annual_release")


def _cols(prefix):
    return [f"{prefix}_{h}" for h in HEADS]


def _half(dates):
    return np.where(dates.str[5:7] < "07", dates.str[:4] + "-01-01", dates.str[:4] + "-07-01")


def _turf(pins):
    c.require(file_sha(TURF_TAPE) == TURF_TAPE_SHA, "H25_ANALOGUE_TURF_TAPE")
    roots = pd.read_parquet(TURF_TAPE)
    names = {f"{arm}__final__{h}": f"{arm}_{h}" for arm in ("I_incumbent", "M_matched") for h in HEADS}
    roots = roots[[*KEYS, *names]].rename(columns=names)
    manifest, ancestry, _, old_turf = tv16._ancestry(pins)
    targets, census, _ = tv16._frozen_inputs(pins, ancestry)
    canonical = tv16._public_roots(pins)
    sources, history, form, cards = tv16._annual_reference(manifest, ancestry, old_turf, pins)
    blocks, details = [], {}
    for year in YEARS:
        target, source = tv16._year(targets, year), sources[year]
        expected = flat._join(target[KEYS], tv16._year(ancestry["v16"], year), HEADS)
        raw = tv16._forecast(flat._join(target[KEYS], canonical[year], HEADS))
        public, receipts, _ = tv16._inject(target, source, history, form, cards, canonical[year], raw)
        gap = tv16._assert_vectors(public, tv16._forecast(expected))
        c.require(all(not r["held_by_race"] for r in receipts.values()), "H25_ANALOGUE_PUBLIC_FALLBACK")
        joined = flat._join(target[KEYS], roots, [*_cols("I_incumbent"), *_cols("M_matched")])
        held = joined[_cols("I_incumbent")].to_numpy(float)
        matched = joined[_cols("M_matched")].to_numpy(float)
        # M is recomposed by turf_analogue (0.75 graph + 0.25 embedding) and differs from the signed candidate root
        # only in the last bit (max 1.1e-16 seen); I uses the same composition, so V17 takes M, not the signed root.
        c.require(np.isfinite(held).all() and np.isfinite(matched).all(), "H25_ANALOGUE_TURF_ROOTS")
        root_gap = tv16._assert_vectors(matched, tv16._forecast(target, tv16.frozen.BOTH))
        arms, stats = {"V16": public}, {"V16": receipts}
        for arm, root in (("H25", held), ("V17", matched)):
            arms[arm], stats[arm], _ = tv16._inject(target, source, history, form, cards, canonical[year], root)
        block = target[[*KEYS, *OUTCOMES]].assign(surface="turf")
        for arm in ARMS:
            block = tv16._with_predictions(block, arms[arm], arm)
        blocks.append(block)
        details[year] = {"races": int(target.race_id.nunique()), "runners": len(target),
                         "public_vs_signed_v16_max_gap": gap, "m_root_vs_signed_candidate_max_gap": root_gap,
                         "fallbacks_and_active_fields": stats}
    return pd.concat(blocks, ignore_index=True), {"census": census, "years": details}


def _dirt(pins):
    report = c.sealed(c.read(c.ROOT / v17.DIRT_REPORT), "report_sha")
    path = DIRT_DIR / "predictions.parquet"
    c.require(
        report["report_sha"] == v17.DIRT_REPORT_SHA and file_sha(path) == report["predictions_sha"],
        "H25_ANALOGUE_DIRT_TAPE",
    )
    pins[str(path)] = report["predictions_sha"]
    tape = pd.read_parquet(path)
    tape = tape.loc[tape.race_date.str[:4].isin(YEARS)].reset_index(drop=True)
    block = tape[[*KEYS, *OUTCOMES]].assign(surface="dirt")
    for arm, source in (("H25", DIRT_REFIT), ("V16", DIRT_STOCK), ("V17", DIRT_REFIT)):
        values = tape[_cols(source)].to_numpy(float)
        c.require(np.isfinite(values).all(), "H25_ANALOGUE_DIRT_ARMS")
        block = tv16._with_predictions(block, values, arm)
    return block, {"report_sha": report["report_sha"], "predictions_sha": report["predictions_sha"],
                   "races": int(block.race_id.nunique()), "runners": len(block)}


def _code_pins():
    modules = {"h25_analogue": Path(__file__), "turf_analogue": Path(ta.__file__),
               "stable_goal_annual_turf_v16": Path(tv16.__file__), "stable_flat_annual_release": Path(v17.__file__)}
    return {name: c.file_sha(modules[name]) for name in CODE}


def _census(rows):
    """Official flat races (release form, track 1/2) vs included races, by half-year and surface, with date coverage."""
    form_path = flat.refinement.RELEASE / "form.parquet"
    form = pd.read_parquet(form_path, columns=["race_date", "race_id", "track_code"])
    form = form.loc[form.race_date.str[:4].isin(YEARS) & form.track_code.isin((1, 2))].drop_duplicates("race_id")
    form = form.assign(half=_half(form.race_date), surface=np.where(form.track_code.eq(1), "turf", "dirt"))
    out = {}
    for (half, surface), group in form.groupby(["half", "surface"]):
        included = rows.loc[rows.half.eq(half) & rows.surface.eq(surface)]
        out[f"{half} {surface}"] = {
            "official_races": int(group.race_id.nunique()),
            "included_races": int(included.race_id.nunique()),
            "included_not_official": int(len(set(included.race_id) - set(group.race_id))),
            "first": None if included.empty else included.race_date.min(),
            "last": None if included.empty else included.race_date.max(),
        }
    return {"form_sha256": file_sha(form_path), "by_half_and_surface": out}


def _validate(rows):
    values = rows[[col for arm in ARMS for col in _cols(arm)]].to_numpy(float)
    c.require(
        np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
        and set(rows.half) == set(HALVES)
        and not rows.duplicated(KEYS).any()
        and rows.groupby("race_id").surface.nunique().eq(1).all(),
        "H25_ANALOGUE_TAPE_VALUES",
    )


@threadpool_limits.wrap(limits=1)
def tape(output):
    """Build the three corrected arms. No score is computed here."""
    pins = {str(Path(m.__file__).resolve()): c.file_sha(m.__file__) for m in (tv16, ta, v17)}
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    pins[str(TURF_TAPE)] = TURF_TAPE_SHA
    turf, turf_detail = _turf(pins)
    dirt, dirt_detail = _dirt(pins)
    rows = flat._order(pd.concat([turf, dirt], ignore_index=True))
    rows = rows.assign(half=_half(rows.race_date))
    _validate(rows)
    store = ArtifactStore(Path(output).resolve())
    path = store.write_parquet("tape.parquet", rows)
    return store.write_json("tape-report.json", c.seal({
        "schema": "stable-rollover221-h25-analogue-tape-v1",
        "tape_sha256": file_sha(path),
        "turf": turf_detail,
        "dirt": dirt_detail,
        "by_half": {h: {"races": int(g.race_id.nunique()), "runners": len(g)} for h, g in rows.groupby("half")},
        "census": _census(rows),
        "code": _code_pins(),
        "source_pins": pins,
        "scores_computed": False,
    }, "tape_sha"))


def _arm(rows, arm):
    return rows[_cols(arm)].to_numpy(float)


def _compare(rows, a, b, halves):
    rows = flat._order(rows.loc[rows.half.isin(halves)].reset_index(drop=True))
    losses = ta.Losses(rows)
    halves_by_day = pd.Series(rows.half.to_numpy()[losses.starts]).groupby(losses.race_day).first()
    strata = halves_by_day.sort_index().to_numpy()
    days = np.arange(len(losses.days))
    return ta.difference(losses, _arm(rows, a), _arm(rows, b), days, strata)


def _verified_tape(tape_path, protocol):
    tape_path = Path(tape_path).resolve()
    receipt = c.sealed(c.read(tape_path.with_name("tape-report.json")), "tape_sha")
    rows = pd.read_parquet(tape_path)
    counts = {h: {"races": int(g.race_id.nunique()), "runners": len(g)} for h, g in rows.groupby("half")}
    c.require(
        receipt["schema"] == "stable-rollover221-h25-analogue-tape-v1"
        and receipt["scores_computed"] is False
        and receipt["tape_sha256"] == file_sha(tape_path)
        and receipt["code"] == _code_pins()
        and all(file_sha(c.ROOT / path) == sha for path, sha in protocol["scoring_code"].items())
        and counts == receipt["by_half"],
        "H25_ANALOGUE_TAPE_PROVENANCE",
    )
    _validate(rows)
    return rows, receipt


def score(tape_path, output):
    protocol_sha = file_sha(PROTOCOL)
    c.require(PROTOCOL_SHA is not None and protocol_sha == PROTOCOL_SHA, "H25_ANALOGUE_PROTOCOL_NOT_FROZEN")
    rows, receipt = _verified_tape(tape_path, c.read(PROTOCOL))
    turf, dirt = rows.loc[rows.surface.eq("turf")], rows.loc[rows.surface.eq("dirt")]
    primary = _compare(rows, "V16", "H25", JANUARY)
    result = {
        "primary": {"scope": list(JANUARY), "difference": "H25 - V16", "metrics": primary,
                    "verdict": ta.verdict(primary)},
        "supporting": {
            **{f"H25_minus_V16_{half}": _compare(rows, "V16", "H25", (half,)) for half in JANUARY},
            "H25_minus_V16_turf_january": _compare(turf, "V16", "H25", JANUARY),
            "H25_minus_V16_dirt_january": _compare(dirt, "V16", "H25", JANUARY),
            **{f"H25_minus_V16_{surface}_{half}": _compare(part, "V16", "H25", (half,))
               for surface, part in (("turf", turf), ("dirt", dirt)) for half in JANUARY},
            "H25_minus_V17_turf_january": _compare(turf, "V17", "H25", JANUARY),
            "V17_minus_V16_january": _compare(rows, "V16", "V17", JANUARY),
            "H25_minus_V16_july_available_coverage": _compare(rows, "V16", "H25", JULY),
        },
    }
    store = ArtifactStore(Path(output).resolve())
    return store.write_json("report.json", c.seal({
        "schema": "stable-rollover221-h25-analogue-v1",
        "protocol_sha": protocol_sha,
        "tape": str(Path(tape_path).resolve()),
        "tape_sha256": file_sha(Path(tape_path)),
        "tape_receipt_sha": receipt["tape_sha"],
        "census": receipt["census"],
        "result": result,
        "serving_changed": False,
    }, "report_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("tape")
    t.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--tape", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(tape(args.output) if args.action == "tape" else score(args.tape, args.output))


if __name__ == "__main__":
    main()
