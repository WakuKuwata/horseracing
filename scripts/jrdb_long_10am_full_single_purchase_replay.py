"""Companion replays for literal within-band rank changes and the live purchase rule."""

import numpy as np
import pandas as pd

from scripts import jrdb_10am_purchase_live as live
from scripts import jrdb_long_10am_full_single_winner as study
from scripts import jrdb_long_10am_purchase_policies as payout


RANK_METHODS = ("full_rank_only", "small_rank_only")
OUTPUT = study.OUT / "rank-and-purchase-rule.json"


def reorder_only(rows, method):
    keys = ["race_id", "band"]
    prices = rows.sort_values([*keys, study.ANCHOR, "horse_number"], ascending=[True, True, False, True])
    order = rows.sort_values([*keys, method, "horse_number"], ascending=[True, True, False, True])
    assert prices[keys].reset_index(drop=True).equals(order[keys].reset_index(drop=True))
    return pd.Series(prices[study.ANCHOR].to_numpy(), index=order.index).reindex(rows.index)


def reproduce_stats(rows, name, tickets):
    p = study.M.validate_probs(rows[name], where=name)
    win = rows.won.to_numpy(bool)
    mass = rows[name].groupby(rows.race_id).transform("sum")
    nll, excluded = study.M.winner_nll((p / mass.to_numpy())[win])
    assert not excluded
    count = int(tickets.sum())
    stake = count * payout.STAKE
    gross = int(rows.loc[tickets, "actual_return_yen"].sum())
    return {"nll": nll, "logloss": study.M.log_loss_label(p, win), "brier": study.M.brier_label(p, win),
            "ece": study.M.ece_equal_mass(p, win)["ece"], "points": count, "return_yen": gross,
            "profit_yen": gross - stake, "roi": gross / stake if stake else None}


def errors_by_winner_band(rows, prefix):
    race = rows.race_id
    anchor_total = rows[study.ANCHOR].groupby(race).transform("sum")
    p = rows[study.ANCHOR] / anchor_total
    winners = rows.loc[rows.won, ["band"]].copy()
    for kind in ("band_mass", "within_band"):
        candidate = rows[f"{prefix}_{kind}"] / anchor_total
        winners[kind] = np.log(p[winners.index] / candidate[winners.index])
    grouped = winners.groupby("band", observed=True).agg(
        races=("band_mass", "size"), band_mass_loss=("band_mass", "sum"), within_band_loss=("within_band", "sum"),
    )
    return grouped.to_dict("index")


def main():
    C, E = study.C, study.E
    main_report = C.sealed(C.read(study.REPORT), "report_sha")
    payout_report = C.sealed(C.read(payout.REPORT), "report_sha")
    release = live.load_release()
    rows = pd.read_parquet(E.verified(main_report["forecasts"]))
    cols = [*study.META, "won", "actual_return_yen"]
    payouts = pd.read_parquet(E.verified(payout_report["predictions"]), columns=[*cols, "p_win_10am", "winner_payout_multiplier"])
    pd.testing.assert_frame_equal(rows[cols], payouts[cols], check_exact=True)
    np.testing.assert_array_equal(rows[study.ANCHOR], payouts.p_win_10am)
    _, limits, _ = live.purchase_decisions(rows, rows[study.ANCHOR], release["purchase_rule"])
    rows["live_threshold"] = limits
    rows["payout_forecast"] = payouts.winner_payout_multiplier
    assert np.isfinite(rows.payout_forecast).all() and rows.payout_forecast.ge(1).all()
    for name, probability in zip(RANK_METHODS, (study.FULL, study.SMALL), strict=True):
        rows[name] = reorder_only(rows, probability)
        np.testing.assert_allclose(rows.groupby(["race_id", "band"], observed=True)[name].sum(),
                                   rows.groupby(["race_id", "band"], observed=True)[study.ANCHOR].sum(), rtol=0, atol=1e-12)
    samples = dict(pool=rows, recent=rows.loc[rows.year.ge(2024)], **{str(y): r for y, r in rows.groupby("year")})
    chosen = [*study.METHODS, *RANK_METHODS]
    live_rule, strict_rank_replay = {}, {}
    for sample, frame in samples.items():
        live_rule[sample] = {name: reproduce_stats(frame, name, frame[name].mul(frame.payout_forecast).gt(frame.live_threshold))
                             for name in chosen}
        strict_rank_replay[sample] = {name: reproduce_stats(frame, name, frame[name].mul(frame.odds).gt(payout.source.THRESHOLD))
                                       for name in RANK_METHODS}
    old_control = C.sealed(C.read(E.verified(release["purchase_rule_evidence"])), "report_sha")
    for new, previous in (("pool", "pooled"), ("recent", "recent")):
        original = old_control[previous]["methods"]["longshot_threshold_140"]["totals"]
        reported = live_rule[new][study.ANCHOR]
        for field in ("roi", "profit_yen"):
            assert reported[field] == original[field]
        assert reported["points"] == original["bets"]
    record = {"code": E.as_ref(__file__), "study": E.as_ref(study.REPORT), "payout_fit_report": E.as_ref(payout.REPORT),
              "live_release": E.as_ref(live.RELEASE), "purchase_rule": release["purchase_rule"],
              "literal_rank_only": strict_rank_replay, "same_live_purchase_rule": live_rule,
              "winner_band_nll_contributions": {sample: {prefix: errors_by_winner_band(samples[sample], prefix)
                                                        for prefix in ("small", "full")} for sample in ("pool", "recent")}}
    print(C.write(OUTPUT, C.seal(record, "report_sha"), immutable=True), flush=True)


if __name__ == "__main__":
    main()
