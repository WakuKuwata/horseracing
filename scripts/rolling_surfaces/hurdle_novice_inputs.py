"""As-of JRDB projections for lower-IDM runners with one or two starts over jumps."""

from unittest.mock import patch
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from . import hurdle_protect as protect

w = protect.w
h, c = w.h, w.c
OUT = protect.OUT.with_name("rolling-hurdle-novice-v1")
K = h.KEYS
H = ["p1", "p2", "p3"]
BLOCKS = {
    "growth": [
        "second_start",
        "last_stopped",
        "rank_change",
        "gap_change",
        "closing_change",
        "distance_change",
    ],
    "clock": ["last_gap", "best_gap", "third_gap", "time_versus_field", "missing_time"],
    "passing": ["early", "late", "passing_gain", "finish_gain", "close_from_back"],
    "flat": [
        "flat_rank",
        "flat_best",
        "flat_finish_speed",
        "flat_gap",
        "jump_over_flat",
        "flat_speed_x_jump",
    ],
    "opponents": [
        "prior_rival",
        "defeated_rival",
        "next_rival",
        "next_support",
        "rank_x_rival",
    ],
}
FEATURES = sum(BLOCKS.values(), [])
PLAN = dict(
    blocks=BLOCKS,
    dates="2024-01 through 2026-11-01, earlier 3 years to D-8 per January/July, features <= race day -7.",
    target="1-2 prior jump starts including nonfinishers; IDM field rank by minimum ties >3. Score all production fields. Active scores only, field redistribution allowed across all runners.",
    models="Prior production probabilities as offset. Fit four-outcome residuals on specialists only. Baseline intercept; five separate blocks; full and rank-specific fits. Joint shared scores (1,.8,.65,0) ridge .12, rank-specific ridge .12. Also average five shared logits. No market input or tuning.",
    decision="Require pooled and yearly decreases in winner NLL, top2/paid-place Brier and macro disagreement calibration vs production, plus smaller absolute target win bias. Inspect trailing year, day uncertainty and target subgroup. Previously used dates. No deployment.",
)


def memory(q, history, n):
    data = history.sort_values(["horse_id", "race_date"]).reset_index(drop=True)
    ids = pd.Index(data.horse_id.unique())

    def key(f):
        return ids.get_indexer(f.horse_id) * 100000 + f.race_date.to_numpy(
            "datetime64[D]"
        ).astype(np.int64)

    k = key(data)
    assert (np.diff(k) > 0).all()
    pos = np.searchsorted(k, key(q) - 7, side="right")[:, None] - np.arange(1, n + 1)
    idx = pos.clip(min=0)
    valid = (pos >= 0) & (
        ids.get_indexer(data.horse_id)[idx] == ids.get_indexer(q.horse_id)[:, None]
    )
    days = data.race_date.to_numpy("datetime64[D]").astype(int)
    assert (
        (q.race_date.to_numpy("datetime64[D]").astype(int)[:, None] - days[idx])[valid]
        >= 7
    ).all()

    def take(col):
        return np.where(valid, data[col].to_numpy(float, na_value=np.nan)[idx], np.nan)

    return take, valid, data.race_id.to_numpy()[idx]


def mean(arr):
    count = np.isfinite(arr).sum(axis=1)
    return np.divide(
        np.nansum(arr, axis=1), count, out=np.full(len(arr), np.nan), where=count > 0
    )


def project(q, jumps, flat):
    jumps = jumps.sort_values(["horse_id", "race_date"]).copy()
    jumps["merit"] = (
        (1 - (jumps.finish_order - 1) / (jumps.field_size - 1)).fillna(0).astype(float)
    )
    jumps["stopped"] = jumps.finish_order.isna().astype(float)
    sec = jumps.seconds.where(jumps.seconds.between(140, 430))
    won = sec.where(jumps.finish_order.eq(1)).groupby(jumps.race_id)
    winner = won.transform("min").where(won.transform("count").eq(1))
    third = sec.where(jumps.finish_order.eq(3)).groupby(jumps.race_id).transform("min")
    jumps["gap"] = ((sec - winner) * 1000 / jumps.distance).clip(0, 15)
    jumps["third"] = ((sec - third) * 1000 / jumps.distance).clip(-10, 10)
    jumps["median"] = (
        (sec - sec.groupby(jumps.race_id).transform("median")) * 1000 / jumps.distance
    ).clip(-10, 10)
    # Prior strength is calculated before the old race. The next start is
    # used only after it becomes observable at the current forecast date.
    prev, _, _ = memory(jumps, jumps, 3)
    jumps["strength"] = (np.nansum(prev("merit"), axis=1) + 1) / (
        np.isfinite(prev("merit")).sum(1) + 2
    )
    group = jumps.groupby("horse_id")
    jumps["next"] = group.merit.shift(-1)
    jumps["next_date"] = group.race_date.shift(-1)
    last, valid, races = memory(q, jumps, 3)
    np.testing.assert_array_equal(valid.sum(1), q.jump_starts)
    f = pd.DataFrame(index=q.index)
    f["second_start"] = valid[:, 1].astype(float)
    f["last_stopped"] = last("stopped")[:, 0]
    for feat, source in [
        ("rank_change", "merit"),
        ("gap_change", "gap"),
        ("closing_change", "passing_gain"),
    ]:
        a = last(source)
        f[feat] = a[:, 0] - a[:, 1]
    f["distance_change"] = q.distance.to_numpy(float) - last("distance")[:, 0]
    gap = last("gap")
    f["last_gap"] = gap[:, 0]
    f["best_gap"] = np.fmin(gap[:, 0], gap[:, 1])
    f["third_gap"] = last("third")[:, 0]
    f["time_versus_field"] = last("median")[:, 0]
    f["missing_time"] = ~np.isfinite(gap[:, 0])
    for key in ("early", "late", "passing_gain"):
        f[key] = last(key)[:, 0]
    f["finish_gain"] = last("merit")[:, 0] - f.late
    f["close_from_back"] = (1 - f.early) * (last("merit")[:, 0] - f.early)
    t, seen, _ = memory(q, flat, 3)
    np.testing.assert_array_equal(seen.sum(1), np.minimum(q.flat_starts, 3))
    f["flat_rank"] = mean(t("merit"))
    f["flat_best"] = np.fmax.reduce(t("merit"), axis=1)
    f["flat_finish_speed"] = mean(t("speed"))
    f["flat_gap"] = mean(t("gap"))
    f["jump_over_flat"] = last("merit")[:, 0] - f.flat_rank
    f["flat_speed_x_jump"] = f.flat_finish_speed * last("merit")[:, 0]
    a = pd.DataFrame(
        dict(
            i=np.arange(len(q)),
            race_id=races[:, 0],
            self_id=q.horse_id.to_numpy(),
            score=last("merit")[:, 0],
            cutoff=q.race_date.to_numpy("datetime64[D]") - np.timedelta64(7, "D"),
        )
    )
    rivals = a.merge(
        jumps[["race_id", "horse_id", "merit", "strength", "next", "next_date"]],
        on="race_id",
    )
    rivals = rivals.loc[rivals.self_id.ne(rivals.horse_id)].copy()
    rivals["beaten"] = rivals.strength.where(rivals.merit < rivals.score)
    rivals["later"] = rivals.next.where(
        pd.to_datetime(rivals.next_date).le(rivals.cutoff)
    )
    g = rivals.groupby("i")
    stats = g[["strength", "beaten", "later"]].mean().reindex(range(len(q)))
    f["prior_rival"] = stats.strength.to_numpy()
    f["defeated_rival"] = stats.beaten.to_numpy()
    f["next_rival"] = stats.later.to_numpy()
    f["next_support"] = (g.later.count() / g.size()).reindex(range(len(q))).to_numpy()
    f["rank_x_rival"] = last("merit")[:, 0] * f.prior_rival
    assert list(f) == FEATURES and not np.isinf(f.to_numpy(float)).any()
    return f.astype(float)


def sources(receipt, pins):
    def source(name, columns):
        (path,) = [f for f in receipt["pins"] if f.endswith("/" + name)]
        assert c.file_sha(path) == receipt["pins"][path]
        pins[path] = receipt["pins"][path]
        return pd.read_parquet(path, columns=columns)

    j = source(
        "history.parquet",
        K + ["track_code", "field_size", "distance", "finish_order", "result_status"],
    )
    j = j.loc[j.track_code.eq(3)]
    clock = source(
        "clock-history.parquet",
        K[:3] + ["seconds", "early", "late", "passing_gain", "rank"],
    )
    jumps = j.merge(clock, on=K[:3], how="left", validate="one_to_one")
    assert (
        len(clock) == jumps.finish_order.notna().sum()
        and jumps["rank"].fillna(-1).eq(jumps.finish_order.fillna(-1)).all()
    )
    path = h.v8.serving.artifact_root(c.ROOT) / "release/form.parquet"
    manifest = h.prior._read(path.with_name("manifest.json"), "release_sha", pins)
    pins[str(path)] = manifest["files"][path.name]
    assert c.file_sha(path) == pins[str(path)]
    flat = pd.read_parquet(
        path,
        columns=K
        + ["track_code", "distance", "finish_order", "finish_time", "last_3f"],
    )
    assert flat.track_code.isin([1, 2]).all()
    field = flat.groupby("race_id")
    flat["merit"] = (
        1
        - (flat.finish_order - 1) / (field.horse_id.transform("size") - 1).clip(lower=1)
    ).fillna(0)
    sec = flat.finish_time.where(flat.finish_time.gt(0))
    fastest = sec.where(flat.finish_order.eq(1)).groupby(flat.race_id).transform("min")
    flat["gap"] = ((sec - fastest) * 1000 / flat.distance).clip(0, 8)
    final = flat.last_3f.where(flat.last_3f.between(25, 65))
    flat["speed"] = (final.groupby(flat.race_id).transform("median") - final).clip(
        -5, 5
    )
    return jumps, flat


@threadpool_limits.wrap(limits=1)
def build():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    rows, data, receipt = w.hv.load(h.OUT)
    pins = {}
    jumps, flat = sources(receipt, pins)
    assert not set(h.PROBE) & set(rows)
    _, _, frozen, _ = h.s.graph._frozen(pins)
    projection = h.Projection(rows, data, receipt["bridge"])
    stamps = rows.race_date.map(h.study.prior._anchor)
    chunks = []
    with patch.object(h.early.research, "_form", projection.form):
        for day in h.ANCHORS:
            if day.year < 2021:
                continue
            mask = stamps.eq(day)
            card = rows.loc[mask].reset_index(drop=True)
            vintage = h.vintage(day.year, pins) if day.year < 2024 else frozen
            scores, held = h.checked(card, data["raw"][mask], vintage, projection)
            if day.year >= 2024:
                assert not any(held.values())
            block = card[
                K
                + [
                    "jump_starts",
                    "idm",
                    "field_size",
                    "distance",
                    "flat_starts",
                    "win",
                    "top2",
                    "top3",
                    "place",
                    "place_training_eligible",
                ]
            ].copy()
            block[H] = scores["v7"]
            block["target"] = protect.eligible(card)
            chunks.append(block)
    panel = pd.concat(chunks, ignore_index=True)
    target = panel.loc[panel.target, K + ["jump_starts", "distance", "flat_starts"]]
    flat = flat.loc[flat.horse_id.isin(target.horse_id)]
    x = project(target, jumps, flat)
    for day in w.hv.TEST:
        sample = target.loc[target.race_date.ge(str(day))].head(15)
        cutoff = (
            (pd.to_datetime(sample.race_date.max()) - pd.Timedelta(days=7))
            .date()
            .isoformat()
        )
        probe = project(
            sample.assign(**h.PROBE),
            jumps.loc[jumps.race_date.le(cutoff)],
            flat.loc[flat.race_date.le(cutoff)],
        )
        pd.testing.assert_frame_equal(probe, x.loc[sample.index], check_exact=True)
    panel = panel.join(x)
    path = OUT / "panel.parquet"
    panel.to_parquet(path, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                code=c.file_sha(__file__),
                inputs=receipt["input_sha"],
                sources=pins,
                sha=c.file_sha(path),
                odds_invariant=True,
                cutoff_checks=6,
            ),
            "input_sha",
        ),
    )
    print("target", len(x), flush=True)


if __name__ == "__main__":
    build()
