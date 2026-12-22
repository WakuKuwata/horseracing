"""As-of one-win histories, including the next observed starts of former rivals."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import BASE, KEY, RIDER, check, f, s
from adapt_history import OUT as OLD
from learn import field
from margins import OUT as MAID

OUT = OLD.with_name("odds-onewin-20261211-v2")


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def prepare():
    for path in [OLD / "history.json", RIDER / "inputs.json", MAID / "inputs.json"]:
        check(path)
    pan = pd.read_parquet(OLD / "panel.parquet")
    src = pd.concat(
        [pd.read_parquet(k, columns=KEY + ["idm", "joken_code"]) for k in f.s.p.FILES],
        ignore_index=True,
    )
    src["idm"] = src.idm.astype(float)
    src["joken_code"] = src.joken_code.astype(str)
    src = src.join(field(src).add_prefix("opp_"))
    h = (
        pd.read_parquet(RIDER / "history.parquet")
        .merge(src, on=KEY, how="left", validate="1:1")
        .merge(
            pd.read_parquet(MAID / "margins.parquet"),
            on=["horse_id", "race_date"],
            how="left",
            validate="1:1",
        )
    )
    h = (
        h.merge(
            pan[KEY + ["tempo", "duelled", "late_start"]],
            on=KEY,
            how="left",
            validate="1:1",
        )
        .sort_values(["horse_id", "date"])
        .reset_index(drop=True)
    )
    # Recover the class of previous races missing from the frozen forecast inputs.
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    codes = {}
    for day, raw, _ in s.eh.members():
        if day < "2016":
            continue
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        for b in raw.splitlines():
            if len(b) < 316 or b[66:67] not in (b"1", b"2"):
                continue
            r = s.eh.race_id_from_key(b[:8].decode("ascii"), file_year=int(day[:4]))
            code = b[73:75].decode("ascii").strip()
            if r and code:
                assert codes.setdefault(r, code) == code
    old_missing = h.joken_code.isna()
    h["joken_code"] = h.joken_code.fillna(h.race_id.map(codes))
    print(
        "class recovered",
        int(old_missing.sum()),
        int(h.joken_code.isna().sum()),
        flush=True,
    )
    assert (h.known >= h.date + pd.Timedelta(days=7)).all()
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    q = pan[pan.cls.eq(2)].merge(src, on=KEY, validate="1:1").reset_index(drop=True)
    assert q.joken_code.eq("05").all() and len(q) == pan.cls.eq(2).sum()
    g = h.race_id
    h["margin"] = h.seconds_back.where(h.finish.eq(2)).groupby(g).transform("min")
    h["kick"] = h["last"].where(h["last"].between(250, 600)).groupby(g).rank(pct=True)
    h["front"] = h.early.le(3).astype(float).where(h.early.notna())
    h["ahead"] = h.finish.where(h.finish.gt(0))
    h["beats"] = (h.idm.groupby(g).rank(ascending=False) - h.ahead) / (h.old_n - 1)
    h["loss"] = h.seconds_back.clip(0, 8)
    h["adjloss"] = h.loss * 1000 / h.meters
    h["hard"] = (
        (
            (h.front.eq(1) & h.tempo.eq(0))
            | (h.pct.ge(0.6) & h.tempo.eq(2))
            | h.duelled.eq(1)
            | h.late_start.eq(1)
        )
        .astype(float)
        .where(h.tempo.notna() & h.pct.notna())
    )
    h["credit"] = (
        ((h.loss.le(0.5) | h.kick.le(0.25)) & h.finish.ge(4))
        .astype(float)
        .where(h.loss.notna())
    )
    h["resist"] = (
        (h.hard.eq(1) & h.loss.le(0.6))
        .astype(float)
        .where(h.hard.notna() & h.loss.notna())
    )
    h["winner"] = h.idm.where(h.finish.eq(1)).groupby(g).transform("max")
    h["has_win"] = h.finish.eq(1)
    h["one"] = h.joken_code.eq("05")
    h["ix"] = h.index
    h["same_n"] = h.one.groupby(h.horse_id).cumsum()
    h["starts"] = h.groupby("horse_id").cumcount() + 1
    h["nextdate"] = h.groupby("horse_id").known.shift(-1)
    h["nextresult"] = h.groupby("horse_id").finish.shift(-1)

    h["known"] = h.known.astype("datetime64[ns]")
    q["day"] = q.day.astype("datetime64[ns]")
    index = pd.factorize(h.race_id)[0]
    by_race = np.full((index.max() + 1, 18), -1, dtype=int)
    by_race[index, h.groupby(g).cumcount()] = h.ix

    def lookup(mask, lag=0):
        a = h[mask].copy()
        if lag:
            a["ix"] = a.groupby("horse_id").ix.shift(lag)
        temp = pd.merge_asof(
            q[["horse_id", "day"]].assign(seq=q.index).sort_values("day"),
            a[["horse_id", "known", "ix"]].sort_values(["known", "ix"]),
            by="horse_id",
            left_on="day",
            right_on="known",
        ).sort_values("seq")
        idx = temp.ix.fillna(-1).to_numpy(int)
        v = h.reindex(idx).reset_index(drop=True)
        assert (
            v.ix.isna()
            | ((v.known <= q.day) & v.horse_id.eq(q.horse_id) & v.date.lt(q.day))
        ).all()
        return v

    def rivals(z):
        idx = z.ix.fillna(-1).to_numpy(int)
        ix = by_race[index[idx]]
        d = h.nextdate.to_numpy(dtype="datetime64[ns]")[ix]
        hit = (
            (idx[:, None] >= 0)
            & (ix >= 0)
            & (ix != idx[:, None])
            & (d <= q.day.to_numpy()[:, None])
        )
        assert (
            h.horse_id.to_numpy()[ix][hit]
            != np.broadcast_to(q.horse_id.to_numpy()[:, None], ix.shape)[hit]
        ).all()
        fin = h.nextresult.to_numpy(float)[ix]
        hit &= fin > 0
        n = hit.sum(axis=1)
        won = (hit & (fin == 1)).sum(axis=1)
        placed = (hit & (fin <= 3)).sum(axis=1)
        return pd.DataFrame(
            dict(
                observed=n,
                winners=won,
                next_rate=(won + 0.4) / (n + 5),
                next_top=(placed + 1) / (n + 5),
            )
        ).where(z.ix.notna(), axis=0)

    win = lookup(h.has_win & h.joken_code.isin(["A1", "A3"]))
    l = lookup(h.one)
    before = lookup(h.one, 1)
    last = lookup(h.ix.ge(0))
    out = {}

    def add(group, cols):
        out[group] = pd.DataFrame(cols)

    add(
        "break",
        dict(
            maiden=win.joken_code.eq("A3").astype(float),
            debut_win=win.joken_code.eq("A1").astype(float),
            attempt=win.starts,
            win_margin=win.margin,
            win_kick=win.kick,
            win_front=win.front,
            win_hard=win.hard,
            win_gain=win.gain,
            win_idm=win.idm,
            win_trip=q.distance - win.meters,
            win_surface=q.track_code.eq(win.track)
            .astype(float)
            .where(win.track.notna()),
            days_win=(q.day - win.date).dt.days,
        ),
    )
    out["rivals"] = pd.concat(
        [
            rivals(win).add_prefix("win_"),
            rivals(l).add_prefix("l_"),
            pd.DataFrame(
                dict(
                    win_top=win.opp_top,
                    l_top=l.opp_top,
                    l_mean=l.opp_mean,
                    l_best=l.opp_best,
                    l_winner=l.winner,
                    older_top=before.opp_top,
                )
            ),
        ],
        axis=1,
    )
    add(
        "relief",
        dict(
            opp_top=q.opp_top,
            opp_mean=q.opp_mean,
            opp_best=q.opp_best,
            ease=l.opp_top - q.opp_top,
            ease_mean=l.opp_mean - q.opp_mean,
            ease_best=l.opp_best - q.opp_best,
            relative_ease=(l.opp_top - l.idm) - (q.opp_top - q.idm),
            rise=q.idm - l.idm,
            win_rise=q.idm - win.idm,
            older_ease=before.opp_top - q.opp_top,
        ),
    )
    add(
        "trouble",
        dict(
            l_hard=l.hard,
            l_resist=l.resist,
            l_behind=l.late_start,
            l_duel=l.duelled,
            l_tempo=l.tempo,
            l_front=l.front,
            l_pos=l.pct,
            l_gain=l.gain,
            l_fade=l.fade,
            older_hard=before.hard,
            return_pos=l.pct - q.expected_pos,
            shorten=l.meters - q.distance,
            switch=(q.track_code != l.track).astype(float).where(l.track.notna()),
        ),
    )
    add(
        "hidden",
        dict(
            n_one=l.same_n.fillna(0),
            l_finish=l.ahead,
            l_gap=l.loss,
            l_adj=l.adjloss,
            l_kick=l.kick,
            l_credit=l.credit,
            l_beats=l.beats,
            l_idm=l.idm,
            older_gap=before.loss,
            older_credit=before.credit,
            older_beats=before.beats,
            better=before.loss - l.loss,
            days_one=(q.day - l.date).dt.days,
            last_one=last.one.eq(True).astype(float),
            direct_up=last.ix.eq(win.ix).astype(float),
            same_surface=q.track_code.eq(l.track).astype(float).where(l.track.notna()),
        ),
    )
    features = pd.concat(out.values(), axis=1)
    groups = {k: list(t.columns) for k, t in out.items()}
    basic = BASE + ["idm", "expected_pos", "fast_count"]
    data = q[KEY + basic + ["year", "evaluate", "available", "won", "placed"]].join(
        features.drop(columns=["opp_top", "opp_mean", "opp_best"], errors="ignore")
    )
    data = data.join(q[["opp_top", "opp_mean", "opp_best"]])
    data["win_day"] = win.date
    data["l_day"] = l.date
    data["l_known"] = l.known
    data["last_day"] = last.date
    assert data.columns.is_unique
    print(data.groupby("year")[["won", "l_day", "win_day"]].count(), flush=True)
    return data, basic, groups


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data, basic, groups = prepare()
    data.to_parquet(OUT / "panel.parquet", index=False)
    save(
        "features",
        [
            Path(__file__),
            OLD / "history.json",
            RIDER / "inputs.json",
            MAID / "inputs.json",
            s.OUT / "receipts.json",
            *f.s.p.FILES,
            OUT / "panel.parquet",
        ],
        basic=basic,
        groups=groups,
    )
