"""旧 6 モデル平均(mix-129-nj6)の 1 着の確率を 1 開催日分だけ計算する。モデルのファイルは登録済みのものをそのまま使う(学び直さない)。

2026-08-23 までで学んだモデル。残差の係数は 2026 年版で、翌年 1 年は同じ係数を使ってよい約束(131)。2027 年も同じものを使う。
"""

from __future__ import annotations

import pandas as pd
from horseracing_features.builder import assemble_feature_matrix
from horseracing_serving.mixture_model import feature_profile, load_mixture_bundle, predict_mixture
from horseracing_serving.mixture_serving import assert_history_matches_features, history_for

from scripts.jrdb_morning184.common import ROOT, require

HOME = ROOT / "artifacts/model_versions/mix-129-nj6"
BUNDLE_SHA = "28f39715a9c1dba13755ee44f3a439099d5aaffd94685ac11e4d23166b388471"
GRACE = 1


def loaded(home=HOME):
    return load_mixture_bundle(home / "bundle.json", expected_sha256=BUNDLE_SHA)


def features(frames, day):
    """The models' input rows of one day's flat races and every past start of its horses."""
    races = frames.races
    target = races.loc[pd.to_datetime(races.race_date).eq(pd.Timestamp(day)) & races.track_type.isin(["芝", "ダ"]), "race_id"]
    require(len(target), "OLD_MIX_NO_RACES")
    rows = assemble_feature_matrix(frames, end_date=day, wanted=frozenset(feature_profile()["full_columns"]), target_race_ids=frozenset(target)).assign(race_date=pd.Timestamp(day))
    past = frames.race_horses.loc[frames.race_horses.horse_id.isin(set(rows.horse_id)), ["race_id", "horse_id", "entry_status"]]
    return rows, past.merge(races[["race_id", "race_date"]], on="race_id", validate="many_to_one")


def predicted(bundle, rows, starts):
    """{race: {horse: the mean chance of the six models}}, as before any body weight is known."""
    out = {}
    for race, own in rows.groupby("race_id", sort=True):
        history = history_for(own, starts)
        assert_history_matches_features(own, history)
        found = predict_mixture(bundle, race, rows, history, "preweight", coefficient_grace_years=GRACE).predictions
        require(abs(sum(p.win for p in found.values()) - 1) < 1e-6, "OLD_MIX_SUM")
        out[race] = {h: float(p.win) for h, p in found.items()}
    return out
