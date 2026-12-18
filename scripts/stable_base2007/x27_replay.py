"""224 照合 3:J5 の再生(保存済みの朝の入力で本番の `publish` を一時の置き場で走らせる)の中で X27 を通す。

J5 の再生はそのまま走らせ(X26 の値を書き、J5 の判定をそのまま受ける)、X26 の土台の計算(`v24_extension.predict`)
が呼ばれたところで、同じ引数のまま X27 を 2 通り計算して記録する。
- 戻し:X27 の道筋で、木だけ本番の木(芝は X26 の芝の一式、ダートは v21 の根)に戻したもの。X26 とビット一致すること。
- X27:この版の木。X26 との差と、S+K の材料・充足・結合を記録する。
X27 に渡す材料は本番の生成と同じ関数で取る。朝の KYI は `_member_subset`、後の日の確定版 SED は `_recent`
(本番の form が使った確定版。来歴の sha と一致することを確かめる)。

    live/.venv/bin/python -m scripts.stable_base2007.x27_replay stage --j5 <j5 stage の出力> --output <空のフォルダ>
    live/.venv/bin/python -m scripts.stable_base2007.x27_replay replay --j5 <j5 stage の出力> --x27 <stage の出力> \\
        --day 2026-12-13 --output <空のフォルダ>
"""

from __future__ import annotations

import argparse
import datetime as dt
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_forecast as forecast
from scripts.jrdb_morning184 import common as c
from scripts.stable_rollover221 import j5_release, rehearsal, v24_extension

from . import x27_release as x27

ROOT = c.ROOT


def stage(j5_staged, output, *, now=None):
    """X27 for the rehearsal: prepared against the J5 stage's X26 (window 2026-07..2027-01)."""
    now = now or dt.datetime.combine(dt.date(2026, 12, 13), dt.time(7), serving.JST)
    parent = serving.turf_clock_profile_activation(ROOT, now=now)
    c.require(parent is not None, "X27_REPLAY_PARENT_V16")
    with j5_release.rehearsal_window():
        return x27.prepare(ROOT, output, parent, x26_folder=Path(j5_staged).resolve() / "x26",
                           turf_trees=x27.ROOT / "artifacts/stable-base2007/x27/turf-trees-v1",
                           dirt_trees=x27.ROOT / "artifacts/stable-base2007/x27/dirt-trees-v1")


def _collector(day):
    settings = c.sealed(c.read(rehearsal.SETTINGS), "settings_sha")
    directory = Path(settings["artifact_root"]) / day.isoformat() / "morning"
    state = c.sealed(c.read(directory / "pipeline-state.json"), "state_sha")
    return Path(state["collection_path"]).parent


def _stats(rows, base, other):
    out = {}
    track = rows.track_code.to_numpy(int)
    for name, mask in (("turf", track == 1), ("dirt", track == 2)):
        if not mask.any():
            continue
        diff = np.abs(other[mask] - base[mask])
        out[name] = {"runners": int(mask.sum()), "races": int(rows.loc[mask, "race_id"].nunique()),
                     "mean_abs_diff": dict(zip(("win", "top2", "top3"),
                                               map(float, diff.mean(axis=0)), strict=True)),
                     "max_abs_diff": float(diff.max())}
    return out


def replay(j5_staged, x27_folder, day, output):
    x27_folder = Path(x27_folder).resolve()
    collector = _collector(day)
    original = v24_extension.predict
    seen = []

    def wrapper(root, release, day_, cutoff, rows, form, incumbent, *, history_receipts, ukc_member, bac_member,
                form_archive_sha, folder):
        values, proof = original(root, release, day_, cutoff, rows, form, incumbent,
                                 history_receipts=history_receipts, ukc_member=ukc_member, bac_member=bac_member,
                                 form_archive_sha=form_archive_sha, folder=folder)
        try:
            # X27 calls `v24_extension.predict` itself: give it the real one while it runs.
            with patch.object(v24_extension, "predict", original):
                seen.append(_x27(root, day_, cutoff, rows, form, incumbent, values, history_receipts, ukc_member,
                                 bac_member, form_archive_sha, folder))
        except Exception as exc:  # recorded and reported; the J5 replay itself goes on with X26
            seen.append({"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]})
        return values, proof

    def _x27(root, day_, cutoff, rows, form, incumbent, values, history_receipts, ukc_member, bac_member,
             form_archive_sha, folder):
        members = forecast._member_subset(collector, cutoff, required=False)
        end = day_ - dt.timedelta(days=forecast.ability.LAG)
        sed = [m for m in forecast._recent(end, cutoff) if m.day > x27.SED_BASE_END]
        refs = {r["member_sha256"] for r in history_receipts
                if not r.get("history_role") and r.get("kind") == "SED" and r["data_date"] > x27.SED_BASE_END.isoformat()}
        c.require({morning.reference(m)["member_sha256"] for m in sed} == refs, "X27_REPLAY_SED_NOT_THE_FORM_SOURCES")
        parent = serving.turf_clock_profile_activation(root, now=cutoff)
        record = c.sealed(c.read(x27_folder / "manifest.json"), "release_sha")
        common = dict(history_receipts=history_receipts, ukc_member=ukc_member, bac_member=bac_member,
                      form_archive_sha=form_archive_sha, kyi_member=members["KYI"], sed_members=sed,
                      folder=x27_folder, x26_folder=folder)
        deployed = (x27._turf_files(folder), x27._dirt_roots(serving.flat_ukc_age_release_path(root).parent))
        back, back_proof = x27.predict(root, record, day_, cutoff, rows, form, incumbent.copy(), parent=parent,
                                       trees=deployed, **common)
        new, new_proof = x27.predict(root, record, day_, cutoff, rows, form, incumbent.copy(), parent=parent, **common)
        return {
            "runners": len(rows), "races": int(rows.race_id.nunique()),
            "swap_back_bitwise_equal_to_x26": bool(np.array_equal(back, values)),
            "x27_differs_from_x26": not bool(np.array_equal(new, values)),
            "x27_vs_x26": _stats(rows, values, new),
            "sk": new_proof["sk"], "joins": new_proof["joins"], "swap_back_joins": back_proof["joins"],
            "x27_values_in_range": bool(np.isfinite(new).all() and (new >= 0).all() and (new <= 1).all()),
        }

    with patch.object(v24_extension, "predict", wrapper):
        j5_path = j5_release.replay(j5_staged, day, output / "j5")
    j5 = c.read(j5_path)
    c.require(len(seen) == 1, "X27_REPLAY_FOUNDATION_CALLS")
    result = seen[0]
    accepted = ("error" not in result and j5["accepted"] and result["swap_back_bitwise_equal_to_x26"]
                and result["x27_differs_from_x26"] and result["x27_values_in_range"])
    store = ArtifactStore(Path(output).resolve())
    return store.write_json("report.json", c.seal({
        "schema": "stable-base2007-x27-replay-v1", "day": day.isoformat(), "accepted": accepted,
        "j5": {"accepted": j5["accepted"], "failures": j5["failures"], "report_sha": j5.get("report_sha")},
        "x27_release_sha": c.sealed(c.read(x27_folder / "manifest.json"), "release_sha")["release_sha"],
        **result, "serving_changed": False,
    }, "report_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("stage")
    a.add_argument("--j5", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    b = sub.add_parser("replay")
    b.add_argument("--j5", type=Path, required=True)
    b.add_argument("--x27", type=Path, required=True)
    b.add_argument("--day", type=dt.date.fromisoformat, required=True)
    b.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "stage":
        print(stage(args.j5, args.output))
    else:
        print(replay(args.j5, args.x27, args.day, args.output.resolve()))


if __name__ == "__main__":
    main()
