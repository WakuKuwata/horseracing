"""前夜の仕事:翌日の平地について、旧モデルの 1 着の確率を計算して記録に残す。朝の予測はこの記録を読むだけ。

- 読むのは、固定した表(frozen.py)と、常駐の保存に届いているファイル、登録済みのモデルのファイルだけ。通信も DB の読み書きもしない。
- 材料のファイルが前の回と同じなら何もしない。新しい版が届いていたら、別の記録をもう 1 つ書く(前の記録は消さない)。
- 記録が作れない夜は、理由を残して終わる。朝の予測は今の版(v50)のまま出る。

    live/.venv/bin/python -m scripts.stable_old_mix.night run            # 19 時より後は翌日、朝 8 時より前は当日
    live/.venv/bin/python -m scripts.stable_old_mix.night run --day 2026-12-20 --cutoff 2026-12-19T23:30:00+09:00 --live <写しの置き場>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c

from . import frames as F

ROOT = c.ROOT
JST = dt.timezone(dt.timedelta(hours=9))
HOME = ROOT / "artifacts/stable-old-mix"
FROZEN, LIVE = HOME / "frozen-v1", HOME / "live"
SCHEMA = "stable-old-mix-night-v1"
MAX_LACKING = 1  # past race days without files, among the last LOOK days
LOOK = 21


def target(now):
    """The race day a run at `now` is for: tomorrow in the evening, today in the early morning."""
    now = now.astimezone(JST)
    return now.date() + dt.timedelta(days=1) if now.hour >= 19 else now.date() if now.hour < 8 else None


def inputs_sha(files, day, frozen):
    return c.digest([frozen, *sorted([d.isoformat(), k, m.raw_sha256, m.source_id] for d, found in files.items() for k, m in found.items() if d < day or k in F.BEFORE)])


def records(live, day):
    """The day's records, oldest first."""
    out = []
    for path in sorted((Path(live) / day.isoformat()).glob("mix-*.json")):
        value = c.sealed(c.read(path), "mix_sha")
        c.require(value["schema"] == SCHEMA and value["race_date"] == day.isoformat(), "OLD_MIX_RECORD")
        out.append(value)
    return sorted(out, key=lambda v: v["made_at"])


def run(day, cutoff, *, live=LIVE, frozen=FROZEN, clock=lambda: dt.datetime.now(dt.UTC)):
    """Write one record for `day` from what had arrived by `cutoff`; return its status."""
    from . import frozen as Z
    from . import mix

    after = dt.date.fromisoformat(c.read(frozen / "manifest.json")["through"])
    c.require(day > after, "OLD_MIX_INSIDE_THE_FROZEN_PART")
    files = F.saved(ROOT, after, day, cutoff)
    if "BAC" not in files.get(day, {}):
        return {"status": "NO_CARDS", "race_date": day.isoformat()}
    kept = c.read(frozen / "manifest.json")["frozen_sha"]
    sources = inputs_sha(files, day, kept)
    if any(v["inputs_sha"] == sources for v in records(live, day)):
        return {"status": "UNCHANGED", "race_date": day.isoformat()}
    record, frames, names, people = Z.load(frozen)
    whole, missing, read = F.through(frames, names, people, ROOT, day, cutoff, after)
    late = [d for d in missing if d >= day - dt.timedelta(days=LOOK)]
    c.require(len(late) <= MAX_LACKING, "OLD_MIX_PAST_DAYS_MISSING")
    rows, starts = mix.features(whole, day)
    races = mix.predicted(mix.loaded(), rows, starts)
    c.require(all(math.isfinite(p) and 0 < p < 1 for r in races.values() for p in r.values()), "OLD_MIX_VALUES")
    made = clock()
    store = ArtifactStore((Path(live) / day.isoformat()).resolve())
    name = f"{made.astimezone(JST):%Y%m%dT%H%M%S}"
    rows.to_parquet(store.path(f"rows-{name}.parquet"), index=False)
    value = c.seal({"schema": SCHEMA, "race_date": day.isoformat(), "made_at": made.isoformat(), "cutoff": cutoff.isoformat(), "frozen_sha": record["frozen_sha"],
                    "model_bundle_sha": mix.BUNDLE_SHA, "inputs_sha": sources, "files": read, "missing_days": {d.isoformat(): why for d, why in missing.items()},
                    "rows": {"file": f"rows-{name}.parquet", "sha256": c.file_sha(store.path(f"rows-{name}.parquet"))},
                    "body_weight_known": False, "target_market_prices_used": False, "races": races}, "mix_sha")
    store.write_json(f"mix-{name}.json", value)
    return {"status": "MADE", "race_date": day.isoformat(), "races": len(races), "file": f"mix-{name}.json"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    r = p.add_subparsers(dest="command", required=True).add_parser("run")
    r.add_argument("--day", type=dt.date.fromisoformat)
    r.add_argument("--cutoff", type=dt.datetime.fromisoformat)
    r.add_argument("--live", type=Path, default=LIVE)
    r.add_argument("--frozen", type=Path, default=FROZEN)
    a = p.parse_args(argv)
    now = dt.datetime.now(dt.UTC)
    day = a.day or target(now)
    if day is None:
        out = {"status": "NOT_THE_TIME"}
    else:
        try:
            out = run(day, a.cutoff or now, live=a.live, frozen=a.frozen)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            out = {"status": "FAILED", "race_date": day.isoformat(), "reason": str(error) if isinstance(error, c.AutomationNotReady) else type(error).__name__}
    print(json.dumps({"at": now.isoformat(), **out}, ensure_ascii=False), flush=True)
    return 0 if out["status"] != "FAILED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
