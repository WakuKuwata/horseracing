"""Prepare immutable original061 observation and fixed state inputs."""
# ruff: noqa: E402 -- numerical thread limits set by imported model helper.
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


old = module("speed_prepare_models143", ROOT / "scripts/roi_explore/roi_improvement_143/models.py")
original = module("speed_prepare_original143", ROOT / "scripts/roi_explore/roi_improvement_143/features.py")
labels = module("speed_prepare_bt_labels", ROOT / "scripts/roi_explore/bt_form_20261104/prepare.py")
features = module("speed_prepare_features", HERE / "features.py")
import numpy as np
import pandas as pd

OUT = ROOT / "artifacts/speed-state-20261104"
DATA = ROOT / "artifacts/143-existing-feature-roi/data"
ROWS = ROOT / "artifacts/market_ev/rows_2007.parquet"
DELTA = ROOT / "artifacts/relative-ability-full-replay-20261103/delta"
GOING = ROOT / "artifacts/speed-state-20261104-going"
PRICES = ROOT / "artifacts/157-verified-roi-comparison/snapshot-v2"
JUDGED = ROOT / "artifacts/pl-top3-judged-replay-20261102"
NEARPOST = ROOT / "artifacts/pl-top3-nearpost-20261102"
PLAN = ROOT / "docs/plan/speed-state-validation-20261104.md"
KEYS = features.KEYS
META = ["race_id", "race_date", "venue_code", "distance", "track_type"]
CONFIG = {"features": features.CONFIG, "history_from": "2007-01-01", "base_through": "2026-06-26",
          "delta_from": "2026-06-27", "delta_through": "2026-10-30",
          "new_external_requests": 0, "new_db_read": "only missing40 hurdle race metadata+going, readonly",
          "history_surfaces": "all original061 surfaces; original143 explicit bad races excluded",
          "provenance": "posthoc reconstruction of saved result/history; not contemporaneously captured new features",
          "labels": "separate; long raw label, official payout wins on replays; nearpost top2/3 unknown"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, document):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def save(path, frame):
    with Path(path).open("xb") as stream:
        frame.to_parquet(stream, index=False)


def source_paths():
    return [Path(__file__), HERE / "features.py", PLAN, Path(old.__file__), Path(old.base.__file__),
            Path(old.base.legacy.__file__), Path(labels.__file__), Path(labels.features.__file__),
            *original.source_files(), ROOT / "scripts/tests/test_speed_state_features_20261104.py",
            ROOT / "scripts/tests/test_speed_state_prepare_20261104.py"]


def input_paths():
    return [ROWS, DATA / "manifest.json", *[DATA / f"{n}.parquet" for n in ("races", "race_horses", "race_results", "additions")],
            DELTA / "manifest.json", *[DELTA / f"{n}.parquet" for n in ("races", "race_horses", "race_results")],
            PRICES / "raw.parquet", PRICES / "manifest.json", GOING / "manifest.json", GOING / "races.parquet", GOING / "raw-going.parquet",
            GOING / "export-protocol.json", HERE / "going_export.py",
            JUDGED / "judged.parquet", JUDGED / "parity.json", JUDGED / "prepare-protocol.json",
            NEARPOST / "predictions.parquet", NEARPOST / "parity.json", NEARPOST / "protocol.json"]


def validate_frames(frames):
    r, h, rr = frames.races, frames.race_horses, frames.race_results
    if r.race_id.isna().any() or r.race_id.duplicated().any() or not r.race_id.astype(str).str.fullmatch(r"\d{12}").all():
        raise ValueError("Ambiguous history races")
    r["race_date"] = features.calendar(r.race_date)
    if not r.race_date.between("2007-01-01", "2026-10-30").all():
        raise ValueError("Unbounded history")
    for f in (h, rr):
        original.validate_keys(f, "history")
        if not f.race_id.isin(r.race_id).all():
            raise ValueError("Unmatched history race")
    if h.horse_number.isna().any() or h.duplicated(["race_id", "horse_number"]).any():
        raise ValueError("Ambiguous history field")
    if not original.key_index(rr).isin(original.key_index(h)).all():
        raise ValueError("Result without exact entry")
    appearances = h.merge(r[["race_id", "race_date"]], on="race_id", validate="many_to_one")
    if appearances.duplicated(["horse_id", "race_date"]).any():
        raise ValueError("Ambiguous horse/day before observation exclusions")
    return frames


def delta_frames():
    dm, pm, gm = read(DELTA / "manifest.json"), read(PRICES / "manifest.json"), read(GOING / "manifest.json")
    if dm["start"] != "2026-06-27" or dm["end"] != "2026-10-30":
        raise ValueError("Wrong history delta cutoff")
    for manifest in (dm, pm, gm):
        if manifest["settings"]["read_only"] != "on" or manifest["settings"]["isolation"] != "repeatable read":
            raise ValueError("Read-only repeatable-read provenance required")
    for name, info in dm["tables"].items():
        if sha(DELTA / f"{name}.parquet") != info["sha256"]:
            raise ValueError("Original delta changed")
    if sha(PRICES / "raw.parquet") != pm["tables"]["raw"]["sha256"]:
        raise ValueError("Saved snapshot changed")
    # New exporter also verifies the original40 keys and metadata before saving.
    if sha(GOING / "races.parquet") != gm["tables"]["races"]["sha256"]:
        raise ValueError("Missing-going supplement changed")
    races = pd.read_parquet(DELTA / "races.parquet")
    races["race_date"] = features.calendar(races.race_date)
    flat = pd.read_parquet(PRICES / "raw.parquet", columns=META+["going"],
                           filters=[("race_date", ">=", date(2026, 6, 27)), ("race_date", "<=", date(2026, 10, 30))])
    if flat.groupby("race_id")[META[1:]+["going"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Inconsistent saved race metadata")
    flat = flat.drop_duplicates("race_id")
    hurdle = pd.read_parquet(GOING / "races.parquet", columns=META+["going"])
    if len(flat) != 1184 or len(hurdle) != 40:
        raise ValueError("Supplement surface populations differ")
    metadata = pd.concat([flat, hurdle], ignore_index=True)
    metadata["race_date"] = features.calendar(metadata.race_date)
    if metadata.race_id.duplicated().any() or set(metadata.race_id) != set(races.race_id):
        raise ValueError("Incomplete/overlapping going keys")
    aligned = metadata.set_index("race_id").loc[races.race_id]
    for c in META[1:]:
        if not np.array_equal(races[c].to_numpy(), aligned[c].to_numpy()):
            raise ValueError(f"Saved/supplement delta metadata mismatch {c}")
    races["going"] = aligned.going.to_numpy()
    if races.going.isna().any():
        raise ValueError("Going remains missing")
    return original.Frames(races=races, race_horses=pd.read_parquet(DELTA / "race_horses.parquet"),
                           race_results=pd.read_parquet(DELTA / "race_results.parquet"))


def load_frames():
    manifest = read(DATA / "manifest.json")
    for n in ("races", "race_horses", "race_results", "additions"):
        if sha(DATA / f"{n}.parquet") != manifest["files"][n]["sha256"]:
            raise ValueError("Original143 material changed")
    frames = original.bounded_frames(original.Frames(**{n: pd.read_parquet(DATA / f"{n}.parquet")
                        for n in ("races", "race_horses", "race_results")}))
    delta = delta_frames()
    combined = original.Frames(**{n: pd.concat([getattr(frames, n), getattr(delta, n)], ignore_index=True)
                                  for n in ("races", "race_horses", "race_results")})
    return validate_frames(combined), frames, delta


def build_observations(frames):
    """Original061 arithmetic with exact race_id retained for independent audit."""
    speed = original.speed
    samples = speed._race_samples(frames)
    baseline = speed._cell_baseline_before(samples)
    races = frames.races[["race_id", "race_date", *speed._CELL]].copy()
    rr = frames.race_results[[*KEYS, "result_status", "finish_time"]].copy()
    rr["time_s"] = original.pace._to_seconds(rr.finish_time)
    runs = rr.loc[rr.result_status.eq("finished") & rr.time_s.notna()].merge(races, on="race_id", validate="many_to_one")
    runs = runs.merge(baseline, on=[*speed._CELL, "race_date"], how="left", validate="many_to_one")
    runs["spdfig_z"] = np.clip((runs.cell_mean_before-runs.time_s)/runs.cell_std_before, -5, 5)
    obs = runs.loc[runs.spdfig_z.notna(), KEYS+["race_date", "spdfig_z"]].reset_index(drop=True)
    prior = speed._figure_runs(frames).reset_index(drop=True)
    pd.testing.assert_frame_equal(obs[prior.columns], prior, check_exact=True)
    return obs


def add_features(observations, frame):
    extra = features.history_features(observations, frame)
    if set(features.EXTRA+["speed_last_observation_date"]) & set(frame):
        raise ValueError("Original frame already contains new feature column")
    out = frame.reset_index(drop=True).copy()
    for c in features.EXTRA+["speed_last_observation_date"]:
        out[c] = extra[c].to_numpy()
    pd.testing.assert_frame_equal(out[frame.columns], frame.reset_index(drop=True), check_exact=True)
    return out


def prepare(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(source_paths()+input_paths()))}
    write(out / "prepare-protocol.json", {"config": CONFIG, "input_and_source_sha256": bindings})
    frames, base_frames, delta = load_frames()
    for n in ("races", "race_horses", "race_results"):
        save(out / f"history-{n}.parquet", getattr(frames, n))
    obs = build_observations(frames)
    base_obs = build_observations(base_frames)
    pd.testing.assert_frame_equal(obs.loc[obs.race_date.le("2026-06-26")].reset_index(drop=True), base_obs, check_exact=True)
    save(out / "observations.parquet", obs)
    target = old.base.read_rows(ROWS)
    original.validate_reference(base_frames, target)
    prepared = add_features(obs, target)
    static_original = pd.read_parquet(DATA / "additions.parquet", columns=KEYS+features.STATIC[:5])
    check = prepared[KEYS+features.STATIC[:5]].merge(static_original, on=KEYS, validate="one_to_one", suffixes=("", "_original"))
    parity = {}
    for c in features.STATIC[:5]:
        np.testing.assert_allclose(check[c], check[c+"_original"], rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(check[c].to_numpy(np.float32), check[c+"_original"].to_numpy(np.float32))
        difference = (check[c]-check[c+"_original"]).abs().max()
        parity[c] = float(difference) if pd.notna(difference) else 0.
    raw_labels = pd.read_parquet(ROWS, columns=KEYS+["finish_order", "result_status"])
    prepared = labels.add_labels(prepared, raw_labels)
    save(out / "prepared-input.parquet", prepared)
    result = {"config": CONFIG, "history_races": len(frames.races), "history_rows": len(frames.race_horses),
              "observations": len(obs), "base_observations": len(base_obs), "base_prefix_bit_equal": True,
              "static061_parity_max_abs": parity, "static061_training_float32_bit_equal": True, "cohorts": {}}
    for cohort, path in (("judged389", JUDGED / "judged.parquet"), ("nearpost21", NEARPOST / "predictions.parquet")):
        frame = pd.read_parquet(path)
        replay = add_features(obs, frame)
        replay = labels.add_labels(replay, delta.race_results, official=True, unavailable=cohort == "nearpost21")
        save(out / f"replay-{cohort}.parquet", replay)
        result["cohorts"][cohort] = {"races": int(replay.race_id.nunique()), "rows": len(replay),
            "complete_topk_races": int(replay.loc[replay.complete_results].race_id.nunique()),
            "available_prior_histories": int(replay.asof_spdfig_count.gt(0).sum())}
    result["target"] = {"rows": len(prepared), "original_columns_bit_unchanged": True,
                         "nonmissing": {c: int(prepared[c].notna().sum()) for c in features.EXTRA}}
    for name, expected in bindings.items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Input/source changed during preparation: {name}")
    result["prepared_sha256"] = {p.name: sha(p) for p in sorted(out.glob("*.parquet"))}
    write(out / "input-summary.json", result)
    print(json.dumps({"status": "PREPARED", "observations": len(obs), "cohorts": result["cohorts"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
