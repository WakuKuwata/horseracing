"""221: 2026-07-01 版の芝の土台を 2027 年前半に延長して使う(利用者決定 2026-12-16「(i) 7 月版を延長」)。

本番の芝の土台(`stable_turf_annual_adopted_runtime`)は学習の期間(2026-07-01〜2027-01-01)を定数で持ち、
期間の外の日は止める。そのファイルは朝のジョブに束縛されているので書き換えない。代わりに:
- 部品のファイルと元の manifest.json は一字一句そのまま写す(`verify_release` の検査を全部そのまま通す)。
- 延長の記録 `extension.json` を別に封印する。中身は元の release_sha、学習の期間、使える期間
  (2027-01-01〜2027-07-01)、利用者の決定と過去比較の証拠(`extension-evidence.json` に写す)、このファイルの sha。
- 予測は `stable_turf_annual_adopted_runtime.predict` の写しで、日付の検査だけ「使える期間」に替え、
  証明に延長の記録を足す。写しが本番の関数と 4 か所しか違わないことはテストで確かめる。

    live/.venv/bin/python -m scripts.stable_rollover221.turf_extension prepare --output <空のフォルダ>/turf --evidence <turf_analogue の report.json>
    live/.venv/bin/python -m scripts.stable_rollover221.turf_extension verify --release <フォルダ>/turf
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_turf_annual_adopted_runtime as runtime

c, flat, KEYS, HEADS = runtime.c, runtime.flat, runtime.KEYS, runtime.HEADS
projection, serving = runtime.projection, runtime.serving
MODEL, STAGE, PERIOD, _forecasts = runtime.MODEL, runtime.STAGE, runtime.PERIOD, runtime._forecasts
SCHEMA = "stable-rollover221-turf-extension-v1"
# The deployed v17 turf bundle: its files are copied byte for byte (after `verify_release`).
DEPLOYED = c.ROOT / "artifacts/source-exclusive180/stable-forecast/releases/jrdb-stable-pl-flat-annual-adopted-v17/turf"
DEPLOYED_MANIFEST_SHA = "e964b7ad360da3abd97d27f53d26bde0422a6fcd96961cc90e6f157a7074fb62"
# The approved evidence of the decision (turf_analogue run of 2026-12-16).
EVIDENCE_SOURCE = c.ROOT / "artifacts/stable-rollover221/turf-analogue-v1/report.json"
EVIDENCE_PINS = {
    "file_sha256": "064d055248cc06294b2097aeb6a9b908345a8462b8cb53d27315d247ebacb38f",
    "report_sha": "7cd37aa35b9d2fa235319ccd0ba057fcf0cafd60a36240e67537ece095ea9c1f",
    "protocol_sha": "52b6eb91d8b85fde8df1776f613e63483e4a255ff28ef24e936168bc6064d9fd",
    "components_sha": "bb6f107bc7d2829d59a28dc58348c06bd6674f72bff3b2ad500e009011f4a0a5",
    "verdict": "INCONCLUSIVE",
}
VALID_FROM, VALID_UNTIL = "2027-01-01", "2027-07-01"
EVIDENCE_FILE = "extension-evidence.json"
EVIDENCE_SCHEMA = "stable-rollover221-turf-analogue-v2"
DECISION = {
    "date": "2026-12-16",
    "by": "user",
    "choice": "(i) 7 月版を延長",
    "context": "Option A (refit trunk and embedding, hold the upper layers) did not qualify in the past-anchor analogue study (INCONCLUSIVE); refitting at all could not be shown better than keeping the previous vintage.",
}


def _code_sha():
    return c.file_sha(Path(__file__))


def _canonical_day(value):
    c.require(isinstance(value, str) and date.fromisoformat(value).isoformat() == value, "TURF221_EXTENSION_DATE")
    return date.fromisoformat(value)


def _evidence(path):
    """The approved evidence report, by file sha and by its sealed contents."""
    path = Path(path)
    c.require(path.name == EVIDENCE_FILE or path == EVIDENCE_SOURCE, "TURF221_EXTENSION_EVIDENCE_PATH")
    c.require(not path.is_symlink() and c.file_sha(path) == EVIDENCE_PINS["file_sha256"], "TURF221_EXTENSION_EVIDENCE")
    report = c.sealed(c.read(path), "report_sha")
    c.require(
        report["schema"] == EVIDENCE_SCHEMA
        and report["report_sha"] == EVIDENCE_PINS["report_sha"]
        and report["protocol_sha"] == EVIDENCE_PINS["protocol_sha"]
        and report["components_sha"] == EVIDENCE_PINS["components_sha"]
        and report["result"]["verdict"] == EVIDENCE_PINS["verdict"]
        and report["serving_changed"] is False,
        "TURF221_EXTENSION_EVIDENCE",
    )
    return report


def prepare(root, output, evidence_path=EVIDENCE_SOURCE, *, valid_from=VALID_FROM, valid_until=VALID_UNTIL):
    """Copy the verified deployed 2026-07-01 turf bundle byte for byte and seal the extension record."""
    c.require(c.file_sha(DEPLOYED / "manifest.json") == DEPLOYED_MANIFEST_SHA, "TURF221_EXTENSION_DEPLOYED_MANIFEST")
    manifest, sources = runtime.verify_release(DEPLOYED)
    evidence = _evidence(evidence_path)
    store = ArtifactStore(Path(output).resolve())
    for relative, source in sources.items():
        store.write_bytes(relative, source.read_bytes())
    store.write_bytes("manifest.json", (DEPLOYED / "manifest.json").read_bytes())
    copied = store.write_bytes(EVIDENCE_FILE, Path(evidence_path).read_bytes())
    record = c.seal(
        {
            "schema": SCHEMA,
            "model": MODEL,
            "base_release_sha": manifest["release_sha"],
            "trained_period": dict(PERIOD),
            "valid_from": valid_from,
            "valid_until": valid_until,
            "refitted": False,
            "decision": DECISION,
            "evidence": {
                "file": EVIDENCE_FILE,
                "sha256": c.file_sha(copied),
                "report_sha": evidence["report_sha"],
                "protocol_sha": evidence["protocol_sha"],
                "verdict": evidence["result"]["verdict"],
            },
            "code_sha": _code_sha(),
        },
        "extension_sha",
    )
    store.write_json("extension.json", record)
    verify_extension(store.root)
    return record


def verify_extension(directory):
    """`runtime.verify_release` unchanged, then the sealed extension record on top."""
    directory = Path(directory).resolve()
    manifest, paths = runtime.verify_release(directory)
    c.require(c.file_sha(directory / "manifest.json") == DEPLOYED_MANIFEST_SHA, "TURF221_EXTENSION_DEPLOYED_MANIFEST")
    record = c.sealed(c.read(directory / "extension.json"), "extension_sha")
    c.require(set(record) == {"schema", "model", "base_release_sha", "trained_period", "valid_from", "valid_until",
                              "refitted", "decision", "evidence", "code_sha", "extension_sha"}
              and record["evidence"].get("file") == EVIDENCE_FILE, "TURF221_EXTENSION_RECORD")
    evidence = _evidence(directory / EVIDENCE_FILE)
    # Canonical YYYY-MM-DD only, so the copied predict's string comparison is chronological.
    start, end = (_canonical_day(record[k]) for k in ("valid_from", "valid_until"))
    c.require(
        record["schema"] == SCHEMA
        and record["model"] == manifest["model"] == MODEL
        and record["base_release_sha"] == manifest["release_sha"]
        and record["trained_period"] == manifest["period"] == PERIOD
        # The window follows the trained period without a gap or overlap and lasts one half-year.
        and record["valid_from"] == PERIOD["next_anchor"]
        and start < end <= date(start.year + (start.month + 5) // 12, (start.month + 5) % 12 + 1, 1)
        and record["refitted"] is False
        and record["decision"] == DECISION
        and record["evidence"]["sha256"] == EVIDENCE_PINS["file_sha256"]
        and evidence["report_sha"] == record["evidence"]["report_sha"]
        and evidence["protocol_sha"] == record["evidence"]["protocol_sha"]
        and evidence["result"]["verdict"] == record["evidence"]["verdict"]
        and record["code_sha"] == _code_sha(),
        "TURF221_EXTENSION_RECORD",
    )
    return manifest, paths, record


def predict(
    root,
    day,
    cutoff,
    feature_rows,
    form,
    incumbent,
    *,
    release_dir,
    history_receipts=(),
):
    """`stable_turf_annual_adopted_runtime.predict` with the validity window of the extension record."""
    manifest, paths, extension = verify_extension(release_dir)
    stamp = day.isoformat()
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(serving.JST).date() == day
        and extension["valid_from"] <= stamp < extension["valid_until"],
        "TURF221_EXTENSION_CUTOFF_OR_WINDOW",
    )
    rows = feature_rows.reset_index(drop=True)
    c.require(
        isinstance(incumbent, np.ndarray)
        and incumbent.shape == (len(rows), len(HEADS))
        and incumbent.dtype == np.dtype(float)
        and np.isfinite(incumbent).all()
        and rows.race_date.eq(stamp).all()
        and not rows.duplicated(KEYS).any(),
        "TURF_ANNUAL_RUNTIME_EXPECTED_FLAT_KEYS",
    )
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]][: len(sizes)]
    track = rows.track_code.to_numpy(dtype=int)
    c.require(
        np.isin(track, (1, 2)).all()
        and rows.race_id.nunique() == len(sizes)
        and np.array_equal(track, np.repeat(track[starts], sizes))
        and np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes))
        and (sizes >= 3).all(),
        "TURF_ANNUAL_RUNTIME_WHOLE_FLAT_FIELD",
    )
    end = (day - timedelta(days=projection.rival.LAG)).isoformat()
    history_receipts = tuple(history_receipts)
    c.require(
        all(
            date.fromisoformat(item["data_date"]) <= date.fromisoformat(end)
            and (
                item.get("available_at") is None
                or datetime.fromisoformat(item["available_at"]) <= cutoff
            )
            for item in history_receipts
        ),
        "TURF_ANNUAL_RUNTIME_HISTORY_RECEIPT_BOUNDARY",
    )
    mask = track == 1
    selected = rows.loc[mask, KEYS].reset_index(drop=True)
    final = incumbent.copy()
    if mask.any():
        c.require(
            not form.empty and form.race_date.le(end).all(),
            "TURF_ANNUAL_RUNTIME_FORM_NOT_AS_OF",
        )
        card = flat._order(projection._projection(rows, sizes, form, day))
        pd.testing.assert_frame_equal(
            card[KEYS], selected, check_dtype=False, check_exact=True
        )
        final[mask] = _forecasts(card, sizes[track[starts] == 1], paths)
    return final, c.seal(
        {
            "model": MODEL,
            "release_sha": manifest["release_sha"],
            "as_of": cutoff.isoformat(),
            "history_allowed_through": end,
            "form_through": None if form.empty else str(form.race_date.max()),
            "history_receipts_sha": c.digest(list(history_receipts)),
            "races": int(selected.race_id.nunique()),
            "runners": len(selected),
            "exact_turf_input_keys_sha": c.digest(
                selected.astype(str).to_dict("records")
            ),
            "weights": manifest["weights"],
            "stage": STAGE,
            "extension_sha": extension["extension_sha"],
            "trained_period": extension["trained_period"],
            "valid_window": [extension["valid_from"], extension["valid_until"]],
            "same_day_odds_probability_input": False,
        },
        "proof_sha",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--evidence", type=Path, default=EVIDENCE_SOURCE)
    v = sub.add_parser("verify")
    v.add_argument("--release", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "prepare":
        print(prepare(c.ROOT, args.output, args.evidence)["extension_sha"])
    else:
        print(verify_extension(args.release)[2]["extension_sha"])


if __name__ == "__main__":
    main()
