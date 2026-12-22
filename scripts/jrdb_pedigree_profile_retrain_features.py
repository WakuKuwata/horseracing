"""Materialize dated sire/damsire performance profiles on the pinned 204 cohorts."""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb.errors import JrdbDecodeError
from scripts import jrdb_dam_phenotype_features as pedigree
from scripts import jrdb_maternal_clock204 as maternal
from scripts import jrdb_pedigree_pace_workout as pace_workout

KEYS = pedigree.KEYS
C, E = maternal.C, maternal.E
OUT = C.ROOT / "artifacts/sk-10am-pedigree-profile-retrain-20261126"
UKC_SOURCE = C.ROOT / "artifacts/sk-10am-pedigree-patterns204-20261126/sources.json"
ROLES = {"sire": (50, 166), "damsire": (122, 174)}
DISTANCES = {"sprint": (0, 1400), "mile": (1400, 1800), "middle": (1800, 2200), "long": (2200, 5000)}
SURFACES = {"turf": "芝", "dirt": "ダ"}
CLOCK_CONTEXT = tuple(f"clock_{surface}_{band}" for surface in SURFACES for band in DISTANCES)
METRICS = ("clock", *CLOCK_CONTEXT, "front_third", "late_third", "early_growth")
SHRINKAGE = 10.0
METRIC_PRIORS = {"front_third": 1 / 3, "late_third": 1 / 3}
PROFILE_COLUMNS = [f"pp_{role}_{metric}" for role in ROLES for metric in (*METRICS, "clock_upper", "clock_std")]
SUPPORT_COLUMNS = [f"pp_{role}_{metric}" for role in ROLES for metric in
                   ("known", *(f"{name}_log_n" for name in METRICS))]


def dated_relatives(history):
    """Resolve exact entrants from the same-day UKC, dropping conflicting records."""
    files, rejected, missing, found_rows = {}, Counter(), [], []
    for stamp, group in history.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        available = stamp.replace("-", "")
        wanted = set(group.horse_id)
        records = pedigree.filed_rows("UKC", stamp, pedigree.raw197.RECORD["UKC"], files)
        if not records:
            missing.append(stamp)
        conflicts, found = set(), {}
        for _, _, raw in records:
            changed = pedigree.raw197.text(raw, 269, 8)
            if len(changed) != 8 or not changed.isascii() or not changed.isdigit() or not "19000101" <= changed <= available:
                rejected["invalid_or_late_update_date"] += 1
                continue
            try:
                horse, birth = pedigree.horse_identity(pedigree.raw197.text(raw, 1, 8),
                                                       pedigree.raw197.text(raw, 158, 8), day.year)
            except (ValueError, JrdbDecodeError):
                rejected["invalid_identity"] += 1
                continue
            if horse not in wanted or birth > stamp:
                continue
            relatives = tuple(pedigree.name_key(pedigree.raw197.text(raw, offset, 36),
                                                pedigree.raw197.text(raw, year, 4))
                              for offset, year in ROLES.values())
            for role, key in zip(ROLES, relatives, strict=True):
                if key is not None and not key[-4:] < birth[:4]:
                    rejected[f"{role}_birth_not_before_horse"] += 1
            relatives = tuple(key if key is not None and key[-4:] < birth[:4] else None for key in relatives)
            record = (birth, *relatives)
            if horse in found and found[horse] != record:
                conflicts.add(horse)
            found[horse] = record
        rejected["same_day_conflicts"] += len(conflicts)
        found_rows.extend((stamp, horse, *record[1:]) for horse, record in found.items() if horse not in conflicts)
    keys = pd.DataFrame(found_rows, columns=["race_date", "horse_id", *ROLES])
    assert not keys.duplicated(["race_date", "horse_id"]).any()
    return keys, files, {"missing_dates": missing, "rejected": dict(rejected), "matched_rows": len(keys)}


def historical_metrics(history, clocks):
    data = history.merge(clocks[KEYS + ["clock_target"]], on=KEYS, how="left", validate="one_to_one")
    data = data.rename(columns={"clock_target": "clock"})
    for surface, code in SURFACES.items():
        for band, (lower, upper) in DISTANCES.items():
            valid = data.track_type.eq(code) & data.distance.gt(lower) & data.distance.le(upper)
            data[f"clock_{surface}_{band}"] = data.clock.where(valid)

    pace_refs = pace_workout.pace_source_refs()
    E.verified(pace_refs["sed_proof"])
    identity = KEYS + ["horse_number"]
    pace_columns = ["estimated_first3f_rank_frac", "early_position_frac", "last3f_rank_frac"]
    pace = pd.read_parquet(E.verified(pace_refs["sed_facts"]), columns=identity + pace_columns)
    pace = pace[identity].assign(
        front_third=pace[pace_columns[:2]].mean(axis=1), late_third=pace[pace_columns[2]],
    )
    for metric in ("front_third", "late_third"):
        valid = pace[metric].between(0, 1)
        pace[metric] = pace[metric].le(1 / 3).astype(float).where(valid)
    data = data.merge(pace, on=identity, how="left", validate="one_to_one")

    first = data.loc[data.career_starts.eq(0), ["horse_id", "race_date", "track_type", "clock", *ROLES]]
    first = first.rename(columns={name: f"debut_{name}" for name in first if name != "horse_id"})
    third = data.loc[data.career_starts.eq(2), KEYS + ["track_type", "clock", *ROLES]].merge(
        first, on="horse_id", validate="one_to_one",
    )
    elapsed = (pd.to_datetime(third.race_date) - pd.to_datetime(third.debut_race_date)).dt.days
    same_surface = third.track_type.eq(third.debut_track_type) & elapsed.between(1, 365)
    for role in ROLES:
        valid = same_surface & third[role].notna() & third[role].eq(third[f"debut_{role}"])
        third[f"{role}_growth"] = third.clock.sub(third.debut_clock).where(valid)
    return data.merge(third[KEYS + [f"{role}_growth" for role in ROLES]], on=KEYS, how="left",
                      validate="one_to_one"), {key: value for key, value in pace_refs.items() if key != "kyi_raw"}


def profiles(current, past, role):
    columns = ["horse_id", role, *METRICS[:-1], f"{role}_growth"]
    rows = past.loc[past[role].notna(), columns].rename(columns={f"{role}_growth": "early_growth"})
    individuals = rows.groupby([role, "horse_id"], sort=False, observed=True)[list(METRICS)].mean().reset_index()
    # Use one mean per other offspring for each trait and each time cutoff.
    individuals["clock_upper"] = individuals.clock.ge(1.0).astype(float).where(individuals.clock.notna())
    individuals["clock_square"] = individuals.clock.pow(2)
    traits = [*METRICS, "clock_upper", "clock_square"]
    groups = individuals.groupby(role, sort=False, observed=True)
    totals = current[[role]].join(groups[traits].sum(), on=role, validate="many_to_one")
    counts = current[[role]].join(groups[list(METRICS)].count(), on=role, validate="many_to_one")
    own = current[[role, "horse_id"]].merge(individuals, on=[role, "horse_id"], how="left",
                                            sort=False, validate="many_to_one")
    other_total = totals[traits].fillna(0).to_numpy() - own[traits].fillna(0).to_numpy()
    other_count = counts[list(METRICS)].fillna(0).to_numpy() - own[list(METRICS)].notna().to_numpy()
    assert (other_count >= 0).all()
    prefix = f"pp_{role}_"
    out = {f"{prefix}known": current[role].notna().to_numpy(dtype=np.float32)}
    for i, metric in enumerate(METRICS):
        support = other_count[:, i]
        prior = METRIC_PRIORS.get(metric, 0)
        value = (other_total[:, i] + SHRINKAGE * prior) / (support + SHRINKAGE)
        out[f"{prefix}{metric}"] = np.where(support > 0, value, np.nan)
        out[f"{prefix}{metric}_log_n"] = np.log1p(support)
    support = other_count[:, 0]
    upper = (other_total[:, -2] + SHRINKAGE * 0.16) / (support + SHRINKAGE)
    mean = other_total[:, 0] / np.maximum(support, 1)
    variance = other_total[:, -1] / np.maximum(support, 1) - np.square(mean)
    out[f"{prefix}clock_upper"] = np.where(support > 0, upper, np.nan)
    out[f"{prefix}clock_std"] = np.where(support > 1, np.sqrt(np.maximum(variance, 0)), np.nan)
    return pd.DataFrame(out, index=current.index, dtype=np.float32)


def materialize():
    reg = maternal.registration()
    base_refs = reg["pins"]["source"]
    training, evaluation = (pd.read_parquet(E.verified(base_refs[name]), columns=KEYS)
                            for name in ("training", "evaluation"))
    assert (training.race_id.nunique(), evaluation.race_id.nunique()) == (31356, 6249)
    targets = pd.concat([training, evaluation], ignore_index=True)
    assert not targets.duplicated(KEYS).any()
    history = pd.read_parquet(E.verified(reg["canonical_starts"]), columns=
                              KEYS + ["career_starts", "track_type", "distance", "horse_number"])
    assert not history.duplicated(KEYS).any()
    assert len(targets.merge(history[KEYS], on=KEYS, validate="one_to_one")) == len(targets)
    relatives, ukc_files, audit = dated_relatives(history)
    prior_receipt = C.sealed(C.read(UKC_SOURCE), "source_sha")
    assert ukc_files == prior_receipt["ukc_audit"]["ukc_file_sha"]
    clocks = pd.read_parquet(E.verified(reg["clock_labels"]), columns=KEYS + ["clock_target", "reference_last_day"])
    assert clocks.reference_last_day.str[:4].lt(clocks.race_date.str[:4]).all()
    assert np.isfinite(clocks.clock_target).all()
    identity = ["race_date", "horse_id"]
    history, pace_refs = historical_metrics(history.merge(relatives, on=identity, how="left", validate="many_to_one"), clocks)
    current = targets.merge(relatives, on=identity, how="left", sort=False, validate="many_to_one")
    assert current[KEYS].equals(targets[KEYS])
    del relatives, clocks
    sections, coverage = [], {}
    for year, portion in current.groupby(current.race_date.str[:4], sort=True):
        prior = history.loc[history.race_date.lt(f"{year}-01-01")]
        assert prior.empty or prior.race_date.max() < portion.race_date.min()
        form = pd.concat([profiles(portion, prior, role) for role in ROLES], axis=1)
        sections.append(form)
        coverage[year] = {
            "rows": len(portion), "races": portion.race_id.nunique(), "prior_rows": len(prior),
            "last_prior_race_date": prior.race_date.max() if len(prior) else None,
            "nonmissing_profiles": {key: int(count) for key, count in form[PROFILE_COLUMNS].count().items()},
            "known_relatives": {role: int(form[f"pp_{role}_known"].sum()) for role in ROLES},
        }
        print(f"{year}: {len(portion):,} entrants, {coverage[year]['known_relatives']}", flush=True)
    features = pd.concat(sections).sort_index()
    assert features.index.equals(targets.index)
    columns = [*PROFILE_COLUMNS, *SUPPORT_COLUMNS]
    features = targets.join(features[columns])
    assert features[KEYS].equals(targets[KEYS]) and features[columns].dtypes.eq(np.float32).all()

    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    features_path = OUT / "features.parquet"
    proof_path = OUT / "feature-proof.json"
    if features_path.exists() or proof_path.exists():
        raise FileExistsError(f"Feature output already exists: {OUT}")
    with TemporaryDirectory(dir=OUT) as stage:
        staged_path = Path(stage) / features_path.name
        features.to_parquet(staged_path, index=False)
        staged_path.replace(features_path)
    C.write(proof_path, C.seal({
        "code": E.as_ref(Path(__file__).resolve()), "features": E.as_ref(features_path),
        "inputs": {**base_refs, "canonical_starts": reg["canonical_starts"], "clock_labels": reg["clock_labels"],
                   "ukc_source_proof": E.as_ref(UKC_SOURCE), **pace_refs},
        "row_order": "Pinned training followed by pinned evaluation; exact race_id/horse_id/race_date alignment",
        "profile_columns": PROFILE_COLUMNS, "support_columns": SUPPORT_COLUMNS,
        "clock": "Prior-year SED-based standardized clock, higher is faster; same signed scale for all profiles",
        "front_late": "Share in first third of mean opening/corner rank and final 3F rank, respectively",
        "growth": "Third-start minus debut clock; same surface, within 365 days, same recorded relative",
        "clock_distribution": "Share of other offspring with mean standardized clock >= 1 and population SD",
        "chronology": "Only starts from strictly earlier calendar years; growth becomes usable after the third start",
        "pooling": "One vote per distinct other horse and observed metric, subtract all focal horse records; typical priors use 10 pseudo-horses",
        "distance_bins_m": {key: list(bounds) for key, bounds in DISTANCES.items()},
        "ukc": {**audit, "verified_original_files": len(ukc_files), "delivery_before_10am_proven": False,
                "identity": "Same-day dated UKC exact blood number and birth day; NFKC parent name + birth year"},
        "coverage": coverage,
    }, "proof_sha"), immutable=True)
    print(f"Saved {len(features):,} rows and {len(columns)} columns: {features_path}", flush=True)


if __name__ == "__main__":
    materialize()
