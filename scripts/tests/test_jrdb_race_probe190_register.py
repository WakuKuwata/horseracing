"""190 source/population and saved-parent boundaries; no real fitting or registration."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.jrdb_race_probe190 import register as G


def population():
    parent = pd.DataFrame(
        {f"original_{i}": [float(i), float(i + 1)] for i in range(172)}
    )
    rows = pd.concat(
        [parent, pd.DataFrame({c: [0.0, 1.0] for c in G.features.R_NUM})], axis=1
    )
    return rows, parent


@pytest.mark.parametrize("change", ["cell", "order", "drop", "additional"])
def test_existing172_cells_order_and_additionalR_schema_are_strict(change):
    rows, parent = population()
    if change == "cell":
        rows.iloc[0, 0] += 1
    elif change == "order":
        rows = rows[list(rows)[::-1]]
    elif change == "drop":
        rows = rows.drop(columns=[G.features.R_NUM[0]])
    else:
        rows["unregistered_signal"] = 0
    with pytest.raises(G.runner.ProbeRefused, match="EXISTING_CELLS_CHANGED"):
        G.validate_population(rows, parent)


def test_unchanged_small_population_still_refuses_actual_population_drift(monkeypatch):
    rows, parent = population()
    monkeypatch.setattr(G, "_eligible", lambda f: f.copy())
    with pytest.raises(G.runner.ProbeRefused, match="POPULATION_CHANGED"):
        G.validate_population(rows, parent)


def test_eligibility_membership_preserved_even_when_original_cells_unchanged(
    monkeypatch,
):
    rows, parent = population()
    monkeypatch.setattr(
        G,
        "_eligible",
        lambda f: f.iloc[1:].copy() if len(f.columns) > 172 else f.copy(),
    )
    with pytest.raises(G.runner.ProbeRefused, match="EXISTING_CELLS_CHANGED"):
        G.validate_population(rows, parent)


def test_only_saved30_native_parent_receipts_are_referenced(tmp_path):
    registration = tmp_path / "old-reg.json"
    registration.write_text("{}")
    old = {"artifact_root": str(tmp_path), "registration_sha": "saved-parent"}
    calls = []

    def job_id(job):
        return f"{job['arm']}/year={job['year']}/seed={job['seed']}"

    def completed(reg, job, *, replay):
        calls.append((job, replay))
        path = tmp_path / f"completed/{job_id(job)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        return {"receipt_sha": "saved"}

    module = SimpleNamespace(
        validate_registration=lambda _: old, completed_job=completed, job_id=job_id
    )
    _, refs = G.parent_references(registration, module, ["C112"])
    assert len(refs["receipts"]) == len(calls) == 30
    assert all(job["arm"] == "C112" and replay is False for job, replay in calls)
    assert {job["year"] for job, _ in calls} == set(range(2021, 2027))
    assert all(
        Path(tmp_path / f"completed/{key}.json").is_file() for key in refs["receipts"]
    )


def test_no186_model_or189_text_parent_context():
    assert set(G.PARENT_SHAS) == {"native112", "P128", "promotion_lineage186"}
    assert not hasattr(G, "R186")
    assert not any("189" in str(p) for p in (G.features.__file__, G.runner.__file__))
