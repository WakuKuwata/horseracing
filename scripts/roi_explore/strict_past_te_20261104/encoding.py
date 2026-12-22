"""Research-only day-prefix TE; never use labels from the target calendar day."""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ("jockey_id", "trainer_id")
SMOOTHING = 10.0
FIRST_DAY_PRIOR = 1.0 / 16.0
CONFIG = {
    "policy": "strict_calendar_day_prefix_v1",
    "columns": list(COLUMNS),
    "smoothing": SMOOTHING,
    "prior": "strict-prior-day all model-fit STARTED wins / starts",
    "first_day_prior": FIRST_DAY_PRIOR,
    "missing_category": "prefix global prior; no missing-category accumulator",
    "update": "all tracks and races on a calendar day update only after all encodings",
    "caller_prior": "compatibility argument ignored; full-fit mean is forbidden in training rows",
    "prediction_encoder": "original fit_target_encoder on full model-fit rows, strictly before prediction day",
}


def encode_with_audit(
    df: pd.DataFrame,
    col: str,
    *,
    race_id_col: str,
    race_date_col: str,
    label_col: str,
    prior: float | None = None,
    n_splits: int = 5,
    smoothing: float = SMOOTHING,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return row-aligned TE and explicit prefix evidence; input frame is untouched.

    ``prior`` and ``n_splits`` preserve the existing caller API. Neither participates
    in the candidate formula. Final inference encoders remain a separate original
    training-only fit and are never changed by this function.
    """
    del prior, n_splits
    if col not in COLUMNS or smoothing != SMOOTHING:
        raise ValueError("Only the fixed two columns and smoothing10 are registered")
    required = [race_id_col, race_date_col, label_col, col]
    if len(required) != len(set(required)) or any(name not in df for name in required):
        raise ValueError(
            "Missing or overlapping TE identity/date/label/category columns"
        )
    if df.empty or df[race_id_col].isna().any():
        raise ValueError("Nonempty known race identities required")
    days = pd.to_datetime(df[race_date_col], errors="raise")
    if days.isna().any() or days.dt.tz is not None:
        raise ValueError("Known timezone-free race calendar days required")
    days = days.dt.normalize()
    y = pd.to_numeric(df[label_col], errors="raise")
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError(
            "STARTED binary win labels required, including DNF0/dead-heat winners1"
        )
    work = pd.DataFrame(
        {
            "race_id": df[race_id_col].to_numpy(),
            "day": days.to_numpy(dtype="datetime64[ns]"),
            "category": df[col].astype(object).to_numpy(),
            "y_win": y.to_numpy(dtype=np.int64),
            "row_position": np.arange(len(df), dtype=np.int64),
        }
    )
    if work.groupby("race_id", sort=False, observed=True).day.nunique().ne(1).any():
        raise ValueError("One calendar day per race required")
    daily = work.groupby("day", sort=True).y_win.agg(["sum", "count"])
    daily["wins_before"] = daily["sum"].cumsum().shift(fill_value=0)
    daily["starts_before"] = daily["count"].cumsum().shift(fill_value=0)
    daily["prior_before"] = np.divide(
        daily.wins_before.to_numpy(float),
        daily.starts_before.to_numpy(float),
        out=np.full(len(daily), FIRST_DAY_PRIOR),
        where=daily.starts_before.to_numpy() > 0,
    )
    daily["last_source_day"] = pd.Series(daily.index, index=daily.index).shift()
    audit = work.copy()
    for name in ("wins_before", "starts_before", "prior_before", "last_source_day"):
        audit[f"global_{name}"] = audit.day.map(daily[name])
    category = (
        work.loc[work.category.notna()]
        .groupby(["category", "day"], sort=False, observed=True)
        .y_win.agg(["sum", "count"])
        .reset_index()
        .sort_values("day", kind="stable")
    )
    category["category_wins_before"] = (
        category.groupby("category", sort=False, observed=True)["sum"].cumsum()
        - category["sum"]
    )
    category["category_starts_before"] = (
        category.groupby("category", sort=False, observed=True)["count"].cumsum()
        - category["count"]
    )
    category["category_last_source_day"] = category.groupby(
        "category", sort=False, observed=True
    ).day.shift()
    audit = audit.merge(
        category[
            [
                "category",
                "day",
                "category_wins_before",
                "category_starts_before",
                "category_last_source_day",
            ]
        ],
        on=["category", "day"],
        how="left",
        sort=False,
        validate="many_to_one",
    )
    if not np.array_equal(audit.row_position.to_numpy(), np.arange(len(df))):
        raise ValueError("TE aggregate join changed original row order")
    for column in ("category_wins_before", "category_starts_before"):
        audit[column] = audit[column].fillna(0).astype(np.int64)
    audit["category_missing"] = audit.category.isna()
    prior_values = audit.global_prior_before.to_numpy(float)
    values = (audit.category_wins_before.to_numpy(float) + smoothing * prior_values) / (
        audit.category_starts_before.to_numpy(float) + smoothing
    )
    # Missing or unseen IDs use the prior itself, avoiding (10*prior)/10 rounding.
    fallback = (
        audit.category_missing.to_numpy()
        | audit.category_starts_before.eq(0).to_numpy()
    )
    values[fallback] = prior_values[fallback]
    for last in ("global_last_source_day", "category_last_source_day"):
        if not (audit[last].isna() | audit[last].lt(audit.day)).all():
            raise ValueError("TE evidence includes a target or future day")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid prefix TE value")
    audit["te"] = values
    audit.index = df.index.copy()
    audit.attrs["policy"] = CONFIG
    return pd.Series(values, index=df.index.copy()), audit


def oof_target_encode(
    df,
    col,
    *,
    race_id_col,
    race_date_col,
    label_col,
    prior=None,
    n_splits=5,
    smoothing=SMOOTHING,
):
    """Signature-compatible replacement of the predictor's training-only OOF hook."""
    values, _ = encode_with_audit(
        df,
        col,
        race_id_col=race_id_col,
        race_date_col=race_date_col,
        label_col=label_col,
        prior=prior,
        n_splits=n_splits,
        smoothing=smoothing,
    )
    return values
