"""Population Stability Index and a drift report. You write this file."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean_numeric(values) -> np.ndarray:
    """Convert numeric input to a 1-D float array with NaNs removed."""
    arr = np.asarray(values).ravel()
    if arr.dtype == object:
        arr = arr[~pd.isna(arr)].astype(float)
    else:
        arr = arr.astype(float, copy=False)
        arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("Input must contain at least one non-NaN numeric value")
    return arr


def _clean_categorical(values) -> pd.Series:
    """Convert categorical input to a string Series with missing values removed."""
    if isinstance(values, (pd.Series, pd.Index)):
        series = pd.Series(values)
    elif isinstance(values, np.ndarray):
        series = pd.Series(values.ravel())
    else:
        series = pd.Series(list(values))
    series = series.dropna().astype(str)
    if series.empty:
        raise ValueError("Input must contain at least one non-missing value")
    return series


def _psi_from_proportions(r: np.ndarray, c: np.ndarray, eps: float) -> float:
    """Floor reference and current bin proportions at eps and return PSI."""
    r_floored = np.maximum(r, eps)
    c_floored = np.maximum(c, eps)
    return float(np.sum((c_floored - r_floored) * np.log(c_floored / r_floored)))


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Drop NaNs from both; `ValueError` if either is then empty. Interior bin edges are
    `np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])`; a value's bin is
    `np.searchsorted(edges, x, side="right")`. Compute the proportion of each side in each bin,
    floor each proportion at `eps`, then return `sum((c - r) * ln(c / r))` over the bins.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    ref = _clean_numeric(reference)
    cur = _clean_numeric(current)

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    n_actual_bins = len(edges) + 1

    ref_bins = np.searchsorted(edges, ref, side="right")
    cur_bins = np.searchsorted(edges, cur, side="right")

    r = np.bincount(ref_bins, minlength=n_actual_bins) / ref.size
    c = np.bincount(cur_bins, minlength=n_actual_bins) / cur.size
    return _psi_from_proportions(r, c, eps)


def categorical_psi(reference, current, eps: float = 1e-4) -> float:
    """PSI for a categorical column.

    Drop missing values, compare as strings. Categories are the union of both sides (so a
    category that is new in `current` still counts). Same flooring and formula as `psi`.
    """
    ref_s = _clean_categorical(reference)
    cur_s = _clean_categorical(current)

    ref_props = ref_s.value_counts(normalize=True)
    cur_props = cur_s.value_counts(normalize=True)
    categories = sorted(set(ref_props.index) | set(cur_props.index))

    r = np.array([ref_props.get(cat, 0.0) for cat in categories], dtype=float)
    c = np.array([cur_props.get(cat, 0.0) for cat in categories], dtype=float)
    return _psi_from_proportions(r, c, eps)


def drift_report(
    ref_df,
    cur_df,
    numeric: list[str],
    categorical: list[str],
    threshold: float = 0.2,
) -> dict:
    """Drift report over the given numeric and categorical columns.

    Returns `{"columns": {col: {"psi", "missing_rate_ref", "missing_rate_cur", "drifted"}},
    "drifted_columns": [...]}`. `drifted` is true when `psi >= threshold` or the column's
    missing rate changed by 0.1 or more (absolute). `drifted_columns` is sorted.
    """
    if len(ref_df) == 0 or len(cur_df) == 0:
        raise ValueError("Reference and current DataFrames must not be empty")

    columns: dict[str, dict] = {}
    drifted_columns: list[str] = []

    column_specs = [(col, psi) for col in numeric] + [
        (col, categorical_psi) for col in categorical
    ]
    for col, psi_fn in column_specs:
        ref_col = ref_df[col]
        cur_col = cur_df[col]
        col_psi = psi_fn(ref_col, cur_col)
        miss_ref = float(ref_col.isna().mean())
        miss_cur = float(cur_col.isna().mean())
        is_drifted = bool(col_psi >= threshold or abs(miss_cur - miss_ref) >= 0.1 - 1e-12)
        columns[col] = {
            "psi": col_psi,
            "missing_rate_ref": miss_ref,
            "missing_rate_cur": miss_cur,
            "drifted": is_drifted,
        }
        if is_drifted:
            drifted_columns.append(col)

    drifted_columns.sort()
    return {"columns": columns, "drifted_columns": drifted_columns}
