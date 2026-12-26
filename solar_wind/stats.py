"""Publication-grade statistical inference, trend detection, and climatology tests.

Implements peer-reviewed non-parametric and autocorrelation-robust estimators:
- Mann-Kendall trend test with exact tie correction
- Hamed & Rao (1998) modified Mann-Kendall variance correction for AR(k) red noise
- Theil-Sen median slope estimator with Gilbert (1987) non-parametric CI
- OLS linear trend with Newey & West (1987) HAC (Bartlett kernel) standard errors
- Pettitt (1979) non-parametric change-point detection
- Bretherton et al. (1999) effective sample size N_eff for autocorrelated correlation tests
- Benjamini & Hochberg (1995) false discovery rate (FDR) adjustment
- WMO 1991-2020 climatology anomalies & standardized indices
- Two-sample / paired comparisons with Hedges' g, Cliff's delta, and Brown-Forsythe Levene test
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from solar_wind.constants import WMO_BASELINE_PERIOD


@dataclass(frozen=True)
class TrendResult:
    """Comprehensive trend-detection result for a single annual or seasonal series."""

    name: str
    n: int
    start_year: int | None
    end_year: int | None
    mann_kendall_s: float
    tau_b: float
    mk_z: float
    mk_p_value: float
    mk_variance_inflation: float
    mk_z_modified: float
    mk_p_value_modified: float
    sens_slope: float
    sens_intercept: float
    sens_ci_low: float
    sens_ci_high: float
    slope_per_decade: float
    ols_slope: float
    ols_intercept: float
    ols_hac_se: float
    ols_hac_p_value: float
    ols_r2: float
    lag1_autocorr: float
    classification: Literal["increasing", "decreasing", "no significant trend"]
    alpha: float


@dataclass(frozen=True)
class ChangePointResult:
    """Result of the Pettitt (1979) non-parametric step change-point test."""

    name: str
    n: int
    change_index: int | None
    change_x: float | int | None
    statistic_kt: float
    p_value: float
    significant: bool
    pre_mean: float
    post_mean: float
    shift: float


@dataclass(frozen=True)
class CorrelationReport:
    """Cross-parameter correlation matrix accompanied by exact inference and FDR adjustment."""

    method: Literal["pearson", "spearman", "kendall"]
    deseasonalized: bool
    adjust_autocorr: bool
    corr: pd.DataFrame
    p_values: pd.DataFrame
    q_values_fdr: pd.DataFrame
    n_pairs: pd.DataFrame
    n_eff: pd.DataFrame


@dataclass(frozen=True)
class GroupComparisonResult:
    """Statistical comparison between two climate samples (paired on overlap or independent)."""

    n_a: int
    n_b: int
    paired: bool
    mean_a: float
    mean_b: float
    median_a: float
    median_b: float
    mean_diff: float
    pct_diff: float
    ci_low: float
    ci_high: float
    t_stat: float
    t_p_value: float
    nonparam_stat: float
    nonparam_p_value: float
    nonparam_test: str
    levene_stat: float
    levene_p_value: float
    hedges_g: float
    cliffs_delta: float


def _lag1_acf(x: np.ndarray) -> float:
    n = len(x)
    if n < 4:
        return 0.0
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(xc[:-1], xc[1:]) / denom)


def _mk_s_and_tie_var(y: np.ndarray) -> tuple[float, float]:
    """Compute Mann-Kendall S statistic and exact tie-adjusted null variance."""
    n = len(y)
    # Vectorized sign matrix via upper triangle chunks for memory efficiency.
    s = 0.0
    for i in range(n - 1):
        diff = y[i + 1 :] - y[i]
        s += float(np.sum(np.sign(diff)))

    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    _, counts = np.unique(y, return_counts=True)
    ties = counts[counts > 1]
    if len(ties) > 0:
        var_s -= float(np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18.0
    return s, max(var_s, 0.0)


def sens_slope(
    y: Sequence[float] | np.ndarray | pd.Series,
    x: Sequence[float] | np.ndarray | pd.Series | None = None,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Theil-Sen median slope estimator with Gilbert (1987) non-parametric CI.

    Returns ``(slope, intercept, ci_low, ci_high)``.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.arange(len(y_arr), dtype=float) if x is None else np.asarray(x, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(x_arr)
    y_arr = y_arr[valid]
    x_arr = x_arr[valid]
    n = len(y_arr)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")

    slopes: list[float] = []
    for i in range(n - 1):
        dx = x_arr[i + 1 :] - x_arr[i]
        dy = y_arr[i + 1 :] - y_arr[i]
        nonzero = dx != 0.0
        if np.any(nonzero):
            slopes.extend((dy[nonzero] / dx[nonzero]).tolist())

    if not slopes:
        return 0.0, float(np.median(y_arr)), 0.0, 0.0

    slopes_arr = np.sort(np.asarray(slopes, dtype=float))
    slope = float(np.median(slopes_arr))
    intercept = float(np.median(y_arr - slope * x_arr))

    m = len(slopes_arr)
    _, var_s = _mk_s_and_tie_var(y_arr)
    if var_s <= 0.0 or m < 3:
        return slope, intercept, slope, slope

    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    c_alpha = z_crit * np.sqrt(var_s)
    m1 = int(np.clip(np.floor((m - c_alpha) / 2.0), 0, m - 1))
    m2 = int(np.clip(np.ceil((m + c_alpha) / 2.0), 0, m - 1))
    return slope, intercept, float(slopes_arr[m1]), float(slopes_arr[m2])


def _hamed_rao_variance_inflation(y: np.ndarray, x: np.ndarray, slope: float) -> float:
    """Compute Hamed & Rao (1998) variance inflation factor ``n / n_s*`` on detrended ranks."""
    n = len(y)
    if n < 10:
        return 1.0
    detrended = y - slope * x
    ranks = scipy_stats.rankdata(detrended)
    rc = ranks - np.mean(ranks)
    denom = float(np.dot(rc, rc))
    if denom <= 0.0:
        return 1.0

    crit = float(scipy_stats.norm.ppf(0.975)) / np.sqrt(n)
    max_lag = min(n - 2, max(1, int(np.floor(n / 4))))
    corr_sum = 0.0
    for k in range(1, max_lag + 1):
        rho_k = float(np.dot(rc[:-k], rc[k:]) / denom)
        if abs(rho_k) > crit:
            corr_sum += (n - k) * (n - k - 1) * (n - k - 2) * rho_k

    factor = 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * corr_sum
    # Guard against extreme negative adjustment collapsing variance.
    return float(max(factor, 0.25))


def mann_kendall_test(
    y: Sequence[float] | np.ndarray | pd.Series,
    x: Sequence[float] | np.ndarray | pd.Series | None = None,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Run classic and Hamed & Rao (1998) autocorrelation-corrected Mann-Kendall tests."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.arange(len(y_arr), dtype=float) if x is None else np.asarray(x, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(x_arr)
    order = np.argsort(x_arr[valid])
    y_arr = y_arr[valid][order]
    x_arr = x_arr[valid][order]
    n = len(y_arr)

    if n < 4:
        return {
            "n": float(n),
            "S": 0.0,
            "tau_b": float("nan"),
            "z": 0.0,
            "p_value": 1.0,
            "variance_inflation": 1.0,
            "z_modified": 0.0,
            "p_value_modified": 1.0,
        }

    s, var_s = _mk_s_and_tie_var(y_arr)
    tau_res = scipy_stats.kendalltau(x_arr, y_arr)
    tau_b = float(tau_res.statistic) if np.isfinite(tau_res.statistic) else 0.0

    if var_s <= 0.0:
        return {
            "n": float(n),
            "S": s,
            "tau_b": tau_b,
            "z": 0.0,
            "p_value": 1.0,
            "variance_inflation": 1.0,
            "z_modified": 0.0,
            "p_value_modified": 1.0,
        }

    if s > 0:
        z = (s - 1.0) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1.0) / np.sqrt(var_s)
    else:
        z = 0.0
    p_value = float(2.0 * scipy_stats.norm.sf(abs(z)))

    slope, _, _, _ = sens_slope(y_arr, x_arr, alpha=alpha)
    vif = _hamed_rao_variance_inflation(y_arr, x_arr, slope if np.isfinite(slope) else 0.0)
    var_mod = var_s * vif
    if s > 0:
        z_mod = (s - 1.0) / np.sqrt(var_mod)
    elif s < 0:
        z_mod = (s + 1.0) / np.sqrt(var_mod)
    else:
        z_mod = 0.0
    p_mod = float(2.0 * scipy_stats.norm.sf(abs(z_mod)))

    return {
        "n": float(n),
        "S": float(s),
        "tau_b": tau_b,
        "z": float(z),
        "p_value": p_value,
        "variance_inflation": float(vif),
        "z_modified": float(z_mod),
        "p_value_modified": p_mod,
    }


def ols_hac_trend(
    y: Sequence[float] | np.ndarray | pd.Series,
    x: Sequence[float] | np.ndarray | pd.Series | None = None,
    maxlags: int | None = None,
) -> dict[str, float]:
    """OLS linear trend with Newey & West (1987) Bartlett-kernel HAC standard errors."""
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.arange(len(y_arr), dtype=float) if x is None else np.asarray(x, dtype=float)
    valid = np.isfinite(y_arr) & np.isfinite(x_arr)
    order = np.argsort(x_arr[valid])
    y_arr = y_arr[valid][order]
    x_arr = x_arr[valid][order]
    n = len(y_arr)

    if n < 3:
        return {"slope": float("nan"), "intercept": float("nan"), "hac_se": float("nan"), "t_stat": float("nan"), "p_value": 1.0, "r2": float("nan")}

    # Center x for numerical stability (e.g., years 1981..2022).
    x_mean = float(np.mean(x_arr))
    xc = x_arr - x_mean
    X = np.column_stack([np.ones(n), xc])
    xtx = X.T @ X
    if np.linalg.cond(xtx) > 1e12:
        return {"slope": 0.0, "intercept": float(np.mean(y_arr)), "hac_se": float("nan"), "t_stat": 0.0, "p_value": 1.0, "r2": 0.0}

    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ (X.T @ y_arr)
    resid = y_arr - X @ beta
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0.0 else 0.0

    lags = maxlags if maxlags is not None else max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lags = min(lags, n - 2)

    scores = X * resid[:, None]
    omega = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        omega += weight * (gamma + gamma.T)

    cov = xtx_inv @ omega @ xtx_inv
    hac_se = float(np.sqrt(max(cov[1, 1], 0.0)))
    slope = float(beta[1])
    intercept = float(beta[0] - slope * x_mean)
    t_stat = slope / hac_se if hac_se > 0.0 else 0.0
    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n - 2)) if hac_se > 0.0 else 1.0

    return {
        "slope": slope,
        "intercept": intercept,
        "hac_se": hac_se,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "r2": float(max(0.0, min(1.0, r2))),
    }


def analyze_series_trend(
    series: pd.Series,
    *,
    name: str = "",
    alpha: float = 0.05,
) -> TrendResult:
    """Run complete parametric (OLS-HAC) and non-parametric (MK/HR + Sen) trend suite."""
    clean = series.dropna()
    label = name or str(series.name or "series")

    if isinstance(clean.index, pd.DatetimeIndex):
        x = clean.index.year.to_numpy(dtype=float) + (clean.index.month.to_numpy(dtype=float) - 1.0) / 12.0
        start_yr: int | None = int(clean.index.year.min()) if not clean.empty else None
        end_yr: int | None = int(clean.index.year.max()) if not clean.empty else None
    else:
        x = np.asarray(clean.index, dtype=float)
        start_yr = int(np.min(x)) if len(x) else None
        end_yr = int(np.max(x)) if len(x) else None

    y = clean.to_numpy(dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    mk = mann_kendall_test(y, x, alpha=alpha)
    slope, intercept, ci_lo, ci_hi = sens_slope(y, x, alpha=alpha)
    ols = ols_hac_trend(y, x)
    lag1 = _lag1_acf(y - (slope * x + intercept)) if len(y) >= 4 and np.isfinite(slope) else 0.0

    if mk["p_value_modified"] < alpha and np.isfinite(slope):
        if slope > 0:
            cls: Literal["increasing", "decreasing", "no significant trend"] = "increasing"
        elif slope < 0:
            cls = "decreasing"
        else:
            cls = "no significant trend"
    else:
        cls = "no significant trend"

    return TrendResult(
        name=label,
        n=len(y),
        start_year=start_yr,
        end_year=end_yr,
        mann_kendall_s=mk["S"],
        tau_b=mk["tau_b"],
        mk_z=mk["z"],
        mk_p_value=mk["p_value"],
        mk_variance_inflation=mk["variance_inflation"],
        mk_z_modified=mk["z_modified"],
        mk_p_value_modified=mk["p_value_modified"],
        sens_slope=slope,
        sens_intercept=intercept,
        sens_ci_low=ci_lo,
        sens_ci_high=ci_hi,
        slope_per_decade=slope * 10.0 if np.isfinite(slope) else float("nan"),
        ols_slope=ols["slope"],
        ols_intercept=ols["intercept"],
        ols_hac_se=ols["hac_se"],
        ols_hac_p_value=ols["p_value"],
        ols_r2=ols["r2"],
        lag1_autocorr=lag1,
        classification=cls,
        alpha=alpha,
    )


def pettitt_test(
    y: Sequence[float] | np.ndarray | pd.Series,
    x: Sequence[float] | np.ndarray | pd.Series | None = None,
    *,
    name: str = "",
    alpha: float = 0.05,
) -> ChangePointResult:
    """Pettitt (1979) non-parametric single step change-point test."""
    if isinstance(y, pd.Series) and x is None:
        clean = y.dropna()
        y_arr = clean.to_numpy(dtype=float)
        x_arr = (
            clean.index.year.to_numpy(dtype=int)
            if isinstance(clean.index, pd.DatetimeIndex)
            else clean.index.to_numpy()
        )
        label = name or str(y.name or "series")
    else:
        y_arr = np.asarray(y, dtype=float)
        x_arr = np.arange(len(y_arr)) if x is None else np.asarray(x)
        valid = np.isfinite(y_arr)
        y_arr = y_arr[valid]
        x_arr = x_arr[valid]
        label = name or "series"

    n = len(y_arr)
    if n < 6:
        mean_val = float(np.mean(y_arr)) if n else float("nan")
        return ChangePointResult(label, n, None, None, 0.0, 1.0, False, mean_val, mean_val, 0.0)

    # U_{t, T} = sum_{i=1..t} sum_{j=t+1..T} sgn(y_i - y_j)
    ranks = scipy_stats.rankdata(y_arr)
    t_vals = np.arange(1, n + 1, dtype=float)
    w = np.cumsum(ranks)
    u = 2.0 * w - t_vals * (n + 1.0)
    abs_u = np.abs(u[:-1])  # candidate split after index k (0..n-2)
    k = int(np.argmax(abs_u))
    kt = float(abs_u[k])
    p_val = float(min(1.0, 2.0 * np.exp(-6.0 * kt**2 / (n**3 + n**2))))

    pre = float(np.mean(y_arr[: k + 1]))
    post = float(np.mean(y_arr[k + 1 :]))
    change_x_raw = x_arr[k]
    change_x = int(change_x_raw) if isinstance(change_x_raw, (int, np.integer)) else float(change_x_raw)
    return ChangePointResult(
        name=label,
        n=n,
        change_index=k,
        change_x=change_x,
        statistic_kt=kt,
        p_value=p_val,
        significant=p_val < alpha,
        pre_mean=pre,
        post_mean=post,
        shift=post - pre,
    )


def deseasonalize_monthly(
    wide_df: pd.DataFrame,
    baseline_period: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Subtract calendar-month climatology from a wide ``DatetimeIndex`` DataFrame."""
    if not isinstance(wide_df.index, pd.DatetimeIndex):
        raise ValueError("wide_df must have a DatetimeIndex.")
    out = pd.DataFrame(index=wide_df.index, columns=wide_df.columns, dtype=float)
    if baseline_period is not None:
        start_y, end_y = baseline_period
        base_mask = (wide_df.index.year >= start_y) & (wide_df.index.year <= end_y)
        base_df = wide_df.loc[base_mask]
    else:
        base_df = wide_df

    for col in wide_df.columns:
        ref = base_df[col] if base_df[col].count() >= 24 else wide_df[col]
        month_means = ref.groupby(ref.index.month).mean()
        out[col] = wide_df[col] - wide_df.index.month.map(month_means)
    return out


def compute_wmo_anomalies(
    annual_series: pd.Series,
    baseline_period: tuple[int, int] = WMO_BASELINE_PERIOD,
) -> pd.DataFrame:
    """Compute anomalies and standardized z-anomalies relative to a climate normal period."""
    clean = annual_series.dropna().sort_index()
    years = (
        clean.index.year.to_numpy(dtype=int)
        if isinstance(clean.index, pd.DatetimeIndex)
        else clean.index.to_numpy(dtype=int)
    )
    start_y, end_y = baseline_period
    base_mask = (years >= start_y) & (years <= end_y)
    used_period = f"{start_y}-{end_y}"
    if int(np.sum(base_mask)) < 10:
        base_vals = clean.to_numpy(dtype=float)
        used_period = f"{int(years.min())}-{int(years.max())} (fallback)"
    else:
        base_vals = clean.to_numpy(dtype=float)[base_mask]

    ref_mean = float(np.mean(base_vals))
    ref_std = float(np.std(base_vals, ddof=1)) if len(base_vals) > 1 else float("nan")
    vals = clean.to_numpy(dtype=float)
    anom = vals - ref_mean
    z_anom = anom / ref_std if np.isfinite(ref_std) and ref_std > 0 else np.full_like(vals, np.nan)

    return pd.DataFrame(
        {
            "Year": years,
            "Value": vals,
            "Anomaly": anom,
            "Z_Anomaly": z_anom,
            "Baseline_Mean": ref_mean,
            "Baseline_Period": used_period,
        }
    )


def effective_sample_size(x: np.ndarray, y: np.ndarray) -> float:
    """Bretherton et al. (1999) effective sample size accounting for lag-1 autocorrelation."""
    n = len(x)
    if n < 5:
        return float(n)
    r1x = _lag1_acf(x)
    r1y = _lag1_acf(y)
    prod = np.clip(r1x * r1y, -0.95, 0.95)
    n_eff = n * (1.0 - prod) / (1.0 + prod)
    return float(np.clip(n_eff, 3.0, float(n)))


def benjamini_hochberg_fdr(p_values: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg (1995) FDR adjustment to a 1-D array of p-values."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    m = len(valid_idx)
    if m == 0:
        return q
    pv = p[valid_idx]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m, dtype=float)
    adj[-1] = min(1.0, ranked[-1])
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i + 1], ranked[i] * m / (i + 1))
    q[valid_idx[order]] = np.clip(adj, 0.0, 1.0)
    return q


def correlation_matrix_with_inference(
    wide_df: pd.DataFrame,
    *,
    method: Literal["pearson", "spearman", "kendall"] = "pearson",
    deseasonalize: bool = False,
    adjust_autocorr: bool = True,
) -> CorrelationReport:
    """Compute correlation matrix with exact p-values, ``N_eff``, and BH-FDR q-values."""
    data = deseasonalize_monthly(wide_df) if deseasonalize else wide_df.copy()
    cols = list(data.columns)
    k = len(cols)
    corr_m = np.eye(k, dtype=float)
    p_m = np.zeros((k, k), dtype=float)
    n_m = np.zeros((k, k), dtype=float)
    neff_m = np.zeros((k, k), dtype=float)

    for i in range(k):
        n_m[i, i] = float(data[cols[i]].count())
        neff_m[i, i] = n_m[i, i]
        for j in range(i + 1, k):
            pair = data[[cols[i], cols[j]]].dropna()
            n_ij = len(pair)
            n_m[i, j] = n_m[j, i] = float(n_ij)
            if n_ij < 4:
                corr_m[i, j] = corr_m[j, i] = np.nan
                p_m[i, j] = p_m[j, i] = np.nan
                neff_m[i, j] = neff_m[j, i] = float(n_ij)
                continue

            x = pair.iloc[:, 0].to_numpy(dtype=float)
            y = pair.iloc[:, 1].to_numpy(dtype=float)
            n_eff = effective_sample_size(x, y) if adjust_autocorr else float(n_ij)
            neff_m[i, j] = neff_m[j, i] = n_eff

            if method == "pearson":
                r = float(scipy_stats.pearsonr(x, y).statistic)
                if abs(r) >= 1.0 - 1e-12:
                    p_val = 0.0
                else:
                    df_eff = max(n_eff - 2.0, 1.0)
                    t_stat = r * np.sqrt(df_eff / max(1.0 - r * r, 1e-15))
                    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df_eff))
            elif method == "spearman":
                r = float(scipy_stats.spearmanr(x, y).statistic)
                if abs(r) >= 1.0 - 1e-12:
                    p_val = 0.0
                else:
                    df_eff = max(n_eff - 2.0, 1.0)
                    t_stat = r * np.sqrt(df_eff / max(1.0 - r * r, 1e-15))
                    p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df_eff))
            elif method == "kendall":
                kt_res = scipy_stats.kendalltau(x, y)
                r = float(kt_res.statistic)
                p_val = float(kt_res.pvalue)
            else:
                raise ValueError("method must be 'pearson', 'spearman', or 'kendall'.")

            corr_m[i, j] = corr_m[j, i] = r
            p_m[i, j] = p_m[j, i] = p_val

    # FDR across unique upper-triangular pairs.
    iu = np.triu_indices(k, k=1)
    q_upper = benjamini_hochberg_fdr(p_m[iu])
    q_m = np.zeros((k, k), dtype=float)
    q_m[iu] = q_upper
    q_m[(iu[1], iu[0])] = q_upper

    return CorrelationReport(
        method=method,
        deseasonalized=deseasonalize,
        adjust_autocorr=adjust_autocorr,
        corr=pd.DataFrame(corr_m, index=cols, columns=cols),
        p_values=pd.DataFrame(p_m, index=cols, columns=cols),
        q_values_fdr=pd.DataFrame(q_m, index=cols, columns=cols),
        n_pairs=pd.DataFrame(n_m, index=cols, columns=cols),
        n_eff=pd.DataFrame(neff_m, index=cols, columns=cols),
    )


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Cliff's delta dominance statistic in ``[-1, 1]``."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    greater = 0
    less = 0
    for val in a:
        greater += int(np.sum(val > b))
        less += int(np.sum(val < b))
    return float((greater - less) / (len(a) * len(b)))


def compare_two_samples(
    a: Sequence[float] | np.ndarray | pd.Series,
    b: Sequence[float] | np.ndarray | pd.Series,
    *,
    paired: bool = False,
    alpha: float = 0.05,
) -> GroupComparisonResult:
    """Compare two samples with parametric, non-parametric, variance, and effect-size tests."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)

    if paired:
        if len(a_arr) != len(b_arr):
            raise ValueError("Paired comparison requires equal-length arrays.")
        mask = np.isfinite(a_arr) & np.isfinite(b_arr)
        a_arr = a_arr[mask]
        b_arr = b_arr[mask]
    else:
        a_arr = a_arr[np.isfinite(a_arr)]
        b_arr = b_arr[np.isfinite(b_arr)]

    n_a, n_b = len(a_arr), len(b_arr)
    if n_a < 2 or n_b < 2:
        raise ValueError("Need at least 2 finite observations per sample.")

    mean_a, mean_b = float(np.mean(a_arr)), float(np.mean(b_arr))
    med_a, med_b = float(np.median(a_arr)), float(np.median(b_arr))
    mean_diff = mean_a - mean_b
    pct_diff = (mean_diff / abs(mean_b) * 100.0) if abs(mean_b) > 1e-12 else float("nan")

    if paired:
        diff = a_arr - b_arr
        d_std = float(np.std(diff, ddof=1))
        if d_std == 0.0:
            t_stat, t_p = 0.0, 1.0
            ci_lo = ci_hi = mean_diff
            np_stat, np_p = 0.0, 1.0
        else:
            t_res = scipy_stats.ttest_rel(a_arr, b_arr)
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
            se = d_std / np.sqrt(n_a)
            t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=n_a - 1))
            ci_lo, ci_hi = mean_diff - t_crit * se, mean_diff + t_crit * se
            try:
                w_res = scipy_stats.wilcoxon(diff)
                np_stat, np_p = float(w_res.statistic), float(w_res.pvalue)
            except ValueError:
                np_stat, np_p = 0.0, 1.0
        np_name = "wilcoxon_signed_rank"
        # Paired Hedges' g_z
        j_corr = 1.0 - 3.0 / max(4.0 * (n_a - 1.0) - 1.0, 1.0)
        hedges_g = (mean_diff / d_std) * j_corr if d_std > 0.0 else 0.0
    else:
        t_res = scipy_stats.ttest_ind(a_arr, b_arr, equal_var=False)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
        va = float(np.var(a_arr, ddof=1))
        vb = float(np.var(b_arr, ddof=1))
        se = np.sqrt(va / n_a + vb / n_b)
        if se > 0.0:
            df_w = (va / n_a + vb / n_b) ** 2 / (
                (va / n_a) ** 2 / max(n_a - 1, 1) + (vb / n_b) ** 2 / max(n_b - 1, 1)
            )
            t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=df_w))
            ci_lo, ci_hi = mean_diff - t_crit * se, mean_diff + t_crit * se
        else:
            ci_lo = ci_hi = mean_diff
        mw_res = scipy_stats.mannwhitneyu(a_arr, b_arr, alternative="two-sided")
        np_stat, np_p = float(mw_res.statistic), float(mw_res.pvalue)
        np_name = "mann_whitney_u"
        s_pooled = np.sqrt(((n_a - 1) * va + (n_b - 1) * vb) / max(n_a + n_b - 2, 1))
        j_corr = 1.0 - 3.0 / max(4.0 * (n_a + n_b - 2.0) - 1.0, 1.0)
        hedges_g = (mean_diff / s_pooled) * j_corr if s_pooled > 0.0 else 0.0

    lev_res = scipy_stats.levene(a_arr, b_arr, center="median")
    lev_stat = float(lev_res.statistic) if np.isfinite(lev_res.statistic) else 0.0
    lev_p = float(lev_res.pvalue) if np.isfinite(lev_res.pvalue) else 1.0

    return GroupComparisonResult(
        n_a=n_a,
        n_b=n_b,
        paired=paired,
        mean_a=mean_a,
        mean_b=mean_b,
        median_a=med_a,
        median_b=med_b,
        mean_diff=mean_diff,
        pct_diff=pct_diff,
        ci_low=ci_lo,
        ci_high=ci_hi,
        t_stat=t_stat,
        t_p_value=t_p,
        nonparam_stat=np_stat,
        nonparam_p_value=np_p,
        nonparam_test=np_name,
        levene_stat=lev_stat,
        levene_p_value=lev_p,
        hedges_g=float(hedges_g),
        cliffs_delta=_cliffs_delta(a_arr, b_arr),
    )
