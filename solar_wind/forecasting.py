"""Research-grade time-series forecasting, model tournament, CV, and calibration.

Design principles:
- **Zero hard dependency on scikit-learn or statsmodels**: pure NumPy/SciPy implementations
  of Naive, SeasonalNaive, Climatology, Drift, Damped Holt / Holt-Winters ETS,
  AICc-selected Harmonic+Trend+AR(p), CSS/MLE ARIMA (with companion-matrix stability checks),
  and Conformal-calibrated Ensembles.
- **Optional statsmodels backend**: automatically available via ``backend='statsmodels'``
  when ``statsmodels`` is installed (``pip install -e ".[stats]"``).
- **Strict anti-leakage evaluation**: expanding-window rolling-origin CV where every
  parameter, scaler, climatology, and conformal quantile is fit solely on ``t <= origin``.
- **Proper scoring rules & calibration**: RMSE, MAE, ME bias, MASE (Hyndman & Koehler 2006),
  Skill Score vs Naive & Climatology, Harvey-Leybourne-Newbold (1997) Diebold-Mariano test,
  exact Gaussian CRPS, Winkler score, PICP, PINAW, Ljung-Box, Jarque-Bera, and Shapiro-Wilk.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as scipy_stats

from solar_wind.constants import (
    DEFAULT_ARIMA_ORDER,
    DEFAULT_FORECAST_YEARS,
    DEFAULT_SARIMA_ORDER,
    DEFAULT_SARIMA_SEASONAL_ORDER,
)
from solar_wind.io import to_monthly_wide

logger = logging.getLogger(__name__)


def _has_statsmodels() -> bool:
    try:
        import statsmodels.tsa.arima.model  # noqa: F401
        import statsmodels.tsa.statespace.sarimax  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class ResidualDiagnostics:
    """In-sample or CV residual diagnostic tests (whiteness, normality, bias, spread)."""

    n: int
    mean_bias: float
    std: float
    skewness: float
    excess_kurtosis: float
    lag1_acf: float
    ljung_box_stat: float
    ljung_box_lags: int
    ljung_box_p_value: float
    jarque_bera_stat: float
    jarque_bera_p_value: float
    shapiro_p_value: float | None
    white_noise_pass: bool
    normality_pass: bool


@dataclass(frozen=True)
class ForecastResult:
    """Structured result shared by ARIMA, SARIMA, ETS, HarmonicAR, and Ensemble forecasters."""

    model_name: str
    parameter: str
    city: str
    frequency: Literal["annual", "monthly"]
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int] | None
    history: pd.Series
    forecast_df: pd.DataFrame
    holdout_df: pd.DataFrame | None
    rmse: float | None
    mae: float | None
    converged: bool
    aic: float
    alpha: float = 0.05
    mase: float | None = None
    skill_vs_naive: float | None = None
    skill_vs_climatology: float | None = None
    picp: float | None = None
    pinaw: float | None = None
    winkler_score: float | None = None
    crps: float | None = None
    diagnostics: ResidualDiagnostics | None = None
    engine: str = "scipy"
    imputed_dates: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BenchmarkSummary:
    """Multi-origin expanding-window CV leaderboard comparing competing forecasting models."""

    city: str
    parameter: str
    frequency: Literal["annual", "monthly"]
    horizon: int
    n_origins: int
    alpha: float
    leaderboard: pd.DataFrame
    best_model: str
    best_forecast: ForecastResult
    cv_predictions: pd.DataFrame
    dm_tests_vs_best: pd.DataFrame


# ---------------------------------------------------------------------------
# Scoring rules & statistical checks (pure NumPy / SciPy)
# ---------------------------------------------------------------------------


def _rmse(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def _mae(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - pred)))


def _mase(train: np.ndarray, actual: np.ndarray, pred: np.ndarray, m: int = 1) -> float:
    if len(train) <= m:
        return float("nan")
    scale = float(np.mean(np.abs(train[m:] - train[:-m])))
    if scale <= 1e-12:
        return float("nan")
    return float(np.mean(np.abs(actual - pred)) / scale)


def _skill_score(model_mse: float, ref_mse: float) -> float:
    if ref_mse <= 1e-12:
        return 0.0
    return float(1.0 - model_mse / ref_mse)


def _gaussian_crps(actual: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Exact closed-form Gaussian CRPS (Gneiting et al. 2005)."""
    sig = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    z = (actual - mu) / sig
    crps = sig * (
        z * (2.0 * scipy_stats.norm.cdf(z) - 1.0)
        + 2.0 * scipy_stats.norm.pdf(z)
        - 1.0 / math.sqrt(math.pi)
    )
    return float(np.mean(crps))


def _interval_metrics(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    series_range: float,
) -> tuple[float, float, float]:
    """Return ``(PICP, PINAW, Winkler_Score)``."""
    covered = (actual >= lower) & (actual <= upper)
    picp = float(np.mean(covered))
    width = np.maximum(upper - lower, 0.0)
    pinaw = float(np.mean(width) / max(series_range, 1e-9))
    below = np.maximum(lower - actual, 0.0)
    above = np.maximum(actual - upper, 0.0)
    winkler = float(np.mean(width + (2.0 / alpha) * (below + above)))
    return picp, pinaw, winkler


def diebold_mariano_test(
    actual: Sequence[float] | np.ndarray,
    pred_a: Sequence[float] | np.ndarray,
    pred_b: Sequence[float] | np.ndarray,
    *,
    horizon: int = 1,
    loss: Literal["se", "ae"] = "se",
) -> tuple[float, float]:
    """Diebold-Mariano test with Harvey, Leybourne & Newbold (1997) finite-sample correction.

    Negative DM statistic means Model A has *lower* loss than Model B.
    """
    y = np.asarray(actual, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    if loss == "se":
        d = (y - a) ** 2 - (y - b) ** 2
    elif loss == "ae":
        d = np.abs(y - a) - np.abs(y - b)
    else:
        raise ValueError("loss must be 'se' or 'ae'.")

    n = len(d)
    if n < 5:
        return 0.0, 1.0
    d_mean = float(np.mean(d))
    dc = d - d_mean
    # Newey-West truncation at h - 1 (Bartlett weights avoid negative variance).
    gamma0 = float(np.dot(dc, dc) / n)
    var_d = gamma0
    h = max(1, int(horizon))
    for k in range(1, min(h, n - 1)):
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / n)
        weight = 1.0 - k / float(h)
        var_d += 2.0 * weight * gamma_k

    if var_d <= 1e-18:
        return 0.0, 1.0
    dm_raw = d_mean / math.sqrt(var_d / n)
    # HLN (1997) small-sample factor
    hln_sq = (n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n
    if hln_sq <= 0.0:
        return float(dm_raw), float(2.0 * scipy_stats.norm.sf(abs(dm_raw)))
    dm_stat = dm_raw * math.sqrt(hln_sq)
    p_val = float(2.0 * scipy_stats.t.sf(abs(dm_stat), df=n - 1))
    return float(dm_stat), p_val


def run_residual_diagnostics(
    residuals: Sequence[float] | np.ndarray,
    *,
    lags: int = 10,
    dof_used: int = 0,
    alpha: float = 0.05,
) -> ResidualDiagnostics:
    """Compute Ljung-Box whiteness, Jarque-Bera/Shapiro normality, and bias diagnostics."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 6:
        return ResidualDiagnostics(
            n=n,
            mean_bias=float(np.mean(r)) if n else float("nan"),
            std=float(np.std(r, ddof=1)) if n > 1 else float("nan"),
            skewness=float("nan"),
            excess_kurtosis=float("nan"),
            lag1_acf=float("nan"),
            ljung_box_stat=0.0,
            ljung_box_lags=0,
            ljung_box_p_value=1.0,
            jarque_bera_stat=0.0,
            jarque_bera_p_value=1.0,
            shapiro_p_value=None,
            white_noise_pass=True,
            normality_pass=True,
        )

    rc = r - float(np.mean(r))
    denom = float(np.dot(rc, rc))
    max_lag = min(lags, max(1, n // 4))
    q_stat = 0.0
    lag1 = 0.0
    if denom > 0.0:
        for k in range(1, max_lag + 1):
            rho_k = float(np.dot(rc[:-k], rc[k:]) / denom)
            if k == 1:
                lag1 = rho_k
            q_stat += (rho_k**2) / (n - k)
        q_stat *= n * (n + 2.0)

    df_lb = max(1, max_lag - dof_used)
    lb_p = float(scipy_stats.chi2.sf(q_stat, df=df_lb))

    jb_stat, jb_p = scipy_stats.jarque_bera(r)
    shapiro_p: float | None = None
    if 3 <= n <= 5000:
        shapiro_p = float(scipy_stats.shapiro(r).pvalue)

    return ResidualDiagnostics(
        n=n,
        mean_bias=float(np.mean(r)),
        std=float(np.std(r, ddof=1)),
        skewness=float(scipy_stats.skew(r, bias=False)),
        excess_kurtosis=float(scipy_stats.kurtosis(r, bias=False)),
        lag1_acf=lag1,
        ljung_box_stat=float(q_stat),
        ljung_box_lags=max_lag,
        ljung_box_p_value=lb_p,
        jarque_bera_stat=float(jb_stat),
        jarque_bera_p_value=float(jb_p),
        shapiro_p_value=shapiro_p,
        white_noise_pass=lb_p >= alpha,
        normality_pass=float(jb_p) >= alpha,
    )


def _dickey_fuller_suggests_diff(y: np.ndarray, alpha: float = 0.05) -> bool:
    """Lightweight Dickey-Fuller (intercept, lag 1) unit-root check for choosing ``d in {0, 1}``."""
    n = len(y)
    if n < 15:
        return False
    dy = np.diff(y)
    y_lag = y[:-1]
    X = np.column_stack([np.ones(n - 1), y_lag])
    xtx = X.T @ X
    if np.linalg.cond(xtx) > 1e12:
        return False
    beta = np.linalg.inv(xtx) @ (X.T @ dy)
    resid = dy - X @ beta
    s2 = float(np.sum(resid**2) / max(n - 3, 1))
    se_gamma = math.sqrt(max(s2 * float(np.linalg.inv(xtx)[1, 1]), 0.0))
    if se_gamma <= 1e-12:
        return False
    t_stat = float(beta[1] / se_gamma)
    # MacKinnon approximate 5% critical value with intercept (n ~ 30-50): ~ -2.93.
    crit = -2.93 if alpha <= 0.05 else -2.60
    return t_stat > crit


def _aicc(sse: float, n: int, k: int) -> float:
    """Small-sample corrected Akaike Information Criterion (Burnham & Anderson 2002)."""
    if n <= k + 1:
        return float("inf")
    sigma2 = max(sse / n, 1e-15)
    aic = n * math.log(sigma2) + 2.0 * k
    return float(aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0))


# ---------------------------------------------------------------------------
# Series preparation with seasonality-aware gap imputation provenance
# ---------------------------------------------------------------------------


def prepare_annual_series(df: pd.DataFrame, parameter: str) -> pd.Series:
    """Extract a sorted, regular-frequency (``YS``) annual series, logging any imputed gaps."""
    subset = df.loc[df["PARAMETER"] == parameter, ["YEAR", "ANN"]].dropna(subset=["ANN"])
    if subset.empty:
        raise ValueError(f"No annual data found for PARAMETER='{parameter}'.")

    grouped = subset.groupby("YEAR", as_index=True)["ANN"].mean().sort_index()
    dates = pd.to_datetime(grouped.index.astype(int).astype(str) + "-01-01")
    series = pd.Series(grouped.to_numpy(dtype=float), index=dates, name=parameter)

    full_index = pd.date_range(series.index.min(), series.index.max(), freq="YS")
    series = series.reindex(full_index)
    missing_idx = series.index[series.isna()]
    if len(missing_idx) > 0:
        logger.warning(
            "Interpolating %d internal annual gap(s) for PARAMETER='%s' to maintain regular YS frequency.",
            len(missing_idx),
            parameter,
        )
        series = series.interpolate(method="linear")
    series.attrs["imputed_dates"] = [d.strftime("%Y-%m-%d") for d in missing_idx]
    return series


def prepare_monthly_series(df: pd.DataFrame, parameter: str) -> pd.Series:
    """Extract a sorted, regular-frequency (``MS``) monthly series with seasonal-anomaly imputation."""
    wide = to_monthly_wide(df)
    if parameter not in wide.columns:
        raise ValueError(f"No monthly data found for PARAMETER='{parameter}'.")

    series = wide[parameter].copy()
    first_valid = series.first_valid_index()
    last_valid = series.last_valid_index()
    if first_valid is None or last_valid is None:
        raise ValueError(f"All monthly values are NaN for PARAMETER='{parameter}'.")

    series = series.loc[first_valid:last_valid]
    full_index = pd.date_range(first_valid, last_valid, freq="MS")
    series = series.reindex(full_index)

    missing_idx = series.index[series.isna()]
    if len(missing_idx) > 0:
        logger.warning(
            "Imputing %d internal monthly gap(s) for PARAMETER='%s' via seasonal climatology + anomaly interpolation.",
            len(missing_idx),
            parameter,
        )
        # Preserve seasonality: interpolate deseasonalized anomaly, then add month climatology back.
        month_means = series.groupby(series.index.month).mean()
        fallback = float(series.mean())
        clim = pd.Series(
            [float(month_means.get(m, fallback)) if pd.notna(month_means.get(m, np.nan)) else fallback for m in series.index.month],
            index=series.index,
        )
        anom = (series - clim).interpolate(method="linear").fillna(0.0)
        series = series.fillna(clim + anom)

    series.name = parameter
    series.attrs["imputed_dates"] = [d.strftime("%Y-%m-%d") for d in missing_idx]
    return series


# ---------------------------------------------------------------------------
# Internal forecast output structure for unified model zoo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ModelOutput:
    mean: np.ndarray
    std: np.ndarray
    residuals: np.ndarray
    aic: float
    dof_used: int
    converged: bool = True
    order: tuple[int, int, int] = (0, 0, 0)
    seasonal_order: tuple[int, int, int, int] | None = None
    engine: str = "scipy"


def _ar_companion_stable(phi: np.ndarray) -> bool:
    """Return True iff AR polynomial roots lie strictly outside unit circle."""
    p = len(phi)
    if p == 0:
        return True
    if p == 1:
        return abs(float(phi[0])) < 0.98
    comp = np.zeros((p, p), dtype=float)
    comp[0, :] = phi
    comp[1:, :-1] = np.eye(p - 1)
    eigvals = np.linalg.eigvals(comp)
    return bool(np.all(np.abs(eigvals) < 0.98))


def _ma_invertible(theta: np.ndarray) -> bool:
    return _ar_companion_stable(-theta)


def _ar_psi_weights(phi: np.ndarray, steps: int) -> np.ndarray:
    """Compute MA(infinity) impulse response weights psi_0=1, psi_1, ..., psi_{steps-1}."""
    psi = np.zeros(steps, dtype=float)
    psi[0] = 1.0
    p = len(phi)
    for j in range(1, steps):
        acc = 0.0
        for i in range(1, min(j, p) + 1):
            acc += float(phi[i - 1]) * psi[j - i]
        psi[j] = acc
    return psi


def _fit_ar_yw(x: np.ndarray, p: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit centered stationary AR(p) by ridge-stabilized OLS with stability enforcement."""
    n = len(x)
    if p == 0 or n <= p + 3:
        resid = x.copy()
        return np.array([], dtype=float), float(np.std(resid, ddof=1)) if n > 1 else 1e-6, resid
    y = x[p:]
    X = np.column_stack([x[p - k - 1 : n - k - 1] for k in range(p)])
    xtx = X.T @ X + 1e-6 * np.eye(p)
    phi = np.linalg.solve(xtx, X.T @ y)
    if not _ar_companion_stable(phi):
        # Shrink towards stationarity if empirical fit hugs unit circle.
        for scale in (0.9, 0.75, 0.5, 0.25, 0.0):
            cand = phi * scale
            if _ar_companion_stable(cand):
                phi = cand
                break
    resid = y - X @ phi
    sigma = float(np.std(resid, ddof=min(p, max(0, len(resid) - 2)))) if len(resid) > p + 1 else float(np.std(x, ddof=1))
    return phi, max(sigma, 1e-6), resid


def _forecast_ar_path(x_centered: np.ndarray, phi: np.ndarray, steps: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Iterative multi-step AR(p) forecast and exact analytic innovation std."""
    p = len(phi)
    history = list(x_centered[-p:]) if p > 0 else []
    preds = np.zeros(steps, dtype=float)
    for h in range(steps):
        if p == 0:
            val = 0.0
        else:
            val = float(sum(phi[i] * history[-1 - i] for i in range(p)))
            history.append(val)
        preds[h] = val
    psi = _ar_psi_weights(phi, steps)
    cum_var = np.cumsum(psi**2) * (sigma**2)
    return preds, np.sqrt(np.maximum(cum_var, 1e-12))


# ---------------------------------------------------------------------------
# Annual models
# ---------------------------------------------------------------------------


def _fit_naive_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    diffs = np.diff(y)
    sigma = max(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 1e-6, 1e-6)
    h = np.arange(1, steps + 1, dtype=float)
    return _ModelOutput(
        mean=np.full(steps, float(y[-1])),
        std=sigma * np.sqrt(h),
        residuals=diffs,
        aic=float("nan"),
        dof_used=0,
        order=(0, 1, 0),
    )


def _fit_mean_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    mu = float(np.mean(y))
    n = len(y)
    resid = y - mu
    sigma = max(float(np.std(resid, ddof=1)) if n > 1 else 1e-6, 1e-6)
    return _ModelOutput(
        mean=np.full(steps, mu),
        std=np.full(steps, sigma * math.sqrt(1.0 + 1.0 / n)),
        residuals=resid,
        aic=_aicc(float(np.sum(resid**2)), n, 1),
        dof_used=1,
        order=(0, 0, 0),
    )


def _fit_drift_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    n = len(y)
    slope = float((y[-1] - y[0]) / max(n - 1, 1))
    resid = np.diff(y) - slope
    sigma = max(float(np.std(resid, ddof=1)) if len(resid) > 1 else 1e-6, 1e-6)
    h = np.arange(1, steps + 1, dtype=float)
    preds = y[-1] + h * slope
    std = sigma * np.sqrt(h * (1.0 + h / max(n - 1, 1)))
    return _ModelOutput(
        mean=preds,
        std=std,
        residuals=resid,
        aic=_aicc(float(np.sum(resid**2)), len(resid), 1),
        dof_used=1,
        order=(0, 1, 0),
    )


def _fit_damped_holt_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    """ETS(A, Ad, N) additive damped trend exponential smoothing (pure SciPy)."""
    n = len(y)

    def _run(params: np.ndarray) -> tuple[float, np.ndarray, float, float]:
        alpha_s, beta_s, phi_d = params
        lvl = float(y[0])
        trd = float(y[1] - y[0]) if n > 1 else 0.0
        sse = 0.0
        resids = np.zeros(n, dtype=float)
        for t in range(n):
            yhat = lvl + phi_d * trd
            e = float(y[t] - yhat)
            resids[t] = e
            if t >= 1:
                sse += e * e
            prev_lvl = lvl
            lvl = lvl + phi_d * trd + alpha_s * e
            trd = phi_d * trd + beta_s * (lvl - prev_lvl - phi_d * trd)
        return sse, resids, lvl, trd

    best_sse = float("inf")
    best_p = np.array([0.2, 0.05, 0.85])
    for init in ([0.15, 0.02, 0.85], [0.35, 0.05, 0.90], [0.1, 0.0, 0.8]):
        res = optimize.minimize(
            lambda p: _run(p)[0],
            x0=np.array(init),
            bounds=[(0.01, 0.95), (0.0, 0.4), (0.80, 0.98)],
            method="L-BFGS-B",
        )
        if res.fun < best_sse:
            best_sse = float(res.fun)
            best_p = res.x

    alpha_s, beta_s, phi_d = best_p
    _, resids, lvl, trd = _run(best_p)
    resids = resids[1:]
    sigma = max(float(np.std(resids, ddof=1)) if len(resids) > 2 else 1e-6, 1e-6)

    preds = np.zeros(steps, dtype=float)
    vars_h = np.zeros(steps, dtype=float)
    phi_sum = 0.0
    for h in range(1, steps + 1):
        phi_sum += float(phi_d**h)
        preds[h - 1] = lvl + phi_sum * trd
        if h == 1:
            vars_h[0] = sigma**2
        else:
            c_sum = sum((alpha_s + beta_s * sum(phi_d**i for i in range(1, j + 1))) ** 2 for j in range(1, h))
            vars_h[h - 1] = (sigma**2) * (1.0 + c_sum)

    return _ModelOutput(
        mean=preds,
        std=np.sqrt(np.maximum(vars_h, 1e-12)),
        residuals=resids,
        aic=_aicc(float(np.sum(resids**2)), len(resids), 3),
        dof_used=3,
        order=(1, 1, 1),
    )


def _fit_linear_trend_ar_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    """AICc-selected {constant vs linear trend} + stationary AR(p), p in {0, 1, 2}."""
    n = len(y)
    t = np.arange(n, dtype=float)
    t_future = np.arange(n, n + steps, dtype=float)

    best_score = float("inf")
    best_out: _ModelOutput | None = None

    for use_trend in (False, True):
        if use_trend and n >= 12:
            slope, intercept = np.polyfit(t, y, deg=1)
            # Only allow trend if statistically meaningful (|t| > 1.7) to prevent wild extrapolation.
            base = intercept + slope * t
            resid_raw = y - base
            se_slope = float(np.std(resid_raw, ddof=2)) / max(float(np.std(t) * math.sqrt(n)), 1e-9)
            if abs(slope / max(se_slope, 1e-9)) < 1.7:
                continue
            base_future = intercept + slope * t_future
            k_base = 2
        elif not use_trend:
            mu = float(np.mean(y))
            base = np.full(n, mu)
            base_future = np.full(steps, mu)
            k_base = 1
        else:
            continue

        detrended = y - base
        for p in (0, 1, 2):
            if n <= p + 6:
                continue
            phi, sigma, resid = _fit_ar_yw(detrended, p)
            score = _aicc(float(np.sum(resid**2)), len(resid), k_base + p)
            if score < best_score:
                best_score = score
                ar_pred, ar_std = _forecast_ar_path(detrended, phi, steps, sigma)
                best_out = _ModelOutput(
                    mean=base_future + ar_pred,
                    std=ar_std,
                    residuals=resid,
                    aic=score,
                    dof_used=k_base + p,
                    order=(p, 0, 0),
                )

    return best_out if best_out is not None else _fit_mean_annual(y, steps)


def _arima_css_residuals(
    w: np.ndarray,
    phi: np.ndarray,
    theta: np.ndarray,
    mu: float = 0.0,
) -> np.ndarray:
    """Exact Conditional Sum of Squares residuals for ARMA(p, q) series ``w``."""
    p, q = len(phi), len(theta)
    n = len(w)
    e = np.zeros(n, dtype=float)
    wc = w - mu
    start = max(p, q)
    for t in range(start, n):
        ar_term = float(np.dot(phi, wc[t - p : t][::-1])) if p > 0 else 0.0
        ma_term = float(np.dot(theta, e[t - q : t][::-1])) if q > 0 else 0.0
        e[t] = wc[t] - ar_term - ma_term
    return e[start:]


def _fit_arima_pure_scipy(
    y: np.ndarray,
    order: tuple[int, int, int],
    steps: int,
) -> _ModelOutput:
    """Fit ARIMA(p, d, q) via Conditional Sum of Squares with stability/invertibility checks."""
    p, d, q = order
    w = y.copy()
    for _ in range(d):
        w = np.diff(w)
    if len(w) < max(6, p + q + 4):
        return _fit_mean_annual(y, steps)

    mu = float(np.mean(w)) if d == 0 else 0.0
    start = max(p, q)

    if p == 0 and q == 0:
        resid = w - mu
        sigma = max(float(np.std(resid, ddof=1)), 1e-6)
        phi = np.array([], dtype=float)
        theta = np.array([], dtype=float)
        converged = True
    else:
        def _loss(params: np.ndarray) -> float:
            ph = params[:p]
            th = params[p : p + q]
            if not _ar_companion_stable(ph) or not _ma_invertible(th):
                return 1e18
            res = _arima_css_residuals(w, ph, th, mu=mu)
            if not np.all(np.isfinite(res)):
                return 1e18
            return float(np.sum(res**2))

        x0 = np.zeros(p + q, dtype=float)
        if p > 0:
            ar_init, _, _ = _fit_ar_yw(w - mu, p)
            x0[:p] = np.clip(ar_init, -0.7, 0.7)
        bounds = [(-0.92, 0.92)] * (p + q)
        opt = optimize.minimize(_loss, x0=x0, bounds=bounds, method="L-BFGS-B")
        phi = opt.x[:p]
        theta = opt.x[p : p + q]
        converged = bool(opt.success) and _ar_companion_stable(phi) and _ma_invertible(theta)
        if not converged:
            phi, _, _ = _fit_ar_yw(w - mu, p)
            theta = np.zeros(q, dtype=float)
        resid = _arima_css_residuals(w, phi, theta, mu=mu)
        sigma = max(float(np.std(resid, ddof=min(p + q, max(0, len(resid) - 2)))), 1e-6)

    # Forecast differenced series w_{T+1..T+steps}
    wc_hist = list(w - mu)
    e_full = np.concatenate([np.zeros(start, dtype=float), resid])
    e_hist = list(e_full)
    w_fc = np.zeros(steps, dtype=float)
    for h in range(steps):
        ar_t = float(sum(phi[i] * wc_hist[-1 - i] for i in range(p))) if p > 0 else 0.0
        ma_t = float(sum(theta[j] * e_hist[-1 - j] for j in range(q))) if q > 0 else 0.0
        val = ar_t + ma_t
        wc_hist.append(val)
        e_hist.append(0.0)
        w_fc[h] = val + mu

    # Compute exact MA(infinity) psi weights for ARMA(p, q)
    psi = np.zeros(steps, dtype=float)
    psi[0] = 1.0
    for j in range(1, steps):
        ar_s = sum(float(phi[i]) * psi[j - 1 - i] for i in range(min(j, p)))
        ma_s = float(theta[j - 1]) if j - 1 < q else 0.0
        psi[j] = ar_s + ma_s

    if d == 0:
        mean_fc = w_fc
        var_fc = np.cumsum(psi**2) * (sigma**2)
    elif d == 1:
        mean_fc = float(y[-1]) + np.cumsum(w_fc)
        psi_int = np.cumsum(psi)
        var_fc = np.cumsum(psi_int**2) * (sigma**2)
    elif d == 2:
        dy_fc = float(y[-1] - y[-2]) + np.cumsum(w_fc)
        mean_fc = float(y[-1]) + np.cumsum(dy_fc)
        psi_int2 = np.cumsum(np.cumsum(psi))
        var_fc = np.cumsum(psi_int2**2) * (sigma**2)
    else:
        raise ValueError("Differencing order d must be 0, 1, or 2.")

    aic = _aicc(float(np.sum(resid**2)), len(resid), p + q + (1 if d == 0 else 0))
    return _ModelOutput(
        mean=mean_fc,
        std=np.sqrt(np.maximum(var_fc, 1e-12)),
        residuals=resid,
        aic=aic,
        dof_used=p + q,
        converged=converged,
        order=order,
        engine="scipy",
    )


def _fit_auto_arima_annual(y: np.ndarray, steps: int) -> _ModelOutput:
    """Stationarity-guided (Dickey-Fuller) AICc search over compact ARIMA(p, d, q)."""
    need_d = _dickey_fuller_suggests_diff(y)
    d_grid = (0, 1) if need_d else (0,)
    best_aic = float("inf")
    best_out: _ModelOutput | None = None
    for d in d_grid:
        for p in (0, 1, 2):
            for q in (0, 1):
                if p + q > 3:
                    continue
                out = _fit_arima_pure_scipy(y, (p, d, q), steps)
                if np.all(np.isfinite(out.mean)) and out.aic < best_aic:
                    best_aic = out.aic
                    best_out = out
    return best_out if best_out is not None else _fit_mean_annual(y, steps)


# ---------------------------------------------------------------------------
# Monthly seasonal models (s = 12)
# ---------------------------------------------------------------------------


def _fit_seasonal_naive(y: np.ndarray, months: np.ndarray, steps: int, s: int = 12) -> _ModelOutput:
    last_season = y[-s:]
    idx = np.arange(steps) % s
    preds = last_season[idx].astype(float)
    resids = y[s:] - y[:-s]
    sigma = max(float(np.std(resids, ddof=1)) if len(resids) > 1 else 1e-6, 1e-6)
    h_years = np.floor(np.arange(steps) / float(s)) + 1.0
    return _ModelOutput(
        mean=preds,
        std=sigma * np.sqrt(h_years),
        residuals=resids,
        aic=float("nan"),
        dof_used=0,
        seasonal_order=(0, 1, 0, s),
    )


def _fit_monthly_climatology(y: np.ndarray, months: np.ndarray, steps: int) -> _ModelOutput:
    """Per-calendar-month mean with heteroscedastic per-month std (captures winter wind spread!)."""
    last_month = int(months[-1])
    future_months = ((last_month - 1 + np.arange(1, steps + 1)) % 12) + 1
    global_mean = float(np.mean(y))
    global_std = max(float(np.std(y, ddof=1)), 1e-6)

    m_means: dict[int, float] = {}
    m_stds: dict[int, float] = {}
    m_counts: dict[int, int] = {}
    for m in range(1, 13):
        vals = y[months == m]
        if len(vals) >= 1:
            m_means[m] = float(np.mean(vals))
            m_stds[m] = max(float(np.std(vals, ddof=1)) if len(vals) > 1 else global_std, 1e-6)
            m_counts[m] = len(vals)
        else:
            m_means[m] = global_mean
            m_stds[m] = global_std
            m_counts[m] = 1

    preds = np.array([m_means[int(m)] for m in future_months], dtype=float)
    stds = np.array([m_stds[int(m)] * math.sqrt(1.0 + 1.0 / m_counts[int(m)]) for m in future_months], dtype=float)
    resids = np.array([y[i] - m_means[int(months[i])] for i in range(len(y))], dtype=float)
    return _ModelOutput(
        mean=preds,
        std=stds,
        residuals=resids,
        aic=_aicc(float(np.sum(resids**2)), len(resids), 12),
        dof_used=12,
        seasonal_order=(0, 0, 0, 12),
    )


def _fourier_design(months: np.ndarray, k_harmonics: int, t_norm: np.ndarray | None = None) -> np.ndarray:
    cols = [np.ones(len(months), dtype=float)]
    if t_norm is not None:
        cols.append(t_norm)
    angle = 2.0 * np.pi * (months.astype(float) - 1.0) / 12.0
    for k in range(1, k_harmonics + 1):
        cols.append(np.cos(k * angle))
        cols.append(np.sin(k * angle))
    return np.column_stack(cols)


def _fit_harmonic_trend_ar(y: np.ndarray, months: np.ndarray, steps: int) -> _ModelOutput:
    """AICc-selected Fourier harmonics + optional trend + stationary AR(p) residuals."""
    n = len(y)
    t_norm = np.arange(n, dtype=float) / 12.0
    t_future = np.arange(n, n + steps, dtype=float) / 12.0
    last_month = int(months[-1])
    future_months = ((last_month - 1 + np.arange(1, steps + 1)) % 12) + 1

    best_score = float("inf")
    best_out: _ModelOutput | None = None

    for use_trend in (False, True):
        for k_h in (1, 2, 3, 4):
            X = _fourier_design(months, k_h, t_norm if use_trend else None)
            if n <= X.shape[1] + 10:
                continue
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            detrended = y - X @ beta
            # Gate trend by significance (avoid extrapolating noise on stationary wind series).
            if use_trend:
                se_res = float(np.std(detrended, ddof=X.shape[1]))
                cov = (se_res**2) * np.linalg.pinv(X.T @ X)
                t_slope = abs(float(beta[1]) / max(math.sqrt(max(float(cov[1, 1]), 0.0)), 1e-9))
                if t_slope < 2.0:
                    continue

            X_fut = _fourier_design(future_months, k_h, t_future if use_trend else None)
            base_fut = X_fut @ beta
            for p in (0, 1, 2, 3):
                phi, sigma, resid = _fit_ar_yw(detrended, p)
                dof = X.shape[1] + p
                score = _aicc(float(np.sum(resid**2)), len(resid), dof)
                if score < best_score:
                    best_score = score
                    ar_fc, ar_std = _forecast_ar_path(detrended, phi, steps, sigma)
                    # Blend heteroscedastic monthly residual scaling with AR innovation growth.
                    resid_aligned = detrended[p:] - (
                        np.column_stack([detrended[p - j - 1 : n - j - 1] for j in range(p)]) @ phi if p > 0 else 0.0
                    )
                    m_aligned = months[p:]
                    m_scale = np.ones(12, dtype=float)
                    for m in range(1, 13):
                        mv = resid_aligned[m_aligned == m]
                        if len(mv) >= 5:
                            m_scale[m - 1] = float(np.clip(np.std(mv, ddof=1) / max(sigma, 1e-6), 0.5, 2.0))
                    # Include regression estimation uncertainty for trend models (prevents undercoverage).
                    if use_trend:
                        t_mean = float(np.mean(t_norm))
                        t_ss = max(float(np.sum((t_norm - t_mean) ** 2)), 1e-9)
                        lev = 1.0 / n + ((t_future - t_mean) ** 2) / t_ss
                        ar_std = np.sqrt(ar_std**2 + (sigma**2) * lev)
                    else:
                        ar_std = ar_std * math.sqrt(1.0 + X.shape[1] / max(n - X.shape[1], 1))
                    # Apply seasonal variance ratio to marginal innovation variance.
                    adj_std = ar_std * np.array([m_scale[int(m) - 1] for m in future_months])
                    best_out = _ModelOutput(
                        mean=base_fut + ar_fc,
                        std=adj_std,
                        residuals=resid,
                        aic=score,
                        dof_used=dof,
                        order=(p, 0, 0),
                        seasonal_order=(0, 0, 0, 12),
                    )

    return best_out if best_out is not None else _fit_monthly_climatology(y, months, steps)


def _fit_holt_winters_additive(
    y: np.ndarray,
    months: np.ndarray,
    steps: int,
    *,
    damped_trend: bool = True,
    s: int = 12,
) -> _ModelOutput:
    """Additive Holt-Winters ETS(A, Ad/N, A) with exact seasonal initialization (pure SciPy)."""
    n = len(y)
    if n < 2 * s:
        return _fit_monthly_climatology(y, months, steps)

    # Classic additive seasonal init over first two cycles.
    init_lvl = float(np.mean(y[:s]))
    init_trd = float((np.mean(y[s : 2 * s]) - np.mean(y[:s])) / s) if damped_trend else 0.0
    season_init = np.array(
        [float(np.mean(y[: 2 * s][np.arange(2 * s) % s == i]) - np.mean(y[: 2 * s])) for i in range(s)],
        dtype=float,
    )
    season_init -= float(np.mean(season_init))

    def _run(params: np.ndarray) -> tuple[float, np.ndarray, float, float, np.ndarray]:
        if damped_trend:
            alpha_s, beta_s, gamma_s, phi_d = params
        else:
            alpha_s, gamma_s = params
            beta_s, phi_d = 0.0, 0.0
        lvl = init_lvl
        trd = init_trd
        seas = season_init.copy()
        resids = np.zeros(n, dtype=float)
        sse = 0.0
        for t in range(n):
            si = t % s
            yhat = lvl + phi_d * trd + seas[si]
            e = float(y[t] - yhat)
            resids[t] = e
            if t >= s:
                sse += e * e
            old_seas = seas[si]
            lvl = lvl + phi_d * trd + alpha_s * e
            if damped_trend:
                trd = phi_d * trd + beta_s * alpha_s * e
            seas[si] = old_seas + gamma_s * (1.0 - alpha_s) * e
        return sse, resids, lvl, trd, seas

    if damped_trend:
        bounds = [(0.01, 0.7), (0.0, 0.15), (0.0, 0.4), (0.8, 0.98)]
        inits = ([0.12, 0.01, 0.05, 0.90], [0.25, 0.02, 0.02, 0.85])
        k_p = 4
    else:
        bounds = [(0.01, 0.7), (0.0, 0.4)]
        inits = ([0.10, 0.05], [0.25, 0.02])
        k_p = 2

    best_sse = float("inf")
    best_p = np.array(inits[0])
    for init in inits:
        opt = optimize.minimize(lambda p: _run(p)[0], x0=np.array(init), bounds=bounds, method="L-BFGS-B")
        if opt.fun < best_sse:
            best_sse = float(opt.fun)
            best_p = opt.x

    _, resids, lvl, trd, seas = _run(best_p)
    eval_resids = resids[s:]
    sigma = max(float(np.std(eval_resids, ddof=1)) if len(eval_resids) > 2 else 1e-6, 1e-6)
    phi_d = float(best_p[3]) if damped_trend else 0.0
    alpha_s = float(best_p[0])

    preds = np.zeros(steps, dtype=float)
    stds = np.zeros(steps, dtype=float)
    phi_sum = 0.0
    for h in range(1, steps + 1):
        phi_sum += phi_d**h if damped_trend else 0.0
        preds[h - 1] = lvl + phi_sum * trd + seas[(n + h - 1) % s]
        # Simple Hyndman-style additive variance growth.
        stds[h - 1] = sigma * math.sqrt(1.0 + (h - 1) * (alpha_s**2))

    return _ModelOutput(
        mean=preds,
        std=stds,
        residuals=eval_resids,
        aic=_aicc(float(np.sum(eval_resids**2)), len(eval_resids), k_p + s - 1),
        dof_used=k_p + s - 1,
        seasonal_order=(0, 1, 1, s),
    )


def _fit_sarima_pure_scipy(
    y: np.ndarray,
    months: np.ndarray,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    steps: int,
) -> _ModelOutput:
    """Pure-SciPy seasonal AR/ARX model on deseasonalized monthly anomalies (no over-differencing)."""
    s = seasonal_order[3]
    last_month = int(months[-1])
    future_months = ((last_month - 1 + np.arange(1, steps + 1)) % s) + 1

    # Estimate seasonal cycle via calendar-month means (always stable, handles D=0 or D=1 gracefully).
    m_means = np.array(
        [float(np.mean(y[months == m])) if np.any(months == m) else float(np.mean(y)) for m in range(1, s + 1)]
    )
    anom = y - np.array([m_means[int(m) - 1] for m in months])
    n = len(anom)
    p = max(1, order[0])
    P = max(0, seasonal_order[0])

    # Build sparse lags: 1..p and multiples of s up to P*s
    lags = list(range(1, p + 1))
    for j in range(1, P + 1):
        lag = j * s
        if lag not in lags and lag < n // 3:
            lags.append(lag)
    max_lag = max(lags)
    if n <= max_lag + 6:
        return _fit_monthly_climatology(y, months, steps)

    target = anom[max_lag:]
    X = np.column_stack([anom[max_lag - lag : n - lag] for lag in lags])
    xtx = X.T @ X + 1e-4 * np.eye(len(lags))
    coef = np.linalg.solve(xtx, X.T @ target)
    # Enforce L1 stationarity bound for stability over multi-year horizons.
    l1 = float(np.sum(np.abs(coef)))
    if l1 >= 0.95:
        coef = coef * (0.92 / l1)
    resid = target - X @ coef
    sigma = max(float(np.std(resid, ddof=len(lags))), 1e-6)

    hist = list(anom)
    fc_anom = np.zeros(steps, dtype=float)
    psi = np.zeros(steps, dtype=float)
    psi[0] = 1.0
    for h in range(steps):
        val = sum(float(coef[idx]) * hist[-lag] for idx, lag in enumerate(lags))
        hist.append(val)
        fc_anom[h] = val
        if h >= 1:
            psi[h] = sum(float(coef[idx]) * psi[h - lag] for idx, lag in enumerate(lags) if h >= lag)

    fc_mean = np.array([m_means[int(m) - 1] for m in future_months]) + fc_anom
    fc_std = np.sqrt(np.cumsum(psi**2) * (sigma**2))
    aic = _aicc(float(np.sum(resid**2)), len(resid), len(lags) + s)

    return _ModelOutput(
        mean=fc_mean,
        std=np.maximum(fc_std, 1e-6),
        residuals=resid,
        aic=aic,
        dof_used=len(lags) + s,
        converged=True,
        order=order,
        seasonal_order=seasonal_order,
        engine="scipy",
    )


def _fit_statsmodels_sarimax(
    series: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None,
    steps: int,
) -> _ModelOutput:
    """Optional exact statsmodels ARIMA/SARIMAX adapter (only called when installed)."""
    if seasonal_order is None:
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        from statsmodels.tsa.arima.model import ARIMA

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = ARIMA(series, order=order).fit()
        fc = fit.get_forecast(steps=steps)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        se = np.asarray(fc.se_mean, dtype=float)
        resid = np.asarray(fit.resid, dtype=float)[sum(order) :]
    else:
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = SARIMAX(
                series,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False, maxiter=100)
        fc = fit.get_forecast(steps=steps)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        se = np.asarray(fc.se_mean, dtype=float)
        resid = np.asarray(fit.resid, dtype=float)[seasonal_order[3] :]

    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(se))):
        raise RuntimeError("statsmodels returned non-finite forecasts.")
    mle_ret = getattr(fit, "mle_retvals", None)
    converged = bool(mle_ret.get("converged", True)) if isinstance(mle_ret, dict) else True
    return _ModelOutput(
        mean=mean,
        std=np.maximum(se, 1e-6),
        residuals=resid,
        aic=float(fit.aic),
        dof_used=sum(order) + (sum(seasonal_order[:3]) if seasonal_order else 0),
        converged=converged,
        order=order,
        seasonal_order=seasonal_order,
        engine="statsmodels",
    )


# ---------------------------------------------------------------------------
# Model registries
# ---------------------------------------------------------------------------


def _annual_registry() -> dict[str, Callable[[np.ndarray, int], _ModelOutput]]:
    return {
        "Naive": _fit_naive_annual,
        "HistoricalMean": _fit_mean_annual,
        "Drift": _fit_drift_annual,
        "DampedHoltETS": _fit_damped_holt_annual,
        "LinearTrendAR": _fit_linear_trend_ar_annual,
        "AutoARIMA": _fit_auto_arima_annual,
    }


def _monthly_registry() -> dict[str, Callable[[np.ndarray, np.ndarray, int], _ModelOutput]]:
    return {
        "SeasonalNaive": lambda y, m, h: _fit_seasonal_naive(y, m, h, 12),
        "MonthlyClimatology": _fit_monthly_climatology,
        "HoltWinters_ETS": lambda y, m, h: _fit_holt_winters_additive(y, m, h, damped_trend=True, s=12),
        "SeasonalETS_NoTrend": lambda y, m, h: _fit_holt_winters_additive(y, m, h, damped_trend=False, s=12),
        "HarmonicTrendAR": _fit_harmonic_trend_ar,
        "SeasonalAR": lambda y, m, h: _fit_sarima_pure_scipy(y, m, (2, 0, 0), (1, 0, 0, 12), h),
    }


def _build_forecast_df(
    forecast_index: pd.DatetimeIndex,
    mean: np.ndarray,
    std: np.ndarray,
    alpha: float,
) -> pd.DataFrame:
    z = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    return pd.DataFrame(
        {
            "Date": forecast_index,
            "Year": forecast_index.year,
            "Forecast": np.asarray(mean, dtype=float),
            "Std": np.asarray(std, dtype=float),
            "Lower_CI": np.asarray(mean - z * std, dtype=float),
            "Upper_CI": np.asarray(mean + z * std, dtype=float),
        }
    )


def _conformal_scale_from_cv(
    actuals: np.ndarray,
    preds: np.ndarray,
    stds: np.ndarray,
    alpha: float,
) -> float:
    """Split/CV conformal multiplicative scale factor for predictive std."""
    if len(actuals) < 10:
        return 1.0
    scores = np.abs(actuals - preds) / np.maximum(stds, 1e-6)
    n = len(scores)
    q_level = min(1.0, math.ceil((1.0 - alpha) * (n + 1)) / n)
    q_val = float(np.quantile(scores, q_level))
    z_nom = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    # Clamp gently so small samples cannot collapse or explode intervals.
    return float(np.clip(q_val / max(z_nom, 1e-6), 0.75, 2.25))


def _evaluate_rolling_cv(
    series: pd.Series,
    frequency: Literal["annual", "monthly"],
    horizon: int,
    n_origins: int,
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[np.ndarray]], str, dict[str, float]]:
    """Strict expanding-window rolling-origin CV (zero future leakage!)."""
    y_all = series.to_numpy(dtype=float)
    n = len(y_all)
    if frequency == "annual":
        min_train = max(12, n - horizon - n_origins + 1)
        origins = list(range(min_train, n - horizon + 1))
        if not origins:
            origins = [n - horizon]
        origins = origins[-n_origins:]
        registry = _annual_registry()
        months_all = np.array([], dtype=int)
    else:
        min_train = max(48, n - horizon - (n_origins - 1) * 12)
        step = 12 if (n - horizon - min_train) >= 12 * max(1, n_origins - 1) else max(1, (n - horizon - min_train) // max(1, n_origins - 1))
        origins = list(range(n - horizon, min_train - 1, -step))[:n_origins]
        origins = sorted(set(origins))
        if not origins:
            origins = [n - horizon]
        registry_m = _monthly_registry()
        months_all = series.index.month.to_numpy(dtype=int)

    # Collect per-model per-origin arrays.
    records: list[dict[str, object]] = []
    err_store: dict[str, list[dict[str, np.ndarray]]] = {}
    model_names = list(registry.keys()) if frequency == "annual" else list(registry_m.keys())
    for mn in model_names:
        err_store[mn] = []

    for origin in origins:
        y_tr = y_all[:origin]
        y_te = y_all[origin : origin + horizon]
        te_dates = series.index[origin : origin + horizon]
        m_tr = months_all[:origin] if frequency == "monthly" else np.array([], dtype=int)

        for mn in model_names:
            if frequency == "annual":
                out = registry[mn](y_tr, horizon)
            else:
                out = registry_m[mn](y_tr, m_tr, horizon)
            err_store[mn].append(
                {
                    "origin": np.full(horizon, origin),
                    "dates": te_dates.to_numpy(),
                    "actual": y_te,
                    "pred": out.mean,
                    "std": out.std,
                    "train": y_tr,
                }
            )
            for h_i in range(horizon):
                records.append(
                    {
                        "Model": mn,
                        "Origin_Date": series.index[origin - 1],
                        "Target_Date": te_dates[h_i],
                        "Horizon": h_i + 1,
                        "Actual": float(y_te[h_i]),
                        "Predicted": float(out.mean[h_i]),
                        "Std": float(out.std[h_i]),
                    }
                )

    cv_df = pd.DataFrame(records)

    # Add strictly leakage-free ConformalEnsemble combining top-3 base models.
    # For every CV origin o_idx, both model weights AND conformal scale are computed
    # strictly from the OTHER origins (j != o_idx) — zero outer-fold peeking.
    non_naive = [m for m in model_names if m not in ("Naive", "SeasonalNaive")]
    origin_mses: dict[str, list[float]] = {
        mn: [float(np.mean((d["actual"] - d["pred"]) ** 2)) for d in err_store[mn]]
        for mn in model_names
    }

    def _fit_weights(indices: list[int]) -> dict[str, float]:
        mses = {m: float(np.mean([origin_mses[m][j] for j in indices])) for m in non_naive}
        ranked = sorted(non_naive, key=lambda m: mses[m])[:3]
        inv = np.array([1.0 / max(mses[m], 1e-12) for m in ranked], dtype=float)
        inv /= np.sum(inv)
        return {m: float(w) for m, w in zip(ranked, inv, strict=True)}

    def _blend_origin(o_idx: int, weights: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        actual_o = err_store[next(iter(weights))][o_idx]["actual"]
        pred_o = sum(weights[m] * err_store[m][o_idx]["pred"] for m in weights)
        mean_var = sum(
            weights[m] * (err_store[m][o_idx]["std"] ** 2 + (err_store[m][o_idx]["pred"] - pred_o) ** 2)
            for m in weights
        )
        return actual_o, pred_o, np.sqrt(np.maximum(mean_var, 1e-12))

    # Full-CV weights are used only for the future post-evaluation forecast.
    ens_weights = _fit_weights(list(range(len(origins))))

    err_store["ConformalEnsemble"] = []
    for o_idx, origin in enumerate(origins):
        if len(origins) >= 3:
            others = [j for j in range(len(origins)) if j != o_idx]
            w_o = _fit_weights(others)
            other_blends = [_blend_origin(j, w_o) for j in others]
            oth_a = np.concatenate([b[0] for b in other_blends])
            oth_p = np.concatenate([b[1] for b in other_blends])
            oth_s = np.concatenate([b[2] for b in other_blends])
            c_scale = _conformal_scale_from_cv(oth_a, oth_p, oth_s, alpha)
        else:
            w_o = ens_weights
            c_scale = 1.0
        actual_o, pred_o, std_o = _blend_origin(o_idx, w_o)
        cal_std = std_o * c_scale
        te_dates = err_store[next(iter(w_o))][o_idx]["dates"]
        y_tr = err_store[next(iter(w_o))][o_idx]["train"]
        err_store["ConformalEnsemble"].append(
            {
                "origin": np.full(horizon, origin),
                "dates": te_dates,
                "actual": actual_o,
                "pred": pred_o,
                "std": cal_std,
                "train": y_tr,
            }
        )
        for h_i in range(horizon):
            records.append(
                {
                    "Model": "ConformalEnsemble",
                    "Origin_Date": series.index[origin - 1],
                    "Target_Date": pd.Timestamp(te_dates[h_i]),
                    "Horizon": h_i + 1,
                    "Actual": float(actual_o[h_i]),
                    "Predicted": float(pred_o[h_i]),
                    "Std": float(cal_std[h_i]),
                }
            )
    cv_df = pd.DataFrame(records)

    # Compute leaderboard metrics across all origins.
    naive_key = "Naive" if frequency == "annual" else "SeasonalNaive"
    clim_key = "HistoricalMean" if frequency == "annual" else "MonthlyClimatology"
    naive_mse = float(np.mean(np.concatenate([(d["actual"] - d["pred"]) ** 2 for d in err_store[naive_key]])))
    clim_mse = float(np.mean(np.concatenate([(d["actual"] - d["pred"]) ** 2 for d in err_store[clim_key]])))
    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    series_range = max(float(np.max(y_all) - np.min(y_all)), 1e-6)
    m_seas = 1 if frequency == "annual" else 12

    lb_rows: list[dict[str, object]] = []
    flat_actuals: dict[str, list[np.ndarray]] = {}
    for mn, chunks in err_store.items():
        act = np.concatenate([d["actual"] for d in chunks])
        prd = np.concatenate([d["pred"] for d in chunks])
        std = np.concatenate([d["std"] for d in chunks])
        flat_actuals[mn] = [act, prd, std]

        rmse = _rmse(act, prd)
        mae = _mae(act, prd)
        mse = rmse**2
        mase_vals = [_mase(d["train"], d["actual"], d["pred"], m=m_seas) for d in chunks]
        mase_vals = [v for v in mase_vals if np.isfinite(v)]
        mase = float(np.mean(mase_vals)) if mase_vals else float("nan")
        lo = prd - z_crit * std
        hi = prd + z_crit * std
        picp, pinaw, winkler = _interval_metrics(act, lo, hi, alpha, series_range)
        crps = _gaussian_crps(act, prd, std)

        lb_rows.append(
            {
                "Model": mn,
                "RMSE": rmse,
                "MAE": mae,
                "Bias_ME": float(np.mean(prd - act)),
                "MASE": mase,
                "Skill_vs_Naive": _skill_score(mse, naive_mse),
                "Skill_vs_Climatology": _skill_score(mse, clim_mse),
                "PICP": picp,
                "PINAW": pinaw,
                "Winkler": winkler,
                "CRPS": crps,
            }
        )

    leaderboard = pd.DataFrame(lb_rows).sort_values("RMSE").reset_index(drop=True)
    best_model = str(leaderboard.iloc[0]["Model"])
    return leaderboard, cv_df, flat_actuals, best_model, ens_weights


# ---------------------------------------------------------------------------
# Public API (backwards compatible + elite benchmark tournament)
# ---------------------------------------------------------------------------


def benchmark_forecasts(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    *,
    frequency: Literal["annual", "monthly"] = "monthly",
    horizon: int | None = None,
    n_origins: int = 5,
    forecast_years: int = 5,
    alpha: float = 0.05,
) -> BenchmarkSummary:
    """Run expanding-window rolling-origin CV tournament across all competing models."""
    if frequency == "annual":
        series = prepare_annual_series(df, parameter)
        hz = horizon if horizon is not None else 3
        if len(series) < max(15, hz + 5):
            raise ValueError(f"Need at least {max(15, hz + 5)} annual obs for CV, got {len(series)}.")
        leaderboard, cv_df, flat, best_model, ens_weights = _evaluate_rolling_cv(
            series, "annual", hz, n_origins, alpha
        )
        y_all = series.to_numpy(dtype=float)
        fc_steps = forecast_years
        fc_index = pd.date_range(series.index[-1] + pd.offsets.YearBegin(1), periods=fc_steps, freq="YS")
        reg = _annual_registry()
        if best_model == "ConformalEnsemble":
            outs = {m: reg[m](y_all, fc_steps) for m in ens_weights}
            mean_fc = sum(ens_weights[m] * outs[m].mean for m in ens_weights)
            var_fc = sum(
                ens_weights[m] * (outs[m].std**2 + (outs[m].mean - mean_fc) ** 2)
                for m in ens_weights
            )
            a_cv, p_cv, s_cv = flat["ConformalEnsemble"]
            c_scale = _conformal_scale_from_cv(a_cv, p_cv, s_cv, alpha)
            best_out = _ModelOutput(
                mean=mean_fc,
                std=np.sqrt(np.maximum(var_fc, 1e-12)) * c_scale,
                residuals=outs[next(iter(ens_weights))].residuals,
                aic=float("nan"),
                dof_used=0,
            )
        else:
            best_out = reg[best_model](y_all, fc_steps)
    elif frequency == "monthly":
        series = prepare_monthly_series(df, parameter)
        hz = horizon if horizon is not None else 12
        if len(series) < max(60, hz + 36):
            raise ValueError(f"Need at least {max(60, hz + 36)} monthly obs for CV, got {len(series)}.")
        leaderboard, cv_df, flat, best_model, ens_weights = _evaluate_rolling_cv(
            series, "monthly", hz, n_origins, alpha
        )
        y_all = series.to_numpy(dtype=float)
        m_all = series.index.month.to_numpy(dtype=int)
        fc_steps = forecast_years * 12
        fc_index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=fc_steps, freq="MS")
        reg_m = _monthly_registry()
        if best_model == "ConformalEnsemble":
            outs = {m: reg_m[m](y_all, m_all, fc_steps) for m in ens_weights}
            mean_fc = sum(ens_weights[m] * outs[m].mean for m in ens_weights)
            var_fc = sum(
                ens_weights[m] * (outs[m].std**2 + (outs[m].mean - mean_fc) ** 2)
                for m in ens_weights
            )
            a_cv, p_cv, s_cv = flat["ConformalEnsemble"]
            c_scale = _conformal_scale_from_cv(a_cv, p_cv, s_cv, alpha)
            best_out = _ModelOutput(
                mean=mean_fc,
                std=np.sqrt(np.maximum(var_fc, 1e-12)) * c_scale,
                residuals=outs[next(iter(ens_weights))].residuals,
                aic=float("nan"),
                dof_used=0,
                seasonal_order=(0, 0, 0, 12),
            )
        else:
            best_out = reg_m[best_model](y_all, m_all, fc_steps)
    else:
        raise ValueError("frequency must be 'annual' or 'monthly'.")

    # Diebold-Mariano tests comparing best model vs every competitor on pooled CV series.
    b_act, b_prd, _ = flat[best_model]
    dm_rows: list[dict[str, object]] = []
    for mn in leaderboard["Model"]:
        if mn == best_model:
            continue
        _, c_prd, _ = flat[str(mn)]
        dm_stat, dm_p = diebold_mariano_test(b_act, b_prd, c_prd, horizon=hz, loss="se")
        dm_rows.append(
            {
                "Comparator": str(mn),
                "DM_Stat": dm_stat,
                "DM_p_value": dm_p,
                "Best_Significantly_Better": bool(dm_stat < 0 and dm_p < alpha),
            }
        )
    dm_df = pd.DataFrame(dm_rows)

    best_row = leaderboard.iloc[0]
    forecast_df = _build_forecast_df(fc_index, best_out.mean, best_out.std, alpha)
    diag = run_residual_diagnostics(best_out.residuals, lags=10 if frequency == "annual" else 24, dof_used=best_out.dof_used, alpha=alpha)
    best_fc = ForecastResult(
        model_name=best_model,
        parameter=parameter,
        city=city,
        frequency=frequency,
        order=best_out.order,
        seasonal_order=best_out.seasonal_order,
        history=series,
        forecast_df=forecast_df,
        holdout_df=None,
        rmse=float(best_row["RMSE"]),
        mae=float(best_row["MAE"]),
        converged=best_out.converged,
        aic=float(best_out.aic),
        alpha=alpha,
        mase=float(best_row["MASE"]),
        skill_vs_naive=float(best_row["Skill_vs_Naive"]),
        skill_vs_climatology=float(best_row["Skill_vs_Climatology"]),
        picp=float(best_row["PICP"]),
        pinaw=float(best_row["PINAW"]),
        winkler_score=float(best_row["Winkler"]),
        crps=float(best_row["CRPS"]),
        diagnostics=diag,
        engine=best_out.engine,
        imputed_dates=list(series.attrs.get("imputed_dates", [])),
        notes=[f"Selected from {len(leaderboard)} competing models over {len(cv_df['Origin_Date'].unique())} rolling CV origins."],
    )

    return BenchmarkSummary(
        city=city,
        parameter=parameter,
        frequency=frequency,
        horizon=hz,
        n_origins=int(cv_df["Origin_Date"].nunique()),
        alpha=alpha,
        leaderboard=leaderboard,
        best_model=best_model,
        best_forecast=best_fc,
        cv_predictions=cv_df,
        dm_tests_vs_best=dm_df,
    )


def fit_arima_forecast(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_ARIMA_ORDER,
    forecast_years: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 5,
    alpha: float = 0.05,
    backend: Literal["auto", "scipy", "statsmodels"] = "auto",
) -> ForecastResult:
    """Fit an annual ARIMA model with CI calibration, baseline skill scores, and diagnostics."""
    if forecast_years < 1:
        raise ValueError("forecast_years must be at least 1.")

    series = prepare_annual_series(df, parameter)
    min_train = max(8, sum(order) + 3)
    if len(series) < min_train:
        raise ValueError(
            f"Need at least {min_train} annual observations for ARIMA{order}, "
            f"got {len(series)} for PARAMETER='{parameter}'."
        )

    use_sm = backend == "statsmodels" or (backend == "auto" and _has_statsmodels())
    y_all = series.to_numpy(dtype=float)

    def _fit_one(sub_series: pd.Series, steps: int) -> _ModelOutput:
        if use_sm:
            try:
                return _fit_statsmodels_sarimax(sub_series, order, None, steps)
            except Exception as exc:
                logger.warning("statsmodels ARIMA failed (%s); falling back to SciPy CSS engine.", exc)
        return _fit_arima_pure_scipy(sub_series.to_numpy(dtype=float), order, steps)

    holdout_df: pd.DataFrame | None = None
    rmse = mae = mase = skill_naive = skill_clim = picp = pinaw = winkler = crps = None
    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))

    if holdout_years > 0 and (len(series) - holdout_years) >= min_train:
        train = series.iloc[:-holdout_years]
        test = series.iloc[-holdout_years:]
        ev = _fit_one(train, holdout_years)
        act = test.to_numpy(dtype=float)
        rmse = _rmse(act, ev.mean)
        mae = _mae(act, ev.mean)
        mase = _mase(train.to_numpy(dtype=float), act, ev.mean, m=1)
        naive_mse = _rmse(act, np.full_like(act, float(train.iloc[-1]))) ** 2
        clim_mse = _rmse(act, np.full_like(act, float(train.mean()))) ** 2
        skill_naive = _skill_score(rmse**2, naive_mse)
        skill_clim = _skill_score(rmse**2, clim_mse)
        lo = ev.mean - z_crit * ev.std
        hi = ev.mean + z_crit * ev.std
        picp, pinaw, winkler = _interval_metrics(act, lo, hi, alpha, float(np.max(y_all) - np.min(y_all)))
        crps = _gaussian_crps(act, ev.mean, ev.std)
        holdout_df = pd.DataFrame(
            {"Date": test.index, "Actual": act, "Predicted": ev.mean, "Lower_CI": lo, "Upper_CI": hi}
        )

    out = _fit_one(series, forecast_years)
    if not out.converged:
        logger.warning("ARIMA%s did not fully converge for %s (%s).", order, parameter, city)

    fc_index = pd.date_range(series.index[-1] + pd.offsets.YearBegin(1), periods=forecast_years, freq="YS")
    forecast_df = _build_forecast_df(fc_index, out.mean, out.std, alpha)
    diag = run_residual_diagnostics(out.residuals, lags=10, dof_used=out.dof_used, alpha=alpha)

    return ForecastResult(
        model_name="ARIMA",
        parameter=parameter,
        city=city,
        frequency="annual",
        order=order,
        seasonal_order=None,
        history=series,
        forecast_df=forecast_df,
        holdout_df=holdout_df,
        rmse=rmse,
        mae=mae,
        converged=out.converged,
        aic=float(out.aic),
        alpha=alpha,
        mase=mase,
        skill_vs_naive=skill_naive,
        skill_vs_climatology=skill_clim,
        picp=picp,
        pinaw=pinaw,
        winkler_score=winkler,
        crps=crps,
        diagnostics=diag,
        engine=out.engine,
        imputed_dates=list(series.attrs.get("imputed_dates", [])),
    )


def fit_sarima_forecast(
    df: pd.DataFrame,
    parameter: str,
    city: str,
    order: tuple[int, int, int] = DEFAULT_SARIMA_ORDER,
    seasonal_order: tuple[int, int, int, int] = DEFAULT_SARIMA_SEASONAL_ORDER,
    forecast_years: int = DEFAULT_FORECAST_YEARS,
    holdout_years: int = 3,
    alpha: float = 0.05,
    maxiter: int = 100,
    backend: Literal["auto", "scipy", "statsmodels"] = "auto",
) -> ForecastResult:
    """Fit a true monthly SARIMA (``s=12``) model with baseline skill scores & diagnostics."""
    del maxiter  # retained for backwards-compatible signature
    if forecast_years < 1:
        raise ValueError("forecast_years must be at least 1.")

    series = prepare_monthly_series(df, parameter)
    season_period = seasonal_order[3]
    min_seasonal_cycles = max(3, seasonal_order[0] + seasonal_order[1] + seasonal_order[2] + 1)
    min_train = max(24, min_seasonal_cycles * season_period) if season_period > 1 else 24
    if len(series) < min_train:
        raise ValueError(
            f"Need at least {min_train} monthly observations for SARIMA{order}x{seasonal_order}, "
            f"got {len(series)} for PARAMETER='{parameter}'."
        )

    use_sm = backend == "statsmodels" or (backend == "auto" and _has_statsmodels())
    y_all = series.to_numpy(dtype=float)

    def _fit_one(sub_series: pd.Series, steps: int) -> _ModelOutput:
        if use_sm:
            try:
                return _fit_statsmodels_sarimax(sub_series, order, seasonal_order, steps)
            except Exception as exc:
                logger.warning("statsmodels SARIMAX failed (%s); falling back to SciPy SeasonalAR engine.", exc)
        return _fit_sarima_pure_scipy(
            sub_series.to_numpy(dtype=float),
            sub_series.index.month.to_numpy(dtype=int),
            order,
            seasonal_order,
            steps,
        )

    holdout_steps = holdout_years * 12
    holdout_df: pd.DataFrame | None = None
    rmse = mae = mase = skill_naive = skill_clim = picp = pinaw = winkler = crps = None
    z_crit = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))

    if holdout_steps > 0 and (len(series) - holdout_steps) >= min_train:
        train = series.iloc[:-holdout_steps]
        test = series.iloc[-holdout_steps:]
        ev = _fit_one(train, holdout_steps)
        act = test.to_numpy(dtype=float)
        tr_y = train.to_numpy(dtype=float)
        tr_m = train.index.month.to_numpy(dtype=int)
        rmse = _rmse(act, ev.mean)
        mae = _mae(act, ev.mean)
        mase = _mase(tr_y, act, ev.mean, m=12)
        sn_pred = _fit_seasonal_naive(tr_y, tr_m, holdout_steps, 12).mean
        cl_pred = _fit_monthly_climatology(tr_y, tr_m, holdout_steps).mean
        skill_naive = _skill_score(rmse**2, _rmse(act, sn_pred) ** 2)
        skill_clim = _skill_score(rmse**2, _rmse(act, cl_pred) ** 2)
        lo = ev.mean - z_crit * ev.std
        hi = ev.mean + z_crit * ev.std
        picp, pinaw, winkler = _interval_metrics(act, lo, hi, alpha, float(np.max(y_all) - np.min(y_all)))
        crps = _gaussian_crps(act, ev.mean, ev.std)
        holdout_df = pd.DataFrame(
            {"Date": test.index, "Actual": act, "Predicted": ev.mean, "Lower_CI": lo, "Upper_CI": hi}
        )

    forecast_steps = forecast_years * 12
    out = _fit_one(series, forecast_steps)
    fc_index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=forecast_steps, freq="MS")
    forecast_df = _build_forecast_df(fc_index, out.mean, out.std, alpha)
    diag = run_residual_diagnostics(out.residuals, lags=24, dof_used=out.dof_used, alpha=alpha)

    return ForecastResult(
        model_name="SARIMA",
        parameter=parameter,
        city=city,
        frequency="monthly",
        order=order,
        seasonal_order=seasonal_order,
        history=series,
        forecast_df=forecast_df,
        holdout_df=holdout_df,
        rmse=rmse,
        mae=mae,
        converged=out.converged,
        aic=float(out.aic),
        alpha=alpha,
        mase=mase,
        skill_vs_naive=skill_naive,
        skill_vs_climatology=skill_clim,
        picp=picp,
        pinaw=pinaw,
        winkler_score=winkler,
        crps=crps,
        diagnostics=diag,
        engine=out.engine,
        imputed_dates=list(series.attrs.get("imputed_dates", [])),
    )
