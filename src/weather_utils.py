"""Utility functions for Lab 3: weather time-series classification and forecasting.

The module intentionally keeps dependencies modest: pandas/numpy/scipy/sklearn/statsmodels.
Specialized time-series parts:
- ROCKET-like random convolutional transform for time-series classification.
- SARIMAX with calendar/Fourier exogenous terms for forecasting.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.stats.diagnostic import acorr_ljungbox, het_white
from statsmodels.tsa.stattools import adfuller

METEO_COLUMNS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "snowfall",
    "weathercode",
    "wind_speed_10m",
    "surface_pressure",
]

CITY_CLIMATE_MAP: Dict[str, str] = {
    "Москва": "умеренно-континентальный",
    "Санкт-Петербург": "умеренно-континентальный",
    "Сочи": "черноморский морской",
    "Геленджик": "черноморский морской",
    "Благовещенск": "дальневосточный муссонный",
    "Находка": "дальневосточный муссонный",
}

SEASON_MAP = {
    12: "зима", 1: "зима", 2: "зима",
    3: "весна", 4: "весна", 5: "весна",
    6: "лето", 7: "лето", 8: "лето",
    9: "осень", 10: "осень", 11: "осень",
}


def decode_escaped_unicode(text: str) -> str:
    """Decode filenames like '#U041c#U043e...' to normal Cyrillic.

    Google Drive zip export sometimes stores Cyrillic names in this form. The
    function is harmless for already-normal names.
    """
    return re.sub(r"#U([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), text)


def parse_city_from_filename(path: Path) -> str:
    stem = decode_escaped_unicode(path.stem)
    match = re.match(r"(.+?)_\d{4}-\d{2}-\d{2}_\d{4}-\d{2}-\d{2}$", stem)
    if not match:
        raise ValueError(f"Cannot parse city from filename: {path.name}")
    return match.group(1)


def load_weather_data(raw_dir: str | Path) -> pd.DataFrame:
    """Load all parquet files from raw_dir into one hourly dataframe.

    Expected input files: {city}_YYYY-MM-DD_YYYY-MM-DD.parquet.
    The parquet index can already be DatetimeIndex named 'time'.
    """
    raw_dir = Path(raw_dir)
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files found in {raw_dir}. Put source files into data/raw/."
        )

    frames: List[pd.DataFrame] = []
    for file in files:
        city = parse_city_from_filename(file)
        df = pd.read_parquet(file)
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            if "index" in df.columns and "time" not in df.columns:
                df = df.rename(columns={"index": "time"})
        if "time" not in df.columns:
            # Some parquet exports can store the index without name.
            first_col = df.columns[0]
            if np.issubdtype(df[first_col].dtype, np.datetime64):
                df = df.rename(columns={first_col: "time"})
            else:
                raise ValueError(f"No datetime index/time column in {file.name}")
        df["time"] = pd.to_datetime(df["time"])
        missing_cols = [c for c in METEO_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"{file.name}: missing columns: {missing_cols}")
        df = df[["time", *METEO_COLUMNS]].copy()
        df["city"] = city
        df["year"] = df["time"].dt.year
        df["climate_type"] = df["city"].map(CITY_CLIMATE_MAP)
        frames.append(df)

    result = pd.concat(frames, ignore_index=True).sort_values(["city", "time"])
    result = result.drop_duplicates(["city", "time"]).reset_index(drop=True)
    return result


def add_calendar_features(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
    out = df.copy()
    t = pd.to_datetime(out[time_col])
    out["hour"] = t.dt.hour
    out["dayofweek"] = t.dt.dayofweek
    out["day"] = t.dt.day
    out["dayofyear"] = t.dt.dayofyear
    out["month"] = t.dt.month
    out["year"] = t.dt.year
    out["season"] = out["month"].map(SEASON_MAP)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    return out


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("city")[METEO_COLUMNS]
        .apply(lambda x: x.isna().mean().mul(100).round(3))
        .reset_index()
    )


def reindex_and_interpolate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Make hourly grid per city and interpolate meteorological gaps.

    Strategy: time interpolation for continuous variables, nearest fill for
    weathercode. This preserves smooth meteorological dynamics and avoids
    deleting extreme weather events.
    """
    frames = []
    for city, part in df.groupby("city", sort=False):
        part = part.sort_values("time").set_index("time")
        full_index = pd.date_range(part.index.min(), part.index.max(), freq="h", name="time")
        part = part.reindex(full_index)
        part["city"] = city
        part["climate_type"] = CITY_CLIMATE_MAP.get(city)
        for col in METEO_COLUMNS:
            if col == "weathercode":
                part[col] = part[col].ffill().bfill()
            else:
                part[col] = part[col].interpolate(method="time").ffill().bfill()
        part["year"] = part.index.year
        frames.append(part.reset_index())
    return pd.concat(frames, ignore_index=True)


def add_dynamics_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["city", "time"]).copy()
    g = out.groupby("city", sort=False)
    out["temp_diff_1h"] = g["temperature_2m"].diff()
    out["temp_accel_1h"] = g["temp_diff_1h"].diff()
    out["pressure_diff_1h"] = g["surface_pressure"].diff()
    out["pressure_growth_rate_6h"] = g["surface_pressure"].diff(6) / 6
    return out


def add_lag_rolling_features(
    df: pd.DataFrame,
    lags: Sequence[int] = (1, 3, 6, 12, 24, 48, 72, 168),
    windows: Sequence[int] = (6, 24, 72, 168),
) -> pd.DataFrame:
    out = df.sort_values(["city", "time"]).copy()
    g = out.groupby("city", sort=False)
    base_cols = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "surface_pressure"]
    for col in base_cols:
        for lag in lags:
            out[f"{col}_lag_{lag}h"] = g[col].shift(lag)
        for window in windows:
            out[f"{col}_roll_mean_{window}h"] = g[col].shift(1).rolling(window).mean().reset_index(level=0, drop=True)
            out[f"{col}_roll_std_{window}h"] = g[col].shift(1).rolling(window).std().reset_index(level=0, drop=True)
    return out


def add_climate_norm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dayofyear"] = pd.to_datetime(out["time"]).dt.dayofyear
    norm = (
        out.groupby(["city", "dayofyear"])["temperature_2m"]
        .mean()
        .rename("climate_norm_temp")
        .reset_index()
    )
    out = out.merge(norm, on=["city", "dayofyear"], how="left")
    out["temp_anomaly_vs_norm"] = out["temperature_2m"] - out["climate_norm_temp"]
    return out


def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Hourly -> daily dataframe per city.

    For monthly forecasting, daily resolution is a practical compromise: it
    keeps synoptic-scale dynamics while reducing chaotic hourly noise.
    """
    aggregations = {
        "temperature_2m": ["mean", "min", "max", "std"],
        "relative_humidity_2m": "mean",
        "precipitation": "sum",
        "rain": "sum",
        "snowfall": "sum",
        "weathercode": lambda x: x.mode().iloc[0] if len(x.mode()) else np.nan,
        "wind_speed_10m": ["mean", "max"],
        "surface_pressure": ["mean", "min", "max"],
    }
    frames = []
    for city, part in df.groupby("city", sort=False):
        part = part.sort_values("time").set_index("time")
        daily = part.resample("D").agg(aggregations)
        daily.columns = ["_".join([str(x) for x in col if str(x) != "<lambda_0>"]).strip("_") for col in daily.columns]
        daily = daily.rename(columns={
            "temperature_2m_mean": "temp_mean",
            "temperature_2m_min": "temp_min",
            "temperature_2m_max": "temp_max",
            "temperature_2m_std": "temp_std",
            "relative_humidity_2m_mean": "humidity_mean",
            "precipitation_sum": "precipitation_sum",
            "rain_sum": "rain_sum",
            "snowfall_sum": "snowfall_sum",
            "weathercode_<lambda>": "weathercode_mode",
            "weathercode": "weathercode_mode",
            "wind_speed_10m_mean": "wind_mean",
            "wind_speed_10m_max": "wind_max",
            "surface_pressure_mean": "pressure_mean",
            "surface_pressure_min": "pressure_min",
            "surface_pressure_max": "pressure_max",
        })
        daily["city"] = city
        daily["climate_type"] = CITY_CLIMATE_MAP.get(city)
        daily = daily.reset_index().rename(columns={"time": "date"})
        daily["year"] = daily["date"].dt.year
        daily["month"] = daily["date"].dt.month
        daily["dayofyear"] = daily["date"].dt.dayofyear
        daily["season"] = daily["month"].map(SEASON_MAP)
        daily["temp_amplitude"] = daily["temp_max"] - daily["temp_min"]
        frames.append(daily)
    return pd.concat(frames, ignore_index=True)


def adf_test_by_city(daily: pd.DataFrame, value_col: str = "temp_mean") -> pd.DataFrame:
    rows = []
    for city, part in daily.groupby("city"):
        y = part.sort_values("date")[value_col].dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p_value, usedlag, nobs, crit, icbest = adfuller(y, autolag="AIC")
            diff_y = y.diff().dropna()
            diff_stat, diff_p, *_ = adfuller(diff_y, autolag="AIC")
        rows.append({
            "city": city,
            "adf_stat": stat,
            "p_value": p_value,
            "stationary_5pct": p_value < 0.05,
            "diff_adf_stat": diff_stat,
            "diff_p_value": diff_p,
            "diff_stationary_5pct": diff_p < 0.05,
        })
    return pd.DataFrame(rows)


def make_classification_windows(
    df: pd.DataFrame,
    window_days: int = 30,
    step_days: int = 7,
    columns: Sequence[str] = METEO_COLUMNS,
    label_col: str = "climate_type",
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create multivariate time-series windows for climate classification.

    Returns X with shape [n_windows, n_channels, n_timestamps].
    """
    hours = window_days * 24
    step = step_days * 24
    X, y, meta = [], [], []
    for city, part in df.groupby("city", sort=False):
        part = part.sort_values("time").reset_index(drop=True)
        values = part[list(columns)].astype(float).to_numpy()
        times = pd.to_datetime(part["time"])
        labels = part[label_col].to_numpy()
        for start in range(0, len(part) - hours + 1, step):
            end = start + hours
            chunk = values[start:end]
            # Skip chunks with NaN after preprocessing; normally none.
            if not np.isfinite(chunk).all():
                continue
            X.append(chunk.T)
            y.append(labels[start])
            start_time = times.iloc[start]
            end_time = times.iloc[end - 1]
            meta.append({
                "city": city,
                "climate_type": labels[start],
                "start": start_time,
                "end": end_time,
                "year": end_time.year,
                "month": end_time.month,
                "season": SEASON_MAP[end_time.month],
            })
    return np.asarray(X, dtype=np.float32), np.asarray(y), pd.DataFrame(meta)


def make_window_profile_features(
    df: pd.DataFrame,
    window_days: int = 30,
    step_days: int = 7,
) -> pd.DataFrame:
    """Interpretable aggregate features for climate windows.

    Used for PCA and permutation importance/surrogate interpretation.
    """
    hours = window_days * 24
    step = step_days * 24
    rows = []
    for city, part in df.groupby("city", sort=False):
        part = part.sort_values("time").reset_index(drop=True)
        for start in range(0, len(part) - hours + 1, step):
            end = start + hours
            chunk = part.iloc[start:end]
            row = {
                "city": city,
                "climate_type": CITY_CLIMATE_MAP.get(city),
                "start": chunk["time"].iloc[0],
                "end": chunk["time"].iloc[-1],
                "year": chunk["time"].iloc[-1].year,
                "month": chunk["time"].iloc[-1].month,
                "season": SEASON_MAP[chunk["time"].iloc[-1].month],
                "temp_mean": chunk["temperature_2m"].mean(),
                "temp_std": chunk["temperature_2m"].std(),
                "temp_min": chunk["temperature_2m"].min(),
                "temp_max": chunk["temperature_2m"].max(),
                "temp_amplitude": chunk["temperature_2m"].max() - chunk["temperature_2m"].min(),
                "humidity_mean": chunk["relative_humidity_2m"].mean(),
                "precipitation_total": chunk["precipitation"].sum(),
                "rain_total": chunk["rain"].sum(),
                "snowfall_total": chunk["snowfall"].sum(),
                "precip_hours_share": (chunk["precipitation"] > 0).mean(),
                "wind_mean": chunk["wind_speed_10m"].mean(),
                "wind_max": chunk["wind_speed_10m"].max(),
                "pressure_mean": chunk["surface_pressure"].mean(),
                "pressure_std": chunk["surface_pressure"].std(),
            }
            rows.append(row)
    return pd.DataFrame(rows)


class RandomConvFeatureExtractor(BaseEstimator, TransformerMixin):
    """Lightweight ROCKET-style random convolutional transform.

    ROCKET/MiniRocket are specialized algorithms for time-series classification.
    This compact implementation generates random convolution kernels over random
    channels and extracts two features per kernel: max response and proportion of
    positive values (PPV). A linear classifier on these features often separates
    time-series shapes well.
    """

    def __init__(
        self,
        n_kernels: int = 512,
        kernel_lengths: Sequence[int] = (7, 9, 11),
        random_state: int = 42,
    ):
        self.n_kernels = n_kernels
        self.kernel_lengths = tuple(kernel_lengths)
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError("X must have shape [n_samples, n_channels, n_timestamps]")
        rng = np.random.default_rng(self.random_state)
        n_samples, n_channels, n_timestamps = X.shape
        kernels = []
        for _ in range(self.n_kernels):
            length = int(rng.choice(self.kernel_lengths))
            n_selected_channels = int(rng.integers(1, min(3, n_channels) + 1))
            channels = rng.choice(n_channels, size=n_selected_channels, replace=False)
            weights = rng.normal(0, 1, size=(n_selected_channels, length))
            weights = weights - weights.mean(axis=1, keepdims=True)
            # Bias as random quantile from one training sample response.
            sample_id = int(rng.integers(0, n_samples))
            response = self._convolve_one(X[sample_id], channels, weights)
            bias = float(np.quantile(response, rng.uniform(0.1, 0.9)))
            kernels.append((channels, weights.astype(np.float32), bias))
        self.kernels_ = kernels
        self.n_features_in_ = n_channels
        return self

    @staticmethod
    def _convolve_one(sample: np.ndarray, channels: np.ndarray, weights: np.ndarray) -> np.ndarray:
        response = None
        for i, channel in enumerate(channels):
            conv = np.convolve(sample[channel], weights[i][::-1], mode="valid")
            response = conv if response is None else response + conv
        return response

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError("X must have shape [n_samples, n_channels, n_timestamps]")
        features = np.empty((X.shape[0], self.n_kernels * 2), dtype=np.float32)
        for i, sample in enumerate(X):
            out = []
            for channels, weights, bias in self.kernels_:
                response = self._convolve_one(sample, channels, weights)
                out.append(np.max(response))
                out.append(np.mean(response > bias))
            features[i] = out
        return features


def fourier_calendar_exog(dates: Iterable[pd.Timestamp], annual_k: int = 3) -> pd.DataFrame:
    dates = pd.to_datetime(pd.Index(list(dates), name="date"))
    day = dates.dayofyear.astype(float)
    month = dates.month.astype(float)
    exog = pd.DataFrame(index=dates)
    exog["month_sin"] = np.sin(2 * np.pi * month / 12)
    exog["month_cos"] = np.cos(2 * np.pi * month / 12)
    for k in range(1, annual_k + 1):
        exog[f"annual_sin_{k}"] = np.sin(2 * np.pi * k * day / 365.25)
        exog[f"annual_cos_{k}"] = np.cos(2 * np.pi * k * day / 365.25)
    return exog.astype(float)


def sarimax_params_for_climate(climate_type: str) -> Dict[str, Tuple[int, int, int]]:
    """Small climate-specific SARIMAX configurations.

    They are intentionally conservative to keep the notebook runnable.
    """
    params = {
        "умеренно-континентальный": {"order": (2, 0, 1), "seasonal_order": (1, 1, 1, 7)},
        "черноморский морской": {"order": (1, 0, 1), "seasonal_order": (1, 1, 0, 7)},
        "дальневосточный муссонный": {"order": (2, 0, 2), "seasonal_order": (1, 1, 1, 7)},
    }
    return params.get(climate_type, {"order": (1, 0, 1), "seasonal_order": (1, 1, 1, 7)})


def forecast_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    y_true = pd.Series(y_true).astype(float)
    y_pred = pd.Series(y_pred).astype(float)
    mask = y_true.notna() & y_pred.notna()
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    denominator_mape = y_true.abs().replace(0, np.nan)
    mape = ((y_true - y_pred).abs() / denominator_mape).replace([np.inf, -np.inf], np.nan).mean() * 100
    wape = (y_true - y_pred).abs().sum() / max(y_true.abs().sum(), 1e-9) * 100
    direction_accuracy = (np.sign(y_true.diff().dropna()) == np.sign(y_pred.diff().dropna())).mean()
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE_%": float(mape),
        "WAPE_%": float(wape),
        "direction_accuracy": float(direction_accuracy),
    }


def residual_diagnostics(residuals: pd.Series, exog: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    residuals = pd.Series(residuals).dropna().astype(float)
    result: Dict[str, float] = {}
    if len(residuals) >= 3:
        # Shapiro is sensitive on big samples; cap to avoid excessive warnings.
        shapiro_sample = residuals.sample(min(len(residuals), 5000), random_state=42)
        result["shapiro_p_value"] = float(stats.shapiro(shapiro_sample).pvalue)
    else:
        result["shapiro_p_value"] = np.nan

    try:
        lb = acorr_ljungbox(residuals, lags=[10], return_df=True)
        result["ljung_box_p_value_lag10"] = float(lb["lb_pvalue"].iloc[0])
    except Exception:
        result["ljung_box_p_value_lag10"] = np.nan

    try:
        if exog is None:
            x = pd.DataFrame({"const": 1.0, "trend": np.arange(len(residuals), dtype=float)})
        else:
            x = exog.iloc[: len(residuals)].copy().reset_index(drop=True)
            x.insert(0, "const", 1.0)
        white = het_white(residuals.to_numpy(), x.to_numpy())
        result["white_p_value"] = float(white[1])
    except Exception:
        result["white_p_value"] = np.nan
    return result


def metrics_by_30day_horizon(test_df: pd.DataFrame, y_col: str = "actual", pred_col: str = "forecast") -> pd.DataFrame:
    """Calculate metrics by day-of-horizon inside repeated 30-day blocks."""
    rows = []
    d = test_df.copy().reset_index(drop=True)
    d["horizon_day"] = (np.arange(len(d)) % 30) + 1
    for h, part in d.groupby("horizon_day"):
        if len(part) < 2:
            continue
        m = forecast_metrics(part[y_col], part[pred_col])
        m["horizon_day"] = h
        rows.append(m)
    return pd.DataFrame(rows)
