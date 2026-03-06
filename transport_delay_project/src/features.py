"""
src/features.py
---------------
Reusable feature engineering functions for the transport delay prediction project.
Import these in the notebook or any training script.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def add_time_features(df: pd.DataFrame, datetime_col: str = "scheduled_datetime") -> pd.DataFrame:
    """Add cyclical time encodings and convenience flags."""
    df = df.copy()
    dt = pd.to_datetime(df[datetime_col])

    df["hour"]         = dt.dt.hour
    df["day_of_week"]  = dt.dt.dayofweek
    df["month"]        = dt.dt.month

    # Cyclical encodings (preserves circular nature)
    df["hour_sin"]     = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]     = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]      = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]      = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"]    = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]    = np.cos(2 * np.pi * df["month"] / 12)

    df["is_weekend"]   = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 16, 17, 18]).astype(int)

    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute weather risk score and snow flag."""
    df = df.copy()
    df["is_snow"] = ((df["temperature"] < 2) & (df["precipitation_mm"] > 1)).astype(int)
    df["weather_risk"] = (
        df["precipitation_mm"] * 0.4
        + df["wind_speed_kmh"]  * 0.2
        + (10 - df["visibility_km"].clip(1, 10)) * 0.3
        + df["is_snow"]         * 5.0
        + (df["temperature"] < 0).astype(int) * 3.0
    )
    return df


def add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute composite event/disruption pressure score."""
    df = df.copy()
    df["event_pressure"] = (
        df["major_event"]          * 7
        + df["event_size"]         / 5000
        + df["construction_nearby"] * 4
        + df["road_incident"]       * 9
    )
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add interaction terms between key feature pairs."""
    df = df.copy()
    df["rain_x_rush"]  = df["precipitation_mm"] * df["is_rush_hour"]
    df["snow_x_cold"]  = df["is_snow"] * (df["temperature"] < 0).astype(int)
    df["event_x_rush"] = df["major_event"] * df["is_rush_hour"]
    return df


def encode_categoricals(df: pd.DataFrame,
                         cat_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.

    Returns
    -------
    df        : DataFrame with new `<col>_enc` columns
    encoders  : dict mapping column name → fitted LabelEncoder
    """
    if cat_cols is None:
        cat_cols = ["route_id", "vehicle_type", "weather_condition"]

    df = df.copy()
    encoders = {}
    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def build_features(df: pd.DataFrame,
                   datetime_col: str = "scheduled_datetime") -> pd.DataFrame:
    """
    Full feature engineering pipeline — apply all steps in order.

    Usage
    -----
    >>> from src.features import build_features
    >>> df_feat = build_features(raw_df)
    """
    df = add_time_features(df, datetime_col)
    df = add_weather_features(df)
    df = add_event_features(df)
    df = add_interactions(df)
    df, _ = encode_categoricals(df)
    return df


FEATURE_COLS = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend", "is_rush_hour",
    "temperature", "precipitation_mm", "wind_speed_kmh", "visibility_km",
    "is_snow", "weather_condition_enc", "weather_risk",
    "major_event", "event_size", "construction_nearby", "road_incident", "event_pressure",
    "rain_x_rush", "snow_x_cold", "event_x_rush",
    "route_id_enc", "vehicle_type_enc", "stop_sequence",
]
