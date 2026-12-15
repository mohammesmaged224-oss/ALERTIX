"""Turns raw road conditions into the numeric features used by the pre-trip risk models."""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd

from ...data_contracts import RoadConditions

RAW_COLUMNS = [
    "road_type", "num_lanes", "curvature", "speed_limit", "lighting", "weather",
    "road_signs_present", "public_road", "time_of_day", "holiday", "school_season",
]


def road_conditions_to_dataframe(conditions: Iterable[RoadConditions]) -> pd.DataFrame:
    rows: List[dict] = []
    for c in conditions:
        rows.append({
            "road_type": c.road_type, "num_lanes": c.num_lanes, "curvature": c.curvature,
            "speed_limit": c.speed_limit, "lighting": c.lighting, "weather": c.weather,
            "road_signs_present": c.road_signs_present, "public_road": c.public_road,
            "time_of_day": c.time_of_day, "holiday": c.holiday, "school_season": c.school_season,
        })
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def engineer_pre_trip_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same transformation used when the model was trained (see the training notebook)."""
    x = pd.DataFrame(index=raw.index)
    x["curvature"] = raw["curvature"].astype(float)
    x["speed_limit"] = raw["speed_limit"].astype(float)
    x["num_lanes"] = raw["num_lanes"].astype(float)
    x["high_speed"] = (raw["speed_limit"] >= 60).astype(int)
    x["night"] = (raw["lighting"] == "night").astype(int)
    x["dim"] = (raw["lighting"] == "dim").astype(int)
    x["foggy"] = (raw["weather"] == "foggy").astype(int)
    x["rainy"] = (raw["weather"] == "rainy").astype(int)
    x["bad_weather"] = x["foggy"] + x["rainy"]
    for column in ["holiday", "public_road", "road_signs_present", "school_season"]:
        x[column] = raw[column].astype(int)
    for value in ["rural", "urban"]:
        x["road_" + value] = (raw["road_type"] == value).astype(int)
    for value in ["morning", "evening"]:
        x["time_" + value] = (raw["time_of_day"] == value).astype(int)
    x["curv_sq"] = x["curvature"] ** 2
    x["curv_x_night"] = x["curvature"] * x["night"]
    x["curv_x_highspeed"] = x["curvature"] * x["high_speed"]
    x["curv_x_badweather"] = x["curvature"] * x["bad_weather"]
    x["night_x_highspeed"] = x["night"] * x["high_speed"]
    x["night_x_badweather"] = x["night"] * x["bad_weather"]
    x["highspeed_x_badweather"] = x["high_speed"] * x["bad_weather"]
    x["n_risk_flags"] = x["night"] + (x["bad_weather"] > 0).astype(int) + x["high_speed"]
    return x
