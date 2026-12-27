"""Clean and type the raw orders table (PRD section 4.5)."""
from __future__ import annotations

import pandas as pd

INDIA_LAT = (6.0, 38.0)
INDIA_LON = (68.0, 98.0)
TRAFFIC_ORDER = ["Low", "Medium", "High", "Jam"]


def _fix_coord(s: pd.Series, bounds: tuple[float, float]) -> pd.Series:
    """Take abs value; keep only if inside India's bounding box, else NaN."""
    v = pd.to_numeric(s, errors="coerce").abs()
    return v.where(v.between(*bounds))


def clean_orders(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert the all-string raw table into typed, repaired columns.

    Args:
        raw: Output of load_orders_raw().

    Returns:
        Typed DataFrame with snake_case column names.
    """
    df = pd.DataFrame(index=raw.index)
    df["order_id"] = raw["ID"]
    df["rider_id"] = raw["Delivery_person_ID"]
    df["rider_age"] = pd.to_numeric(raw["Delivery_person_Age"], errors="coerce")
    df["rider_rating"] = pd.to_numeric(raw["Delivery_person_Ratings"], errors="coerce")

    df["restaurant_lat"] = _fix_coord(raw["Restaurant_latitude"], INDIA_LAT)
    df["restaurant_lon"] = _fix_coord(raw["Restaurant_longitude"], INDIA_LON)
    df["drop_lat"] = _fix_coord(raw["Delivery_location_latitude"], INDIA_LAT)
    df["drop_lon"] = _fix_coord(raw["Delivery_location_longitude"], INDIA_LON)

    # Dates and times, with midnight roll-over fix
    date = pd.to_datetime(raw["Order_Date"], format="%d-%m-%Y", errors="coerce")
    placed = date + pd.to_timedelta(raw["Time_Orderd"], errors="coerce")
    picked = date + pd.to_timedelta(raw["Time_Order_picked"], errors="coerce")
    picked = picked.where(~(picked < placed), picked + pd.Timedelta(days=1))
    df["order_placed_at"] = placed
    df["picked_up_at"] = picked

    # Categoricals
    weather = raw["Weatherconditions"].str.replace("conditions ", "", regex=False)
    df["weather"] = weather.astype("category")
    df["traffic_density"] = pd.Categorical(
        raw["Road_traffic_density"], categories=TRAFFIC_ORDER, ordered=True
    )
    df["vehicle_type"] = raw["Type_of_vehicle"].astype("category")
    df["order_type"] = raw["Type_of_order"].astype("category")
    df["city_type"] = (
        raw["City"].replace({"Metropolitian": "Metropolitan"}).astype("category")
    )
    df["multiple_deliveries"] = pd.to_numeric(
        raw["multiple_deliveries"], errors="coerce"
    )
    df["is_festival"] = raw["Festival"].eq("Yes")

    # Target: "(min) 24" -> 24
    df["actual_delivery_min"] = pd.to_numeric(
        raw["Time_taken(min)"].str.extract(r"(\d+)")[0], errors="coerce"
    )
    return df